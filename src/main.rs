mod cli;

use cranium::{api, config};

use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "cranium",
    version,
    about = "Run local LLMs with llama.cpp — pull from Hugging Face, chat, and serve Ollama + OpenAI compatible APIs"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the Cranium daemon
    Serve,
    /// Chat with a model (pulls it first if needed)
    Run {
        model: String,
        /// One-shot prompt; reads stdin too if piped
        prompt: Vec<String>,
        /// Enable thinking (`--think`), or set an effort level (`--think=high`)
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        think: Option<String>,
        /// Hide thinking output
        #[arg(long)]
        hide_thinking: bool,
        /// Print timing stats after each response
        #[arg(short, long)]
        verbose: bool,
        /// System prompt
        #[arg(short, long)]
        system: Option<String>,
        /// Image file(s) to attach to the first prompt
        #[arg(short, long)]
        image: Vec<PathBuf>,
        /// Context size
        #[arg(short = 'c', long)]
        ctx: Option<u32>,
        /// Keep-alive (e.g. 10m, 1h, -1 for forever)
        #[arg(long)]
        keep_alive: Option<String>,
        /// Constrain output to JSON
        #[arg(long)]
        json: bool,
    },
    /// Download a model from Hugging Face: owner/repo[:QUANT]
    Pull {
        model: String,
        /// Just list available quantisations
        #[arg(short, long)]
        list: bool,
    },
    /// Search Hugging Face for GGUF models
    Search {
        query: Vec<String>,
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
    },
    /// List installed models
    #[command(alias = "ls")]
    List,
    /// List loaded models
    Ps,
    /// Show model information
    Show {
        model: String,
        /// Print the chat template
        #[arg(long)]
        template: bool,
        /// Print all GGUF metadata
        #[arg(long)]
        metadata: bool,
        /// Raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Remove model(s)
    Rm { models: Vec<String> },
    /// Copy a model to a new name
    Cp { source: String, destination: String },
    /// Create a model from a local GGUF or as a variant of another model
    Create {
        name: String,
        /// Local .gguf file to register (not copied)
        #[arg(short, long, conflicts_with = "from")]
        file: Option<PathBuf>,
        /// Base this model on an existing one
        #[arg(long)]
        from: Option<String>,
        /// Vision projector .gguf
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(short, long)]
        system: Option<String>,
        #[arg(short = 'c', long)]
        ctx: Option<u32>,
        /// Default option, e.g. -p temperature=0.6 (repeatable)
        #[arg(short = 'p', long = "param")]
        params: Vec<String>,
        /// Extra llama-server flag(s), e.g. --arg=--rope-scaling --arg=yarn
        #[arg(long = "arg", allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Unload a model from memory
    Stop { model: String },
    /// Change a model's settings: `cranium set MODEL ubatch_size=1024 kv=q8_0 temperature=0.6`
    Set {
        model: String,
        /// key=value pairs (empty value clears a setting)
        pairs: Vec<String>,
    },
    /// Install or update Cranium's own llama.cpp
    Update {
        /// Only report whether an update is available
        #[arg(long)]
        check: bool,
        /// `stable` (default from settings) or `latest`
        #[arg(long)]
        channel: Option<String>,
        /// A specific build, e.g. b12816 (or an Unsloth tag like b12776-mix-ef2df21)
        #[arg(long)]
        build: Option<String>,
        /// `official` (ggml-org) or `unsloth`
        #[arg(long)]
        repo: Option<String>,
    },
    /// List installed llama.cpp versions, switch (`use ID`) or `remove ID`
    Runtime {
        action: Option<String>,
        id: Option<String>,
    },
    /// Install an optional runtime: `cranium setup mlx` (MLX models on Apple Silicon)
    Setup { runtime: String },
    /// Show MLX models' prompt caches (disk and RAM), or empty them: `cranium cache [clear]`
    Cache { action: Option<String> },
    /// Show llama-server logs for a model
    Logs {
        model: String,
        #[arg(short = 'n', long, default_value_t = 50)]
        lines: usize,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let serving = matches!(cli.cmd, Cmd::Serve);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("CRANIUM_LOG").unwrap_or_else(|_| {
                if serving {
                    "cranium=info".into()
                } else {
                    "cranium=warn".into()
                }
            }),
        )
        .with_writer(std::io::stderr)
        .init();

    if let Err(e) = run(cli).await {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> anyhow::Result<()> {
    let cfg = config::Config::load()?;
    match cli.cmd {
        Cmd::Serve => api::serve(cfg).await,
        Cmd::Run {
            model,
            prompt,
            think,
            hide_thinking,
            verbose,
            system,
            image,
            ctx,
            keep_alive,
            json,
        } => {
            cli::run(
                &cfg,
                cli::RunArgs {
                    model,
                    prompt: prompt.join(" "),
                    think,
                    hide_thinking,
                    verbose,
                    system,
                    images: image,
                    ctx,
                    keep_alive,
                    json,
                },
            )
            .await
        }
        Cmd::Pull { model, list } => cli::pull(&cfg, &model, list).await,
        Cmd::Search { query, limit } => cli::search(&cfg, &query.join(" "), limit).await,
        Cmd::List => cli::list(&cfg),
        Cmd::Ps => cli::ps(&cfg).await,
        Cmd::Show {
            model,
            template,
            metadata,
            json,
        } => cli::show(&model, template, metadata, json),
        Cmd::Rm { models } => cli::rm(&cfg, &models).await,
        Cmd::Cp {
            source,
            destination,
        } => cli::cp(&source, &destination),
        Cmd::Create {
            name,
            file,
            from,
            mmproj,
            system,
            ctx,
            params,
            args,
        } => cli::create(&name, file, from, mmproj, system, ctx, params, args),
        Cmd::Stop { model } => cli::stop(&cfg, &model).await,
        Cmd::Setup { runtime } => cli::setup(&runtime),
        Cmd::Cache { action } => cli::cache(&cfg, action.as_deref()).await,
        Cmd::Update {
            check,
            channel,
            build,
            repo,
        } => cli::update(&cfg, check, channel, build, repo).await,
        Cmd::Runtime { action, id } => cli::runtime(&cfg, action.as_deref(), id.as_deref()).await,
        Cmd::Set { model, pairs } => cli::set(&model, &pairs),
        Cmd::Logs { model, lines } => cli::logs(&cfg, &model, lines).await,
    }
}
