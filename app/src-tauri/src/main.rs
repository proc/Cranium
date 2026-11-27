//! Cranium desktop app. Embeds the Cranium engine (or attaches to an
//! already-running `cranium serve`) and hosts the web UI.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use cranium::config::Config;
use serde::Serialize;
use std::sync::Mutex;
use tauri::{Manager, RunEvent};

struct Engine {
    url: String,
    /// `None` when attached to an external daemon (or startup failed).
    server: Mutex<Option<cranium::api::Server>>,
    embedded: bool,
    error: Option<String>,
}

#[derive(Serialize)]
struct EngineInfo {
    url: String,
    embedded: bool,
    error: Option<String>,
    version: &'static str,
}

#[tauri::command]
fn engine_info(engine: tauri::State<'_, Engine>) -> EngineInfo {
    EngineInfo {
        url: engine.url.clone(),
        embedded: engine.embedded,
        error: engine.error.clone(),
        version: env!("CARGO_PKG_VERSION"),
    }
}

/// Reveal a file or folder in Finder / the file manager.
#[tauri::command]
fn reveal(path: String) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let r = cranium::process::command("open").arg(&path).spawn();
    #[cfg(target_os = "windows")]
    let r = cranium::process::command("explorer").arg(&path).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = cranium::process::command("xdg-open").arg(&path).spawn();
    r.map(|_| ()).map_err(|e| e.to_string())
}

/// Open a web link in the default browser (http/https only).
#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err("only web links can be opened".into());
    }
    #[cfg(target_os = "macos")]
    let r = cranium::process::command("open").arg(&url).spawn();
    #[cfg(target_os = "windows")]
    let r = cranium::process::command("rundll32")
        .args(["url.dll,FileProtocolHandler", &url])
        .spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = cranium::process::command("xdg-open").arg(&url).spawn();
    r.map(|_| ()).map_err(|e| e.to_string())
}

fn chats_path() -> std::path::PathBuf {
    cranium::config::home().join("chats.json")
}

#[tauri::command]
fn load_chats() -> Result<String, String> {
    match std::fs::read_to_string(chats_path()) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok("[]".into()),
        Err(e) => Err(e.to_string()),
    }
}

#[tauri::command]
fn save_chats(data: String) -> Result<(), String> {
    let p = chats_path();
    let tmp = p.with_extension("json.tmp");
    std::fs::create_dir_all(p.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, data).map_err(|e| e.to_string())?;
    std::fs::rename(tmp, p).map_err(|e| e.to_string())
}

async fn reachable(url: &str) -> bool {
    reqwest::Client::new()
        .get(format!("{url}/api/version"))
        .timeout(std::time::Duration::from_millis(600))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

async fn boot() -> Engine {
    let cfg = match Config::load() {
        Ok(c) => c,
        Err(e) => {
            return Engine {
                url: Config::default().base_url(),
                server: Mutex::new(None),
                embedded: false,
                error: Some(format!("{e:#}")),
            };
        }
    };
    let url = cfg.base_url();
    if reachable(&url).await {
        return Engine {
            url,
            server: Mutex::new(None),
            embedded: false,
            error: None,
        };
    }
    match cranium::api::start(cfg).await {
        Ok(server) => Engine {
            url: format!("http://{}", server.addr),
            server: Mutex::new(Some(server)),
            embedded: true,
            error: None,
        },
        Err(e) => Engine {
            url,
            server: Mutex::new(None),
            embedded: false,
            error: Some(format!("{e:#}")),
        },
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("CRANIUM_LOG")
                .unwrap_or_else(|_| "cranium=info".into()),
        )
        .init();

    let app = tauri::Builder::default()
        .setup(|app| {
            let engine = tauri::async_runtime::block_on(boot());
            app.manage(engine);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            engine_info,
            reveal,
            load_chats,
            save_chats,
            open_url
        ])
        .build(tauri::generate_context!())
        .expect("error while building Cranium");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            // Unload every model so no llama-server processes are left behind.
            if let Some(server) = handle.state::<Engine>().server.lock().unwrap().take() {
                tauri::async_runtime::block_on(server.stop());
            }
        }
    });
}
