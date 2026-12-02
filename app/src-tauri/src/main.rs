//! Cranium desktop app. Embeds the Cranium engine (or attaches to an
//! already-running `cranium serve`) and hosts the web UI.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use cranium::config::Config;
use serde::Serialize;
use std::sync::Mutex;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};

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

/// Bring the main window back from the tray.
fn show_main(app: &AppHandle) {
    #[cfg(target_os = "macos")]
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// Hide the main window to the tray; the engine keeps running.
fn hide_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.hide();
    }
    // No Dock icon while only the tray icon is showing.
    #[cfg(target_os = "macos")]
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
}

/// Quit for real: engine and models are stopped in `RunEvent::Exit`. If
/// anything in shutdown hangs, force the process out rather than leave it
/// lingering in the background with no window or tray icon.
fn quit(app: &AppHandle) {
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(8));
        std::process::exit(0);
    });
    app.exit(0);
}

fn setup_tray(app: &tauri::App) -> tauri::Result<()> {
    let show = MenuItem::with_id(app, "show", "Show Cranium", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Cranium", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &PredefinedMenuItem::separator(app)?, &quit_item])?;
    // macOS menu bar icons open their menu on a plain click; elsewhere a left
    // click restores the window and the menu is on right click.
    let menu_on_left = cfg!(target_os = "macos");
    TrayIconBuilder::with_id("main")
        .icon(tauri::image::Image::from_bytes(include_bytes!("../icons/tray.png"))?)
        .tooltip("Cranium")
        .menu(&menu)
        .show_menu_on_left_click(menu_on_left)
        .on_menu_event(|app, e| match e.id().as_ref() {
            "show" => show_main(app),
            "quit" => quit(app),
            _ => {}
        })
        .on_tray_icon_event(move |tray, e| {
            if menu_on_left {
                return;
            }
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = e
            {
                show_main(tray.app_handle());
            }
        })
        .build(app)?;
    Ok(())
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
            setup_tray(app)?;
            Ok(())
        })
        // Closing or minimizing the window sends Cranium to the tray; quit from the tray menu.
        .on_window_event(|w, e| match e {
            WindowEvent::CloseRequested { api, .. } => {
                api.prevent_close();
                hide_main(w.app_handle());
            }
            WindowEvent::Resized(_) if w.is_minimized().unwrap_or(false) => {
                hide_main(w.app_handle());
            }
            _ => {}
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

    app.run(|handle, event| match event {
        RunEvent::Exit => {
            // Unload every model so no llama-server processes are left behind.
            if let Some(server) = handle.state::<Engine>().server.lock().unwrap().take() {
                tauri::async_runtime::block_on(server.stop());
            }
        }
        // Clicking the Dock icon (macOS) brings the window back.
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => show_main(handle),
        _ => {}
    });
}
