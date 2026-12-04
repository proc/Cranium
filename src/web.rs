//! The web UI on the remote-access listener.
//!
//! Browsers get the desktop app's UI and sign in with a password; a signed-in
//! session (an HttpOnly, SameSite=Strict cookie) has the same access as the
//! desktop app. Requests without a session fall through to the API-key-guarded
//! inference routes in [`crate::public`], so API clients work as before.

use crate::api::AppState;
use anyhow::{Result, anyhow};
use argon2::Argon2;
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tower::ServiceExt;

const COOKIE: &str = "cranium_session";
const SESSION_TTL: Duration = Duration::from_secs(30 * 24 * 3600);
const MAX_SESSIONS: usize = 64;
/// Failed logins allowed per window before logins are refused for the rest of it.
const MAX_FAILURES: u32 = 10;
const FAILURE_WINDOW: Duration = Duration::from_secs(5 * 60);
pub const MIN_PASSWORD_LEN: usize = 8;

// ---------- passwords and sessions ----------

pub fn hash_password(pw: &str) -> Result<String> {
    let mut salt = [0u8; 16];
    getrandom::fill(&mut salt).map_err(|e| anyhow!("no secure randomness: {e}"))?;
    let salt = SaltString::encode_b64(&salt).map_err(|e| anyhow!("{e}"))?;
    Ok(Argon2::default()
        .hash_password(pw.as_bytes(), &salt)
        .map_err(|e| anyhow!("{e}"))?
        .to_string())
}

fn verify_password(pw: &str, hash: &str) -> bool {
    PasswordHash::new(hash)
        .is_ok_and(|h| Argon2::default().verify_password(pw.as_bytes(), &h).is_ok())
}

fn token_hash(t: &str) -> String {
    hex::encode(Sha256::digest(t.as_bytes()))
}

/// Signed-in browser sessions (in memory: a restart signs everyone out).
#[derive(Default)]
pub struct Sessions {
    /// SHA-256 of the session token → expiry.
    live: Mutex<HashMap<String, Instant>>,
    /// (window start, failed logins in window)
    failures: Mutex<Option<(Instant, u32)>>,
}

impl Sessions {
    fn create(&self) -> Result<String> {
        let mut b = [0u8; 32];
        getrandom::fill(&mut b).map_err(|e| anyhow!("no secure randomness: {e}"))?;
        let token = hex::encode(b);
        let mut m = self.live.lock().unwrap();
        let now = Instant::now();
        m.retain(|_, exp| *exp > now);
        if m.len() >= MAX_SESSIONS {
            // Drop the session closest to expiring (the oldest).
            if let Some(k) = m.iter().min_by_key(|(_, e)| **e).map(|(k, _)| k.clone()) {
                m.remove(&k);
            }
        }
        m.insert(token_hash(&token), now + SESSION_TTL);
        Ok(token)
    }

    fn valid(&self, token: &str) -> bool {
        let mut m = self.live.lock().unwrap();
        let h = token_hash(token);
        match m.get(&h) {
            Some(exp) if *exp > Instant::now() => true,
            Some(_) => {
                m.remove(&h);
                false
            }
            None => false,
        }
    }

    fn end(&self, token: &str) {
        self.live.lock().unwrap().remove(&token_hash(token));
    }

    /// Sign everyone out (the password changed or was removed).
    pub fn clear(&self) {
        self.live.lock().unwrap().clear();
    }

    /// Seconds to wait if too many logins failed recently.
    fn locked_out(&self) -> Option<u64> {
        let f = self.failures.lock().unwrap();
        match *f {
            Some((start, n)) if n >= MAX_FAILURES && start.elapsed() < FAILURE_WINDOW => {
                Some((FAILURE_WINDOW - start.elapsed()).as_secs().max(1))
            }
            _ => None,
        }
    }

    fn failed(&self) {
        let mut f = self.failures.lock().unwrap();
        match f.as_mut() {
            Some((start, n)) if start.elapsed() < FAILURE_WINDOW => *n += 1,
            _ => *f = Some((Instant::now(), 1)),
        }
    }
}

fn session_token(h: &HeaderMap) -> Option<&str> {
    h.get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|c| c.trim().split_once('='))
        .find(|(k, _)| *k == COOKIE)
        .map(|(_, v)| v)
        .filter(|v| !v.is_empty())
}

fn signed_in(s: &AppState, h: &HeaderMap) -> bool {
    s.live.read().unwrap().public.web_password_hash.is_some()
        && session_token(h).is_some_and(|t| s.public.sessions.valid(t))
}

/// Whether the browser reached us over HTTPS (tunnels and our own TLS do).
fn secure(s: &AppState, h: &HeaderMap) -> bool {
    s.live.read().unwrap().public.mode != "listener"
        || h.get("x-forwarded-proto").and_then(|v| v.to_str().ok()) == Some("https")
}

fn cookie(value: &str, max_age: u64, secure: bool) -> HeaderValue {
    let sec = if secure { "; Secure" } else { "" };
    format!("{COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}{sec}")
        .parse()
        .unwrap()
}

// ---------- routes ----------

/// Everything served on the remote-access listener.
pub fn router(state: Arc<AppState>) -> Router {
    let full = crate::api::routes()
        .layer(axum::extract::DefaultBodyLimit::max(256 << 20))
        .with_state(state.clone());
    let inference = crate::public::router(state.clone());
    let st = state.clone();
    let dispatch = tower::service_fn(move |req: Request| {
        let (full, inference, st) = (full.clone(), inference.clone(), st.clone());
        async move {
            if signed_in(&st, req.headers()) {
                full.oneshot(req).await
            } else if session_token(req.headers()).is_some() {
                // A browser whose session ended: send it back to the sign-in page.
                Ok(err(StatusCode::UNAUTHORIZED, "Your session ended. Sign in again."))
            } else {
                inference.oneshot(req).await
            }
        }
    });
    Router::new()
        .route("/", get(index))
        .route("/assets/{*path}", get(asset))
        .route("/auth/session", get(session_info))
        .route("/auth/login", post(login))
        .route("/auth/logout", post(logout))
        .fallback_service(dispatch)
        .with_state(state)
}

async fn session_info(State(s): State<Arc<AppState>>, h: HeaderMap) -> Response {
    let configured = s.live.read().unwrap().public.web_password_hash.is_some();
    axum::Json(json!({
        "configured": configured,
        "authenticated": signed_in(&s, &h),
        "version": env!("CARGO_PKG_VERSION"),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct Login {
    password: String,
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, axum::Json(json!({ "error": msg }))).into_response()
}

async fn login(
    State(s): State<Arc<AppState>>,
    h: HeaderMap,
    axum::Json(req): axum::Json<Login>,
) -> Response {
    if let Some(wait) = s.public.sessions.locked_out() {
        let mut r = err(
            StatusCode::TOO_MANY_REQUESTS,
            &format!("Too many failed sign-ins. Try again in {} min.", wait.div_ceil(60)),
        );
        r.headers_mut()
            .insert(header::RETRY_AFTER, wait.to_string().parse().unwrap());
        return r;
    }
    let Some(hash) = s.live.read().unwrap().public.web_password_hash.clone() else {
        return err(
            StatusCode::FORBIDDEN,
            "Web access isn't set up. Set a password in the Cranium app under Settings → Remote access.",
        );
    };
    let ok = tokio::task::spawn_blocking(move || verify_password(&req.password, &hash))
        .await
        .unwrap_or(false);
    if !ok {
        s.public.sessions.failed();
        tracing::warn!("web UI: failed sign-in");
        return err(StatusCode::UNAUTHORIZED, "Wrong password.");
    }
    let token = match s.public.sessions.create() {
        Ok(t) => t,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e:#}")),
    };
    tracing::info!("web UI: signed in");
    let mut r = axum::Json(json!({ "authenticated": true })).into_response();
    r.headers_mut().insert(
        header::SET_COOKIE,
        cookie(&token, SESSION_TTL.as_secs(), secure(&s, &h)),
    );
    r
}

async fn logout(State(s): State<Arc<AppState>>, h: HeaderMap) -> Response {
    if let Some(t) = session_token(&h) {
        s.public.sessions.end(t);
    }
    let mut r = axum::Json(json!({ "authenticated": false })).into_response();
    r.headers_mut()
        .insert(header::SET_COOKIE, cookie("", 0, secure(&s, &h)));
    r
}

// ---------- static UI ----------

#[cfg(feature = "web-ui")]
#[derive(rust_embed::Embed)]
#[folder = "app/dist"]
#[allow_missing = true]
struct Ui;

fn ui_file(path: &str) -> Option<(Vec<u8>, String)> {
    #[cfg(feature = "web-ui")]
    {
        Ui::get(path).map(|f| (f.data.into_owned(), f.metadata.mimetype().to_string()))
    }
    #[cfg(not(feature = "web-ui"))]
    {
        let _ = path;
        None
    }
}

const CSP: &str = "default-src 'self'; connect-src 'self'; img-src 'self' data: blob: https:; \
style-src 'self' 'unsafe-inline'; font-src 'self' data:; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'";

fn file_response(body: Vec<u8>, mime: &str, cache: &'static str) -> Response {
    let mut r = body.into_response();
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, mime.parse().unwrap());
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    h.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    h.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    r
}

/// The UI for browsers; a plain health check for API clients.
async fn index(h: HeaderMap) -> Response {
    let wants_html = h
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("text/html"));
    match ui_file("index.html") {
        Some((body, mime)) if wants_html => {
            let mut r = file_response(body, &mime, "no-cache");
            r.headers_mut()
                .insert("content-security-policy", HeaderValue::from_static(CSP));
            r.headers_mut()
                .insert("x-frame-options", HeaderValue::from_static("DENY"));
            r
        }
        _ => "Cranium API".into_response(),
    }
}

async fn asset(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    match ui_file(&format!("assets/{path}")) {
        // Vite fingerprints asset names, so they never change.
        Some((body, mime)) => file_response(body, &mime, "public, max-age=31536000, immutable"),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
