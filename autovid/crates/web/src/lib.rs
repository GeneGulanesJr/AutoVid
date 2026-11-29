//! `AutoVid`'s web UI backend and desktop launcher (port of the Python app's `web.py`,
//! `settings_store.py`, `app.py` and `app_main.py`).
//!
//! Binds to localhost only; no auth (local tooling). Every request whose `Host` header is not
//! localhost is refused, so a browser tab cannot reach the API via DNS rebinding, and every
//! non-GET request must be JSON, so another site cannot post to it (cross-site forms cannot send
//! `application/json` without a CORS preflight, which this server never grants). The UI is a
//! single static page + JSON API; EDL edits are full-list replaces, human review decisions land
//! straight in the segments table, settings edit `.env` in place (secrets never round-trip), and
//! multi-minute pipeline stages run as background jobs the browser polls.

mod http;
mod jobs;
mod launcher;
mod routes;
pub mod settings_store;
#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use autovid_core::config::Settings;
use autovid_core::db;
use autovid_llm::{Transport, UreqTransport, VlmClient};
use rusqlite::Connection;

pub use launcher::write_launcher_script;

/// The port the Python app used.
pub const DEFAULT_PORT: u16 = 8766;

/// Serve the UI and JSON API on `127.0.0.1:port` until the process exits.
pub fn serve(settings: Settings, port: u16) -> autovid_core::Result<()> {
    let server = http::bind(port)?;
    println!("Serving review UI on http://127.0.0.1:{port} (Ctrl+C to stop)");
    http::run(server, Arc::new(App::new(settings)));
    Ok(())
}

/// Start the server in a background thread, wait until it answers, then open the UI in the
/// default browser (when `open_browser`) and keep serving until the process exits.
pub fn launch(settings: Settings, port: u16, open_browser: bool) -> autovid_core::Result<()> {
    launcher::launch(settings, port, open_browser)
}

/// An error answered as `{"detail": …}` with this status, like `FastAPI`'s `HTTPException`.
#[derive(Debug)]
pub(crate) struct HttpError(pub u16, pub String);

impl From<autovid_core::Error> for HttpError {
    fn from(e: autovid_core::Error) -> Self {
        Self(500, e.to_string())
    }
}

impl From<rusqlite::Error> for HttpError {
    fn from(e: rusqlite::Error) -> Self {
        autovid_core::Error::from(e).into()
    }
}

impl From<serde_json::Error> for HttpError {
    fn from(e: serde_json::Error) -> Self {
        autovid_core::Error::from(e).into()
    }
}

pub(crate) type Transcribe = fn(&Connection, &Settings, &str) -> autovid_core::Result<usize>;

/// Server state shared by the request workers and the job threads.
pub(crate) struct App {
    /// Refreshed after settings saves.
    settings: RwLock<Settings>,
    /// The `.env` the settings page edits.
    env_path: PathBuf,
    jobs: jobs::JobRunner,
    /// Every VLM call goes through this (tests swap in a fake).
    http: Arc<dyn Transport>,
    /// The `autovid-engine` binary that renders EDLs.
    engine: PathBuf,
    /// The transcribe stage (tests swap in a fake: whisper.cpp is not in the test environment).
    transcribe: Transcribe,
}

impl App {
    fn new(settings: Settings) -> Self {
        Self {
            settings: RwLock::new(settings),
            env_path: settings_store::env_path(),
            jobs: jobs::JobRunner::default(),
            http: Arc::new(UreqTransport::default()),
            engine: engine_path(),
            transcribe: autovid_media::transcribe::transcribe_asset,
        }
    }

    fn settings(&self) -> Settings {
        self.settings.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    fn vlm(&self, settings: Settings) -> VlmClient {
        VlmClient::with_transport(settings, Box::new(self.http.clone()))
    }
}

/// `autovid-engine` next to the running executable, else from PATH.
fn engine_path() -> PathBuf {
    let name = format!("autovid-engine{}", std::env::consts::EXE_SUFFIX);
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join(&name)))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("autovid-engine"))
}

/// One cached catalog connection per request worker, reopened when the catalog path changes.
///
/// Per worker, not shared: a connection must not interleave statements from concurrent
/// requests. Job threads open (and close) their own connections.
#[derive(Default)]
pub(crate) struct Conns(Option<(PathBuf, Connection)>);

impl Conns {
    fn get(&mut self, settings: &Settings) -> Result<&Connection, HttpError> {
        let path = settings.db_path();
        if self.0.as_ref().is_none_or(|(p, _)| *p != path) {
            self.0 = Some((path.clone(), db::connect(&path)?));
        }
        Ok(&self.0.as_ref().expect("just opened").1)
    }
}
