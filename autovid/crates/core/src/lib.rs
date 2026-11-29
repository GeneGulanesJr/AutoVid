//! `AutoVid`'s shared contract, used by every pipeline crate and the engine:
//!
//! - [`config::Settings`]: `AUTOVID_*` settings from the environment and `.env` (same keys as
//!   the Python app, so one `.env` serves both during the port).
//! - [`db`]: the SQLite catalog, the exact schema of the Python app (catalogs open unchanged).
//! - [`edl`]: the edit decision list, stored as the same JSON in `edls.items_json`.
//! - [`AskJson`]: "ask a model, get JSON back", implemented by the LLM crate and used by the
//!   stages that need a model (music, script) so they do not depend on a client.

pub mod config;
pub mod db;
pub mod edl;
mod error;
pub mod ffmpeg;

pub use error::{Error, Result};

/// A model that answers a system + user prompt with one JSON value.
pub trait AskJson {
    fn ask_json(&self, system: &str, prompt: &str) -> Result<serde_json::Value>;
}
