//! Settings: every field maps to an `AUTOVID_*` variable, read from the process environment
//! first, then from `.env` (the current folder's, else the repository root's). Same keys and
//! defaults as the Python app's `config.py`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The repository root (AutoVid-Engine), from this crate's location at build time.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap_or_else(|_| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
    })
}

#[derive(Debug, Clone)]
pub struct Settings {
    /// Catalog root: SQLite DB, thumbnails, clips, renders. Originals stay put.
    pub data_dir: PathBuf,
    /// ffmpeg/ffprobe folder. None → PATH → `.deps/ffmpeg-9.0/bin`.
    pub ffmpeg_dir: Option<PathBuf>,
    /// Render colour grade: "basic" (per-shot looks) or "off".
    pub grade: String,

    // Decision layer: Liquid's hosted d1 decisions API.
    pub liquid_api_key: String,
    pub liquid_base_url: String,
    pub decision_model: String,
    /// auto = call d1, fall back to heuristics; d1 = require it; heuristic = never call it.
    pub decision_mode: String,

    // Video-understanding VLM (OpenAI-compatible chat API).
    pub vlm_base_url: String,
    pub vlm_api_key: String,
    pub vlm_model: String,
    pub vlm_timeout_s: f64,
    pub vlm_max_retries: u32,
    pub vlm_max_tokens: u32,
    /// Text-only planner model; empty = the VLM model.
    pub agent_model: String,

    // Speech-to-text: whisper.cpp (Vulkan) — bin/whisper-cli.exe, models/ggml-<model>.bin.
    pub whisper_model: String,
    pub whispercpp_dir: PathBuf,

    // Baseline sampling policy.
    pub grid_interval_s: f64,
    pub thumb_interval_s: f64,
    pub thumb_width: u32,
    pub scene_threshold: f64,
    pub highlight_threshold: f64,
    pub coarse_window_s: f64,
    pub fine_window_s: f64,
    pub fine_window_max_duration_s: f64,
}

impl Default for Settings {
    fn default() -> Self {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map_or_default(PathBuf::from);
        Self {
            data_dir: repo_root().join("catalog"),
            ffmpeg_dir: None,
            grade: "basic".into(),
            liquid_api_key: String::new(),
            liquid_base_url: "https://api.liquid.ai/decisions/v1".into(),
            decision_model: "d1:latest".into(),
            decision_mode: "auto".into(),
            vlm_base_url: "https://api.z.ai/api/paas/v4".into(),
            vlm_api_key: String::new(),
            vlm_model: "glm-4.6v".into(),
            vlm_timeout_s: 120.0,
            vlm_max_retries: 2,
            vlm_max_tokens: 4096,
            agent_model: String::new(),
            whisper_model: "large-v3".into(),
            whispercpp_dir: home.join(".whisper-vulkan"),
            grid_interval_s: 2.0,
            thumb_interval_s: 30.0,
            thumb_width: 320,
            scene_threshold: 0.3,
            highlight_threshold: 0.4,
            coarse_window_s: 60.0,
            fine_window_s: 8.0,
            fine_window_max_duration_s: 600.0,
        }
    }
}

impl Settings {
    /// Defaults, then `.env`, then the process environment (which wins).
    pub fn load() -> Self {
        let cwd_env = PathBuf::from(".env");
        let file = if cwd_env.is_file() { cwd_env } else { repo_root().join(".env") };
        let mut values = std::fs::read_to_string(&file).map_or_default(|t| parse_env(&t));
        for (k, v) in std::env::vars() {
            if k.starts_with("AUTOVID_") {
                values.insert(k, v);
            }
        }
        Self::from_values(&values)
    }

    /// Settings from `AUTOVID_*` key/values only (no file, no environment): for tests.
    pub fn from_values(values: &HashMap<String, String>) -> Self {
        let mut s = Self::default();
        let get = |key: &str| values.get(&format!("AUTOVID_{key}")).map(|v| v.trim().to_string());
        macro_rules! set {
            ($field:ident, $key:literal, string) => { if let Some(v) = get($key) { s.$field = v; } };
            ($field:ident, $key:literal, path) => { if let Some(v) = get($key) { s.$field = PathBuf::from(v); } };
            ($field:ident, $key:literal, parse) => { if let Some(v) = get($key).and_then(|v| v.parse().ok()) { s.$field = v; } };
        }
        set!(data_dir, "DATA_DIR", path);
        if let Some(v) = get("FFMPEG_DIR").filter(|v| !v.is_empty()) {
            s.ffmpeg_dir = Some(PathBuf::from(v));
        }
        set!(grade, "GRADE", string);
        set!(liquid_api_key, "LIQUID_API_KEY", string);
        set!(liquid_base_url, "LIQUID_BASE_URL", string);
        set!(decision_model, "DECISION_MODEL", string);
        set!(decision_mode, "DECISION_MODE", string);
        set!(vlm_base_url, "VLM_BASE_URL", string);
        set!(vlm_api_key, "VLM_API_KEY", string);
        set!(vlm_model, "VLM_MODEL", string);
        set!(vlm_timeout_s, "VLM_TIMEOUT_S", parse);
        set!(vlm_max_retries, "VLM_MAX_RETRIES", parse);
        set!(vlm_max_tokens, "VLM_MAX_TOKENS", parse);
        set!(agent_model, "AGENT_MODEL", string);
        set!(whisper_model, "WHISPER_MODEL", string);
        set!(whispercpp_dir, "WHISPERCPP_DIR", path);
        set!(grid_interval_s, "GRID_INTERVAL_S", parse);
        set!(thumb_interval_s, "THUMB_INTERVAL_S", parse);
        set!(thumb_width, "THUMB_WIDTH", parse);
        set!(scene_threshold, "SCENE_THRESHOLD", parse);
        set!(highlight_threshold, "HIGHLIGHT_THRESHOLD", parse);
        set!(coarse_window_s, "COARSE_WINDOW_S", parse);
        set!(fine_window_s, "FINE_WINDOW_S", parse);
        set!(fine_window_max_duration_s, "FINE_WINDOW_MAX_DURATION_S", parse);
        s
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("autovid.db")
    }

    pub fn assets_dir(&self) -> PathBuf {
        self.data_dir.join("assets")
    }

    /// The model for text-only calls (story, planner): `agent_model`, else the VLM model.
    pub fn text_model(&self) -> &str {
        if self.agent_model.is_empty() { &self.vlm_model } else { &self.agent_model }
    }
}

/// `KEY=value` lines; `#` comments and blank lines skipped, surrounding quotes removed.
fn parse_env(text: &str) -> HashMap<String, String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| {
            let v = v.trim();
            let v = v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(v);
            (k.trim().to_string(), v.to_string())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_values_override_defaults() {
        let values = parse_env("# c\nAUTOVID_VLM_MODEL=\"m2\"\nAUTOVID_GRID_INTERVAL_S=4\n\nAUTOVID_FFMPEG_DIR=\nOTHER=1\n");
        let s = Settings::from_values(&values);
        assert_eq!(s.vlm_model, "m2");
        assert_eq!(s.grid_interval_s, 4.0);
        assert!(s.ffmpeg_dir.is_none());                 // empty means unset
        assert_eq!(s.decision_model, "d1:latest");       // untouched default
        assert_eq!(s.text_model(), "m2");
    }
}
