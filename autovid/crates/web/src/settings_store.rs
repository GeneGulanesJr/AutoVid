//! Settings persistence: read and update the `.env` file from the app.
//!
//! The `.env` stays the single source of truth (`Settings::load` reads it on startup). Updates
//! rewrite the file **in place**, preserving comments and unrelated lines; keys not yet present
//! are appended. Secret values never round-trip to the client — [`mask_secret`] shows only
//! set/unset.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use autovid_core::Result;
use autovid_core::config::{Settings, repo_root};
use serde_json::{Value, json};

pub struct Field {
    pub key: &'static str,
    pub label: &'static str,
    pub secret: bool,
    pub help: Option<&'static str>,
}

const fn field(key: &'static str, label: &'static str, secret: bool, help: Option<&'static str>) -> Field {
    Field { key, label, secret, help }
}

/// Keys the settings page may edit, grouped for the UI. Secrets render masked.
pub const SETTING_GROUPS: &[(&str, &[Field])] = &[
    (
        "Cloud VLM (video understanding)",
        &[
            field("AUTOVID_VLM_API_KEY", "API key", true, Some("OpenAI-compatible vision API key (Z.ai, OpenRouter, OpenAI…).")),
            field("AUTOVID_VLM_BASE_URL", "Base URL", false, None),
            field("AUTOVID_VLM_MODEL", "Model", false, Some("e.g. glm-4.6v, qwen-vl-max, gpt-4o")),
        ],
    ),
    (
        "Speech-to-text (transcribe + story)",
        &[
            field(
                "AUTOVID_WHISPER_MODEL",
                "Model",
                false,
                Some("large-v3 is the most accurate for Tagalog/Taglish; large-v3-turbo is faster."),
            ),
            field(
                "AUTOVID_WHISPERCPP_DIR",
                "whisper.cpp folder",
                false,
                Some("Holds bin/whisper-cli.exe and models/ggml-<model>.bin (AMD/Intel/NVIDIA GPU via Vulkan; see README)."),
            ),
        ],
    ),
    (
        "Decision layer (Liquid d1 API)",
        &[
            field("AUTOVID_LIQUID_API_KEY", "Liquid API key", true, Some("Key for api.liquid.ai decisions. Empty = heuristics only.")),
            field("AUTOVID_DECISION_MODEL", "Model", false, Some("d1 model name, e.g. d1:latest.")),
            field(
                "AUTOVID_DECISION_MODE",
                "Mode",
                false,
                Some("auto = use it, fall back to heuristics; d1 = require it; heuristic = never call it."),
            ),
        ],
    ),
    (
        "Pipeline",
        &[
            field(
                "AUTOVID_COARSE_WINDOW_S",
                "Coarse window (s)",
                false,
                Some("Analysis window length — a 1-hour file becomes 60 of these."),
            ),
            field(
                "AUTOVID_FINE_WINDOW_S",
                "Fine window (s)",
                false,
                Some("Clips up to 10 min are analyzed in windows this long (places a dish or reaction to ~this)."),
            ),
            field("AUTOVID_GRID_INTERVAL_S", "Grid interval (s)", false, None),
            field(
                "AUTOVID_HIGHLIGHT_THRESHOLD",
                "Highlight threshold",
                false,
                Some("Windows below this VLM score never become clips (0–1)."),
            ),
        ],
    ),
];

pub fn is_editable(key: &str) -> bool {
    SETTING_GROUPS.iter().flat_map(|(_, fields)| fields.iter()).any(|f| f.key == key)
}

/// The `.env` that `Settings::load` reads: the current folder's, else the repository root's.
pub fn env_path() -> PathBuf {
    let cwd = PathBuf::from(".env");
    if cwd.is_file() { std::path::absolute(&cwd).unwrap_or(cwd) } else { repo_root().join(".env") }
}

/// The file's lines; a BOM from "UTF-8 with BOM" editors must not corrupt the first key's name.
fn read_lines(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).lines().map(str::to_string).collect())
}

/// Set `values` in the .env file, preserving everything else.
///
/// Creates the file (from the `.env.example` beside it, if present) when missing. Empty-string
/// values keep the key present with an empty value.
pub fn upsert_env_values(values: &BTreeMap<String, String>, env_path: &Path) -> Result<()> {
    let lines = if env_path.exists() {
        read_lines(env_path)?
    } else {
        let example = env_path.with_file_name(".env.example");
        if example.exists() { read_lines(&example)? } else { Vec::new() }
    };
    let mut remaining = values.clone();
    let mut out: Vec<String> = Vec::with_capacity(lines.len() + values.len());
    for line in lines {
        let name = (!line.trim().starts_with('#')).then(|| line.split_once('=')).flatten().map(|(k, _)| k.trim());
        match name.and_then(|n| remaining.remove_entry(n)) {
            Some((name, value)) => out.push(format!("{name}={value}")),
            None => out.push(line),
        }
    }
    out.extend(remaining.into_iter().map(|(name, value)| format!("{name}={value}")));
    std::fs::write(env_path, out.join("\n") + "\n")?;
    Ok(())
}

/// Set/unset only — the masked view must never leak key material.
pub fn mask_secret(value: &str) -> String {
    if value.is_empty() { String::new() } else { "••••".into() }
}

/// Python's `str(float)`: whole numbers keep one decimal (`60.0`).
fn py_float(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e16 { format!("{x:.1}") } else { x.to_string() }
}

/// The effective value of an editable key, as the Python view's `str(getattr(settings, …))`.
fn value_of(s: &Settings, key: &str) -> String {
    match key {
        "AUTOVID_VLM_API_KEY" => s.vlm_api_key.clone(),
        "AUTOVID_VLM_BASE_URL" => s.vlm_base_url.clone(),
        "AUTOVID_VLM_MODEL" => s.vlm_model.clone(),
        "AUTOVID_WHISPER_MODEL" => s.whisper_model.clone(),
        "AUTOVID_WHISPERCPP_DIR" => s.whispercpp_dir.display().to_string(),
        "AUTOVID_LIQUID_API_KEY" => s.liquid_api_key.clone(),
        "AUTOVID_DECISION_MODEL" => s.decision_model.clone(),
        "AUTOVID_DECISION_MODE" => s.decision_mode.clone(),
        "AUTOVID_COARSE_WINDOW_S" => py_float(s.coarse_window_s),
        "AUTOVID_FINE_WINDOW_S" => py_float(s.fine_window_s),
        "AUTOVID_GRID_INTERVAL_S" => py_float(s.grid_interval_s),
        "AUTOVID_HIGHLIGHT_THRESHOLD" => py_float(s.highlight_threshold),
        _ => unreachable!("{key} is in SETTING_GROUPS but has no value_of arm"),
    }
}

/// Settings grouped for the UI, showing the **effective** values the pipeline would use (the
/// passed Settings). Secret values are masked.
pub fn current_settings_view(settings: &Settings, env_path: &Path) -> Value {
    let groups: Vec<Value> = SETTING_GROUPS
        .iter()
        .map(|(group, fields)| {
            let fields: Vec<Value> = fields
                .iter()
                .map(|f| {
                    let value = value_of(settings, f.key);
                    let mut out = json!({
                        "key": f.key, "label": f.label, "secret": f.secret,
                        "value": if f.secret { mask_secret(&value) } else { value.clone() },
                        "set": !value.is_empty(),
                    });
                    if let Some(help) = f.help {
                        out["help"] = help.into();
                    }
                    out
                })
                .collect();
            json!({"group": group, "fields": fields})
        })
        .collect();
    json!({"groups": groups, "env_path": env_path.display().to_string()})
}

/// `KEY=value` lines (core's `.env` rules): comments and blanks skipped, surrounding quotes removed.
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

/// Settings re-read after a save (restart-free): `.env`, then the process environment (which
/// wins), as `Settings::load` does. The catalog and ffmpeg folders are not editable here and
/// may come from CLI flags, so they carry over from `current`.
pub fn reload(env_path: &Path, current: &Settings) -> Settings {
    let text = std::fs::read_to_string(env_path).unwrap_or_default();
    let mut values = parse_env(text.strip_prefix('\u{feff}').unwrap_or(&text));
    values.extend(std::env::vars().filter(|(k, _)| k.starts_with("AUTOVID_")));
    let mut s = Settings::from_values(&values);
    s.data_dir.clone_from(&current.data_dir);
    s.ffmpeg_dir.clone_from(&current.ffmpeg_dir);
    s
}
