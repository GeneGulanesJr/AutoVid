//! Analysis stages of `AutoVid`, ported from the Python app:
//!
//! - [`analyze`]: phase 1 — fixed-time windows, decision-guided densify/inspect, one VLM
//!   description per window (the temporal map in `analyses`).
//! - [`refine`]: phases 2–5 — continuity, boundary verification, scene merging, segment
//!   acceptance and clip extraction (the cut stage).
//! - [`organize`]: tags, quality flags, suggested names, search, recoverable renames.
//! - [`bench`]: baseline vs decision-guided boundary benchmark on a forked catalog.

pub mod analyze;
pub mod bench;
pub mod organize;
pub mod refine;

pub use analyze::{AnalyzeResult, Vlm, analyze_asset, build_windows};
pub use bench::{BenchReport, boundary_prf, run_benchmark};
pub use organize::{OrganizeResult, apply_rename, organize_asset, search, slugify, suggested_name, undo_rename};
pub use refine::{RefineResult, cut_asset, extract_accepted};

use serde_json::Value;

/// Python truthiness of a JSON value (`if d.get("error")`).
pub(crate) fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python's `str(x)` for a JSON value (strings unquoted).
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

/// Records a stage failure like the Python `except` blocks: job error + asset status 'error'.
pub(crate) fn fail_stage(conn: &rusqlite::Connection, asset_id: &str, stage: &str, e: &autovid_core::Error) -> autovid_core::Result<()> {
    let msg = e.to_string();
    autovid_core::db::job_finish(conn, asset_id, stage, Some(&msg))?;
    conn.execute(
        "UPDATE assets SET status = 'error', error = ?1, updated_at = datetime('now') WHERE id = ?2",
        rusqlite::params![format!("{stage}: {msg}"), asset_id],
    )?;
    Ok(())
}

#[cfg(test)]
mod testutil;
