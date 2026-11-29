//! Edit Decision List: an ordered list of source spans with exact timestamps. Stored as JSON in
//! `edls.items_json`, field for field the Python app's pydantic model (unknown fields ignored,
//! missing ones defaulted), so EDLs made by either load in the other.

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Shorter shots read as a cut that came too early.
pub const MIN_SHOT_S: f64 = 2.0;
/// Breath after the last word before cutting.
pub const LINE_PAD_S: f64 = 0.3;

fn cut() -> String {
    "cut".into()
}
fn music() -> String {
    "music".into()
}
fn one_f() -> f64 {
    1.0
}
fn one_i() -> i64 {
    1
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdlItem {
    /// segments.id
    pub clip_id: i64,
    pub asset_id: String,
    pub source_start: f64,
    pub source_end: f64,
    #[serde(default = "cut")]
    pub transition_in: String,
    #[serde(default = "cut")]
    pub transition_out: String,
    #[serde(default)]
    pub note: String,
    /// Music-driven editing: position in the output timeline.
    #[serde(default)]
    pub timeline_start: Option<f64>,
    #[serde(default)]
    pub timeline_end: Option<f64>,
    /// Musical event this cut targets, e.g. "beat 24".
    #[serde(default)]
    pub beat_ref: Option<String>,
    #[serde(default = "one_f")]
    pub speed: f64,
    /// music (song only) | clip (footage sound only) | duck (both, song under the voice)
    #[serde(default = "music")]
    pub audio: String,
    /// Colour look picked by d1; None = the default grade.
    #[serde(default)]
    pub look: Option<String>,
    /// 0 too dark, 1 fine, 2 too bright.
    #[serde(default = "one_i")]
    pub exposure: i64,
}

impl EdlItem {
    pub fn new(clip_id: i64, asset_id: impl Into<String>, source_start: f64, source_end: f64) -> Self {
        Self {
            clip_id,
            asset_id: asset_id.into(),
            source_start,
            source_end,
            transition_in: cut(),
            transition_out: cut(),
            note: String::new(),
            timeline_start: None,
            timeline_end: None,
            beat_ref: None,
            speed: 1.0,
            audio: music(),
            look: None,
            exposure: 1,
        }
    }

    pub fn span(&self) -> f64 {
        self.source_end - self.source_start
    }
}

fn new_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}
fn rough_cut() -> String {
    "rough-cut".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Edl {
    #[serde(default = "new_id")]
    pub id: String,
    #[serde(default = "rough_cut")]
    pub name: String,
    #[serde(default)]
    pub objective: String,
    #[serde(default)]
    pub style: String,
    #[serde(default)]
    pub target_duration_s: f64,
    #[serde(default)]
    pub items: Vec<EdlItem>,
    #[serde(default)]
    pub created_at: Option<String>,
    // music-driven editing
    #[serde(default)]
    pub music_path: Option<String>,
    /// Song in-point: where in the song playback starts.
    #[serde(default)]
    pub music_offset_s: f64,
    /// Timeline position where the song comes in.
    #[serde(default)]
    pub music_start_s: f64,
    /// beat | cinematic | hybrid
    #[serde(default)]
    pub mode: Option<String>,
    /// Provenance: EDL compiled from a storyboard.
    #[serde(default)]
    pub storyboard_id: Option<String>,
    /// Script stage: the story plan the cut was checked against.
    #[serde(default)]
    pub story: Option<serde_json::Value>,
}

impl Default for Edl {
    fn default() -> Self {
        Self {
            id: new_id(),
            name: rough_cut(),
            objective: String::new(),
            style: String::new(),
            target_duration_s: 0.0,
            items: Vec::new(),
            created_at: None,
            music_path: None,
            music_offset_s: 0.0,
            music_start_s: 0.0,
            mode: None,
            storyboard_id: None,
            story: None,
        }
    }
}

impl Edl {
    /// Timeline placement wins as soon as any item has it; else the sum of the spans.
    pub fn duration_s(&self) -> f64 {
        let ends: Vec<f64> = self.items.iter().filter_map(|i| i.timeline_end).collect();
        if ends.is_empty() {
            self.items.iter().map(EdlItem::span).sum()
        } else {
            ends.into_iter().fold(f64::MIN, f64::max)
        }
    }
}

pub fn save(conn: &Connection, edl: &mut Edl) -> Result<()> {
    if edl.created_at.is_none() {
        edl.created_at = Some(conn.query_row("SELECT strftime('%Y-%m-%dT%H:%M:%S+00:00','now')", [], |r| r.get(0))?);
    }
    conn.execute(
        "INSERT INTO edls (id, name, objective, style, target_duration_s, items_json, storyboard_id, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, datetime('now'))
         ON CONFLICT(id) DO UPDATE SET
             name = excluded.name, objective = excluded.objective, style = excluded.style,
             target_duration_s = excluded.target_duration_s, items_json = excluded.items_json,
             storyboard_id = excluded.storyboard_id, updated_at = datetime('now')",
        params![
            edl.id,
            edl.name,
            edl.objective,
            edl.style,
            edl.target_duration_s,
            serde_json::to_string(edl)?,
            edl.storyboard_id,
            edl.created_at
        ],
    )?;
    Ok(())
}

pub fn load(conn: &Connection, edl_id: &str) -> Result<Edl> {
    let json: Option<String> = conn
        .query_row("SELECT items_json FROM edls WHERE id = ?1", params![edl_id], |r| r.get(0))
        .optional()?;
    let json = json.ok_or_else(|| Error::new(format!("Unknown EDL {edl_id:?}")))?;
    Ok(serde_json::from_str(&json)?)
}

/// (id, name, style, duration, `updated_at`) of one EDL row.
pub type EdlRow = (String, String, String, f64, String);

/// Every EDL, newest first.
pub fn list(conn: &Connection) -> Result<Vec<EdlRow>> {
    let mut stmt =
        conn.prepare("SELECT id, name, style, target_duration_s, updated_at FROM edls ORDER BY updated_at DESC")?;
    let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Push each shot's end later so it never cuts mid-sentence or flashes by: ends only move later,
/// never past the shot's segment end, and never into a later shot cut from the same take.
pub fn settle_ends(conn: &Connection, items: &mut [EdlItem]) -> Result<()> {
    let starts: Vec<(String, f64)> = items.iter().map(|i| (i.asset_id.clone(), i.source_start)).collect();
    for (n, item) in items.iter_mut().enumerate() {
        let seg_end: Option<f64> = conn
            .query_row("SELECT end_s FROM segments WHERE id = ?1", params![item.clip_id], |r| r.get(0))
            .optional()?;
        let later = starts
            .iter()
            .enumerate()
            .filter(|(k, (a, s))| *k != n && *a == item.asset_id && *s > item.source_start)
            .map(|(_, (_, s))| *s);
        let cap = later.fold(seg_end.unwrap_or(item.source_end), f64::min);
        let mut end = item.source_end.max(item.source_start + MIN_SHOT_S);
        let line: Option<f64> = conn.query_row(
            "SELECT MAX(end_s) FROM transcripts WHERE asset_id = ?1 AND start_s < ?2 AND end_s > ?2",
            params![item.asset_id, end],
            |r| r.get(0),
        )?;
        if let Some(line) = line {
            end = end.max(line + LINE_PAD_S);
        }
        item.source_end = round3(item.source_end.max(end.min(cap)));
    }
    Ok(())
}

pub fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_python_json_and_round_trips() {
        // shape written by the Python app's model_dump_json (extra fields are ignored)
        let py = r#"{"id":"47e043674496","name":"tarlac-vlog-music1","objective":"","style":"","target_duration_s":0.0,
            "items":[{"clip_id":3,"asset_id":"a_1","source_start":1.0,"source_end":4.5,"transition_in":"cut",
            "transition_out":"fade","note":"x","timeline_start":null,"timeline_end":null,"beat_ref":"beat 26",
            "speed":1.0,"audio":"duck","look":"lush","exposure":0,"future_field":1}],
            "created_at":"2026-11-29T09:00:00+00:00","music_path":"song.mp3","music_offset_s":4.9,"music_start_s":6.0,
            "mode":null,"storyboard_id":null,"story":{"premise":"p"}}"#;
        let e: Edl = serde_json::from_str(py).unwrap();
        assert_eq!(e.items[0].look.as_deref(), Some("lush"));
        assert_eq!(e.items[0].exposure, 0);
        assert_eq!(e.music_start_s, 6.0);
        assert!((e.duration_s() - 3.5).abs() < 1e-9);
        let back: Edl = serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
        assert_eq!(back, e);
        // an old item with only the required fields gets the defaults
        let old: EdlItem = serde_json::from_str(r#"{"clip_id":1,"asset_id":"a","source_start":0,"source_end":2}"#).unwrap();
        assert_eq!((old.audio.as_str(), old.exposure, old.speed), ("music", 1, 1.0));
    }
}
