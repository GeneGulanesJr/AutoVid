//! Storyboard document: Script · Storyboard · EDL as separate artifacts.
//!
//! - **Script** — narrative only: ordered story beats with narration, dialogue and on-screen
//!   text. No timeline data. Editing a beat marks the storyboard scenes that illustrate it
//!   `stale` (deliberate propagation, never silent).
//! - **Storyboard** — ordered scenes referencing catalog segments (by id, with source ranges),
//!   plus alternates, open issues and confidence. Versioned: every save appends an immutable
//!   version; restore = save an old version as a new one.
//! - **EDL** — compiled from an approved storyboard: exact ranges and timeline positions.
//!   Re-compiling a storyboard updates the same EDL id, so render history and the staged-clip
//!   cache survive.
//!
//! Scenes must reference real segments; [`crate::agent::validate_document`] enforces that before
//! anything is stored. Documents are stored as the Python app's pydantic JSON, field for field.

use std::collections::{BTreeSet, HashMap, HashSet};

use autovid_core::edl::{self, Edl, EdlItem};
use autovid_core::{Error, Result};
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{py_list_repr, py_repr, py_round};

pub const BOARD_STATUSES: [&str; 2] = ["draft", "approved"];
pub const VERSION_ORIGINS: [&str; 5] = ["agent", "planner", "user_edit", "script_edit", "restore"];

fn cut() -> String {
    "cut".into()
}
fn half() -> f64 {
    0.5
}
fn one() -> i64 {
    1
}
fn planner() -> String {
    "planner".into()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptBeat {
    /// Stable within the script ("b1").
    pub id: String,
    /// hook | setup | development | climax | resolution | …
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub narration: String,
    #[serde(default)]
    pub dialogue: String,
    #[serde(default)]
    pub on_screen: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptDocument {
    pub storyboard_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub synopsis: String,
    #[serde(default)]
    pub beats: Vec<ScriptBeat>,
    #[serde(default = "planner")]
    pub origin: String,
}

impl Default for ScriptDocument {
    fn default() -> Self {
        Self { storyboard_id: String::new(), title: String::new(), synopsis: String::new(), beats: Vec::new(), origin: planner() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneShot {
    pub segment_id: i64,
    pub asset_id: String,
    pub source_start: f64,
    pub source_end: f64,
    #[serde(default = "cut")]
    pub transition_out: String,
}

impl SceneShot {
    pub fn new(segment_id: i64, asset_id: impl Into<String>, source_start: f64, source_end: f64) -> Self {
        Self { segment_id, asset_id: asset_id.into(), source_start, source_end, transition_out: cut() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoryboardScene {
    /// Stable within the board ("s1").
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub narrative_role: String,
    /// Script beat this scene illustrates.
    #[serde(default)]
    pub beat_id: Option<String>,
    #[serde(default)]
    pub shots: Vec<SceneShot>,
    #[serde(default)]
    pub est_duration_s: f64,
    /// e.g. "slow establisher", "beat-snapped"
    #[serde(default)]
    pub pacing: String,
    /// How the scene hands over to the next.
    #[serde(default = "cut")]
    pub transition: String,
    /// Alternative segment ids.
    #[serde(default)]
    pub alternates: Vec<i64>,
    #[serde(default)]
    pub open_issues: Vec<String>,
    #[serde(default = "half")]
    pub confidence: f64,
    /// User lock: survives regeneration.
    #[serde(default)]
    pub locked: bool,
    /// Its script beat changed after generation.
    #[serde(default)]
    pub stale: bool,
}

impl Default for StoryboardScene {
    fn default() -> Self {
        Self {
            id: String::new(),
            title: String::new(),
            description: String::new(),
            narrative_role: String::new(),
            beat_id: None,
            shots: Vec::new(),
            est_duration_s: 0.0,
            pacing: String::new(),
            transition: cut(),
            alternates: Vec::new(),
            open_issues: Vec::new(),
            confidence: 0.5,
            locked: false,
            stale: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoryboardDocument {
    #[serde(default = "one")]
    pub version: i64,
    #[serde(default)]
    pub scenes: Vec<StoryboardScene>,
    /// Requested-but-absent shots.
    #[serde(default)]
    pub missing_footage: Vec<String>,
    #[serde(default)]
    pub notes: String,
}

impl Default for StoryboardDocument {
    fn default() -> Self {
        Self { version: 1, scenes: Vec::new(), missing_footage: Vec::new(), notes: String::new() }
    }
}

impl StoryboardDocument {
    pub fn duration_s(&self) -> f64 {
        self.scenes.iter().map(|s| s.est_duration_s).sum()
    }
}

/// A `storyboards` row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Board {
    pub id: String,
    pub name: String,
    pub objective: String,
    pub style: String,
    pub target_duration_s: f64,
    /// draft | approved
    pub status: String,
    pub current_version: i64,
    pub music_path: Option<String>,
    pub mode: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

const BOARD_COLUMNS: &str =
    "id, name, objective, style, target_duration_s, status, current_version, music_path, mode, created_at, updated_at";

fn board_from_row(r: &Row) -> rusqlite::Result<Board> {
    Ok(Board {
        id: r.get(0)?,
        name: r.get(1)?,
        objective: r.get(2)?,
        style: r.get(3)?,
        target_duration_s: r.get(4)?,
        status: r.get(5)?,
        current_version: r.get(6)?,
        music_path: r.get(7)?,
        mode: r.get(8)?,
        created_at: r.get(9)?,
        updated_at: r.get(10)?,
    })
}

/// A `storyboard_versions` row (without the document).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VersionRow {
    pub version: i64,
    pub origin: String,
    pub note: Option<String>,
    pub created_at: String,
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/// Store a new board at version 1 with its script; returns the new id (Python defaults: origin
/// `planner`, no music, mode or note). Sets `document.version` and `script.storyboard_id`.
#[allow(clippy::too_many_arguments)]
pub fn create_board(
    conn: &Connection,
    name: &str,
    objective: &str,
    style: &str,
    target_duration_s: f64,
    document: &mut StoryboardDocument,
    script: &mut ScriptDocument,
    music_path: Option<&str>,
    mode: Option<&str>,
    origin: &str,
    note: Option<&str>,
) -> Result<String> {
    let board_id = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
    document.version = 1;
    script.storyboard_id.clone_from(&board_id);
    conn.execute(
        "INSERT INTO storyboards (id, name, objective, style, target_duration_s,
                                  status, current_version, music_path, mode)
         VALUES (?1, ?2, ?3, ?4, ?5, 'draft', 1, ?6, ?7)",
        params![board_id, name, objective, style, target_duration_s, music_path, mode],
    )?;
    conn.execute(
        "INSERT INTO storyboard_versions (storyboard_id, version, origin, note, document_json)
         VALUES (?1, 1, ?2, ?3, ?4)",
        params![board_id, origin, note, serde_json::to_string(&*document)?],
    )?;
    save_script(conn, script, false)?;
    Ok(board_id)
}

pub fn get_board(conn: &Connection, storyboard_id: &str) -> Result<Board> {
    conn.query_row(&format!("SELECT {BOARD_COLUMNS} FROM storyboards WHERE id = ?1"), [storyboard_id], board_from_row)
        .optional()?
        .ok_or_else(|| Error::new(format!("Unknown storyboard {}", py_repr(storyboard_id))))
}

/// Every board with its version count, most recently updated first.
pub fn list_boards(conn: &Connection) -> Result<Vec<(Board, i64)>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {BOARD_COLUMNS}, (SELECT COUNT(*) FROM storyboard_versions v
                                 WHERE v.storyboard_id = b.id) AS versions
         FROM storyboards b ORDER BY b.updated_at DESC"
    ))?;
    let rows = stmt.query_map([], |r| Ok((board_from_row(r)?, r.get(11)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Append a new version and make it current. Never overwrites history.
pub fn save_document(
    conn: &Connection,
    storyboard_id: &str,
    document: &mut StoryboardDocument,
    origin: &str,
    note: Option<&str>,
) -> Result<i64> {
    get_board(conn, storyboard_id)?;
    let max: i64 = conn.query_row(
        "SELECT COALESCE(MAX(version), 0) FROM storyboard_versions WHERE storyboard_id = ?1",
        [storyboard_id],
        |r| r.get(0),
    )?;
    let version = max + 1;
    document.version = version;
    conn.execute(
        "INSERT INTO storyboard_versions (storyboard_id, version, origin, note, document_json)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![storyboard_id, version, origin, note, serde_json::to_string(&*document)?],
    )?;
    conn.execute(
        "UPDATE storyboards SET current_version = ?1, updated_at = datetime('now') WHERE id = ?2",
        params![version, storyboard_id],
    )?;
    Ok(version)
}

/// A stored version (`None` = the latest) and its number.
pub fn load_document(conn: &Connection, storyboard_id: &str, version: Option<i64>) -> Result<(StoryboardDocument, i64)> {
    get_board(conn, storyboard_id)?;
    let row: Option<(String, i64)> = match version {
        None => conn.query_row(
            "SELECT document_json, version FROM storyboard_versions
             WHERE storyboard_id = ?1 ORDER BY version DESC LIMIT 1",
            [storyboard_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        ),
        Some(v) => conn.query_row(
            "SELECT document_json, version FROM storyboard_versions
             WHERE storyboard_id = ?1 AND version = ?2",
            params![storyboard_id, v],
            |r| Ok((r.get(0)?, r.get(1)?)),
        ),
    }
    .optional()?;
    let (json, v) = row.ok_or_else(|| {
        let want = version.map_or("None".into(), |v| v.to_string());
        Error::new(format!("Storyboard {} has no version {want}", py_repr(storyboard_id)))
    })?;
    Ok((serde_json::from_str(&json)?, v))
}

pub fn list_versions(conn: &Connection, storyboard_id: &str) -> Result<Vec<VersionRow>> {
    let mut stmt = conn.prepare(
        "SELECT version, origin, note, created_at FROM storyboard_versions
         WHERE storyboard_id = ?1 ORDER BY version",
    )?;
    let rows = stmt.query_map([storyboard_id], |r| {
        Ok(VersionRow { version: r.get(0)?, origin: r.get(1)?, note: r.get(2)?, created_at: r.get(3)? })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Restore = save an old version as a new one (origin `restore`, as the Python web API does);
/// returns the new version.
pub fn restore_version(conn: &Connection, storyboard_id: &str, version: i64) -> Result<i64> {
    let (mut document, from) = load_document(conn, storyboard_id, Some(version))?;
    save_document(conn, storyboard_id, &mut document, "restore", Some(&format!("restored from v{from}")))
}

pub fn set_status(conn: &Connection, storyboard_id: &str, status: &str) -> Result<()> {
    if !BOARD_STATUSES.contains(&status) {
        return Err(Error::new("status must be one of ('draft', 'approved')"));
    }
    let n = conn.execute(
        "UPDATE storyboards SET status = ?1, updated_at = datetime('now') WHERE id = ?2",
        params![status, storyboard_id],
    )?;
    if n == 0 {
        return Err(Error::new(format!("Unknown storyboard {}", py_repr(storyboard_id))));
    }
    Ok(())
}

/// Store the script and mark scenes whose beat changed `stale` (Python default `bump_version`
/// true).
///
/// Deliberate propagation: an edit never silently rewrites the storyboard — scenes referencing a
/// changed beat are flagged for review, and regeneration clears the flag.
pub fn save_script(conn: &Connection, script: &ScriptDocument, bump_version: bool) -> Result<()> {
    let old: Option<Option<String>> = conn
        .query_row("SELECT beats_json FROM scripts WHERE storyboard_id = ?1", [&script.storyboard_id], |r| r.get(0))
        .optional()?;
    let mut changed: BTreeSet<String> = BTreeSet::new();
    if let Some(old) = old {
        let old_beats: Vec<Value> = match serde_json::from_str(old.as_deref().filter(|j| !j.is_empty()).unwrap_or("[]")) {
            Ok(Value::Array(beats)) => beats,
            _ => Vec::new(),
        };
        // a later beat with the same id wins, as in a dict comprehension
        let by_id: HashMap<&Value, &Value> = old_beats.iter().filter_map(|b| Some((b.get("id")?, b))).collect();
        for beat in &script.beats {
            if let Some(prev) = by_id.get(&Value::String(beat.id.clone())) {
                let differs = |k: &str, v: &str| prev.get(k) != Some(&Value::String(v.to_string()));
                if differs("narration", &beat.narration)
                    || differs("dialogue", &beat.dialogue)
                    || differs("on_screen", &beat.on_screen)
                {
                    changed.insert(beat.id.clone());
                }
            }
        }
    }

    // Stale flags are applied to the in-memory document and land in the NEW version only —
    // stored versions are never rewritten, so restoring an old version restores exactly what
    // was saved then.
    let (mut document, _) = load_document(conn, &script.storyboard_id, None)?;
    let stale: HashSet<String> = document
        .scenes
        .iter()
        .filter(|s| s.beat_id.as_ref().is_some_and(|b| changed.contains(b)))
        .map(|s| s.id.clone())
        .collect();
    for scene in &mut document.scenes {
        if stale.contains(&scene.id) {
            scene.stale = true;
        }
    }

    conn.execute(
        "INSERT INTO scripts (id, storyboard_id, title, synopsis, beats_json, origin,
                              created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, datetime('now'), datetime('now'))
         ON CONFLICT(storyboard_id) DO UPDATE SET
             id = excluded.id, title = excluded.title, synopsis = excluded.synopsis,
             beats_json = excluded.beats_json, origin = excluded.origin,
             updated_at = datetime('now')",
        params![
            uuid::Uuid::new_v4().simple().to_string()[..12].to_string(),
            script.storyboard_id,
            script.title,
            script.synopsis,
            autovid_llm::py_json_dumps(&script.beats, false),
            script.origin
        ],
    )?;
    if bump_version && !changed.is_empty() {
        let ids: Vec<String> = changed.into_iter().collect();
        let note = format!("script changed for beats {}", py_list_repr(&ids));
        save_document(conn, &script.storyboard_id, &mut document, "script_edit", Some(&note))?;
    }
    Ok(())
}

pub fn load_script(conn: &Connection, storyboard_id: &str) -> Result<Option<ScriptDocument>> {
    let row: Option<(String, String, Option<String>, String)> = conn
        .query_row(
            "SELECT title, synopsis, beats_json, origin FROM scripts WHERE storyboard_id = ?1",
            [storyboard_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .optional()?;
    let Some((title, synopsis, beats, origin)) = row else { return Ok(None) };
    Ok(Some(ScriptDocument {
        storyboard_id: storyboard_id.into(),
        title,
        synopsis,
        beats: serde_json::from_str(beats.as_deref().filter(|j| !j.is_empty()).unwrap_or("[]"))?,
        origin,
    }))
}

/// The EDL previously compiled from a storyboard, if any (re-compile keeps its id so render
/// history and the staged-clip cache survive).
pub fn find_for_storyboard(conn: &Connection, storyboard_id: &str) -> Result<Option<Edl>> {
    let json: Option<String> = conn
        .query_row(
            "SELECT items_json FROM edls WHERE storyboard_id = ?1 ORDER BY updated_at DESC",
            [storyboard_id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(json.map(|j| serde_json::from_str(&j)).transpose()?)
}

// ---------------------------------------------------------------------------
// Compile: storyboard → EDL
// ---------------------------------------------------------------------------

/// Turn the current storyboard version into an editable EDL.
///
/// Scenes compile in order; the last shot of a scene keeps its own outgoing transition.
/// Re-compiling updates the EDL previously compiled from this storyboard (same id) so re-renders
/// reuse staged clips.
pub fn compile_to_edl(conn: &Connection, storyboard_id: &str) -> Result<Edl> {
    let row = get_board(conn, storyboard_id)?;
    let (mut document, _) = load_document(conn, storyboard_id, None)?;
    if document.scenes.is_empty() {
        return Err(Error::new("storyboard has no scenes to compile"));
    }

    // Resolve each referenced segment's real asset (agent-produced shots carry no asset_id —
    // the catalog is the source of truth, not the model).
    let seg_ids: BTreeSet<i64> = document.scenes.iter().flat_map(|s| s.shots.iter().map(|sh| sh.segment_id)).collect();
    let placeholders = vec!["?"; seg_ids.len()].join(",");
    let mut stmt = conn.prepare(&format!("SELECT id, asset_id FROM segments WHERE id IN ({placeholders})"))?;
    let asset_of: HashMap<i64, String> = stmt
        .query_map(params_from_iter(&seg_ids), |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let asset = |sh: &SceneShot| asset_of.get(&sh.segment_id).cloned().unwrap_or_else(|| sh.asset_id.clone());
    let music = row.music_path.as_deref().is_some_and(|m| !m.is_empty());
    if !music {
        // music cuts sit on beats; only clip-audio edits get their tails settled
        let shots = document.scenes.iter_mut().flat_map(|s| s.shots.iter_mut());
        let mut probe: Vec<EdlItem> = Vec::new();
        let mut refs: Vec<&mut SceneShot> = Vec::new();
        for sh in shots {
            probe.push(EdlItem::new(sh.segment_id, asset(sh), sh.source_start, sh.source_end));
            refs.push(sh);
        }
        edl::settle_ends(conn, &mut probe)?;
        for (sh, p) in refs.into_iter().zip(probe) {
            sh.source_end = p.source_end;
        }
    }

    let mut items = Vec::new();
    let mut timeline = 0.0;
    for scene in &document.scenes {
        if scene.shots.is_empty() {
            return Err(Error::new(format!("scene {} has no shots — every scene needs footage", py_repr(&scene.id))));
        }
        for (j, shot) in scene.shots.iter().enumerate() {
            let span = shot.source_end - shot.source_start;
            let last_of_scene = j == scene.shots.len() - 1;
            items.push(EdlItem {
                transition_out: if last_of_scene { shot.transition_out.clone() } else { "cut".into() },
                note: scene.title.clone(),
                timeline_start: Some(py_round(timeline, 3)),
                timeline_end: Some(py_round(timeline + span, 3)),
                audio: if music { "music" } else { "clip" }.into(),
                ..EdlItem::new(shot.segment_id, asset(shot), py_round(shot.source_start, 3), py_round(shot.source_end, 3))
            });
            timeline += span;
        }
    }

    let mut board = find_for_storyboard(conn, storyboard_id)?.unwrap_or_default();
    board.name = row.name;
    board.objective = row.objective;
    board.style = row.style;
    board.target_duration_s = row.target_duration_s;
    board.music_path = row.music_path;
    board.mode = row.mode;
    board.storyboard_id = Some(storyboard_id.into());
    board.items = items;

    let validation = crate::validate::validate_edl(conn, &board)?;
    if !validation.ok() {
        let details = validation.errors.iter().map(|e| e.message.as_str()).collect::<Vec<_>>().join("; ");
        return Err(Error::new(format!("storyboard does not compile: {details}")));
    }
    edl::save(conn, &mut board)?;
    Ok(board)
}

// ---------------------------------------------------------------------------
// Deterministic fallback: catalog selection wrapped into the document model.
// Same contract as the agent (real segments only) without any LLM call.
// ---------------------------------------------------------------------------

/// Wrap planner-selected items into scenes + beats (origin `planner`).
pub fn board_from_edl(board: &Edl, name: &str, objective: &str, _style: &str) -> (StoryboardDocument, ScriptDocument) {
    let mut scenes = Vec::new();
    let mut beats = Vec::new();
    for (n, item) in board.items.iter().enumerate() {
        let i = n + 1;
        let (scene_id, beat_id) = (format!("s{i}"), format!("b{i}"));
        scenes.push(StoryboardScene {
            id: scene_id,
            title: if item.note.is_empty() { format!("Scene {i}") } else { item.note.clone() },
            description: format!("Catalog segment {} ({:.1}–{:.1}s).", item.clip_id, item.source_start, item.source_end),
            narrative_role: "footage".into(),
            beat_id: Some(beat_id.clone()),
            shots: vec![SceneShot {
                transition_out: item.transition_out.clone(),
                ..SceneShot::new(item.clip_id, item.asset_id.clone(), item.source_start, item.source_end)
            }],
            est_duration_s: py_round(item.source_end - item.source_start, 3),
            pacing: if item.beat_ref.is_some() { "beat-snapped" } else { "" }.into(),
            transition: item.transition_out.clone(),
            confidence: 0.5,
            ..StoryboardScene::default()
        });
        beats.push(ScriptBeat { id: beat_id, role: "footage".into(), ..ScriptBeat::default() });
    }
    let document = StoryboardDocument { version: 1, scenes, ..StoryboardDocument::default() };
    let script = ScriptDocument {
        storyboard_id: String::new(),
        title: name.into(),
        synopsis: objective.into(),
        beats,
        origin: "planner".into(),
    };
    (document, script)
}

/// Planner-path storyboard: selection without any model call.
#[allow(clippy::too_many_arguments)]
pub fn build_deterministic(
    conn: &Connection,
    objective: &str,
    target_duration_s: f64,
    style: &str,
    name: &str,
    music_path: Option<&str>,
    mode: Option<&str>,
) -> Result<String> {
    let board = crate::storyboard::select_clips(conn, objective, target_duration_s, style, name, false)?;
    let (mut document, mut script) = board_from_edl(&board, name, objective, style);
    create_board(
        conn,
        name,
        objective,
        style,
        target_duration_s,
        &mut document,
        &mut script,
        music_path,
        mode,
        "planner",
        Some("deterministic planner (no agent)"),
    )
}
