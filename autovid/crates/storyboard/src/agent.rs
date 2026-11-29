//! Storyboard Agent: narrative planning over the structured footage catalog.
//!
//! Consumes a *catalog digest* (eligible segments) — never raw video — and produces a Script +
//! Storyboard document. Hard rules:
//!
//! - The agent must reference **real** segment ids and stay inside their spans;
//!   [`validate_document`] is the hallucination gate. Invalid output gets exactly one bounded
//!   repair round, then the caller falls back to the deterministic planner
//!   ([`crate::doc::build_deterministic`]).
//! - The agent plans; the application executes. It can request missing shots
//!   (`missing_footage`), never invent them.
//! - Regeneration is scoped: a single scene, or the whole board with user-locked scenes preserved
//!   verbatim at their positions ([`merge_locked`]).
//!
//! No API key configured → the caller should skip straight to the fallback;
//! [`AgentError::Unavailable`] signals any LLM-answer/validation failure.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use autovid_core::{Error, Result};
use autovid_llm::VlmClient;
use autovid_llm::vlm::extract_json;
use rusqlite::{Connection, params_from_iter};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::doc::{
    self, Board, SceneShot, ScriptBeat, ScriptDocument, StoryboardDocument, StoryboardScene,
};
use crate::pyjson::{dumps_indent, model_dump_indent};
use crate::storyboard::{by_rank, load_candidates};
use crate::{py_list_repr, py_repr, py_round, py_str};

pub const SPAN_TOLERANCE_S: f64 = 0.05;

pub const SYSTEM_PROMPT: &str = r#"You are the AutoVid Storyboard Agent: a narrative planner. You receive a catalog digest of REAL footage segments (ids, source spans, descriptions, tags, scores) plus the user's objective, target duration and style. You select and order existing footage into a storyboard. You must never invent segment ids or timestamps. Answer with STRICT JSON only (no markdown, no prose) with exactly these keys:
"title": short title for the edit;
"synopsis": one or two sentences describing the story arc;
"beats": list of {"id": "b1", "role": "hook|setup|development|climax|resolution", "narration": "voice-over line", "on_screen": "on-screen text or empty", "dialogue": "empty"};
"scenes": list of {"id": "s1", "title": "...", "description": "what this scene shows", "narrative_role": "hook|setup|development|climax|resolution", "beat_id": "b1", "shots": [{"segment_id": 123, "source_start": 0.5, "source_end": 4.0, "transition_out": "cut|fade"}], "pacing": "e.g. slow establisher", "transition": "cut|fade", "open_issues": [], "confidence": 0.0-1.0};
"alternates": list of {"scene_id": "s1", "segment_ids": [456]} — alternative EXISTING segments, one entry per scene that has one;
"missing_footage": list of strings — shots the story needs but the catalog lacks.
Rules: use ONLY segment ids from the digest; source ranges must stay within the segment's span; summed shot durations should approach the target duration; every scene needs at least one shot and a beat_id defined in "beats"; do not reuse one segment in two scenes unless nothing else fits."#;

const SCENE_ANSWER: &str = r#"Answer with STRICT JSON only: a single scene object {"id": "...", "title": "...", "description": "...", "narrative_role": "...", "beat_id": "...", "shots": [{"segment_id": 0, "source_start": 0.0, "source_end": 0.0, "transition_out": "cut|fade"}], "pacing": "...", "transition": "cut|fade", "open_issues": [], "confidence": 0.0-1.0} using only real segment ids from the digest. Keep the scene's id."#;

/// Why the agent produced no storyboard.
#[derive(Debug)]
pub enum AgentError {
    /// The agent could not produce a catalog-valid storyboard (Python `AgentUnavailable`, or a
    /// malformed answer): callers fall back.
    Unavailable(String),
    /// Anything else (the VLM call itself, the catalog): propagates, as in the Python app.
    Other(Error),
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => f.write_str(m),
            Self::Other(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for AgentError {}

impl From<Error> for AgentError {
    fn from(e: Error) -> Self {
        Self::Other(e)
    }
}

impl From<AgentError> for Error {
    fn from(e: AgentError) -> Self {
        match e {
            AgentError::Unavailable(m) => Error::new(m),
            AgentError::Other(e) => e,
        }
    }
}

type AgentResult<T> = std::result::Result<T, AgentError>;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DigestSegment {
    pub id: i64,
    pub clip: String,
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    pub score: f64,
    pub description: String,
    pub tags: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Digest {
    pub segments: Vec<DigestSegment>,
    pub note: String,
}

/// Compact digest of the top-scoring storyboard-eligible segments, listed in filming order
/// (Python default `limit` 150).
pub fn build_digest(conn: &Connection, limit: usize) -> Result<Digest> {
    let candidates = load_candidates(conn)?;
    if candidates.is_empty() {
        return Err(Error::new(crate::storyboard::NO_SEGMENTS));
    }
    let mut ranked = candidates.clone();
    ranked.sort_by(by_rank);
    ranked.truncate(limit);
    let ids: Vec<i64> = ranked.iter().map(|c| c.segment_id).collect();
    let placeholders = vec!["?"; ids.len()].join(",");
    let mut stmt = conn.prepare(&format!(
        "SELECT s.id, s.description, s.tags_json, a.original_name FROM segments s
         JOIN assets a ON a.id = s.asset_id WHERE s.id IN ({placeholders})"
    ))?;
    let rows = stmt
        .query_map(params_from_iter(&ids), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<String>>(2)?, r.get::<_, String>(3)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let clip: HashMap<i64, String> = rows.iter().map(|r| (r.0, r.3.clone())).collect();
    let descriptions: HashMap<i64, (String, Value)> = rows
        .into_iter()
        .map(|(id, desc, tags, _)| {
            let tags = tags.filter(|t| !t.is_empty()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Array(vec![]));
            (id, (desc.unwrap_or_default(), tags))
        })
        .collect();
    let clip_of = |id: i64| clip.get(&id).map_or("", String::as_str);
    // Camera file names (DJI_<YYYYMMDDhhmmss>_…) sort in capture order: the story needs the timeline.
    ranked.sort_by(|a, b| clip_of(a.segment_id).cmp(clip_of(b.segment_id)).then(a.start_s.total_cmp(&b.start_s)));
    let segments: Vec<DigestSegment> = ranked
        .iter()
        .map(|c| {
            let (description, tags) = descriptions.get(&c.segment_id).cloned().unwrap_or((String::new(), Value::Array(vec![])));
            DigestSegment {
                id: c.segment_id,
                clip: clip_of(c.segment_id).into(),
                start: py_round(c.start_s, 2),
                end: py_round(c.end_s, 2),
                duration: py_round(c.duration_s(), 2),
                score: py_round(c.score(), 3),
                description: description.chars().take(220).collect(),
                tags,
            }
        })
        .collect();
    let head = if segments.len() < candidates.len() {
        format!("{} eligible segments total, showing the top {} by score. ", candidates.len(), segments.len())
    } else {
        "All eligible segments shown. ".into()
    };
    Ok(Digest {
        segments,
        note: head
            + "Segments are listed in filming order ('clip' is the camera file name; for DJI_\
               <YYYYMMDDhhmmss> names that is the capture date and time). 'start'/'end' are the \
               segment's source span in seconds.",
    })
}

/// Hallucination gate: every reference must resolve in the catalog.
///
/// Returns a list of error strings (empty = valid). Beyond-span trims are allowed here
/// (compile-time EDL validation warns, and still blocks beyond-asset ranges); unknown ids and
/// impossible ranges are errors.
pub fn validate_document(conn: &Connection, document: &StoryboardDocument, script: &ScriptDocument) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    let beat_ids: HashSet<&str> = script.beats.iter().map(|b| b.id.as_str()).collect();
    if beat_ids.len() != script.beats.len() {
        errors.push("duplicate beat ids in script".to_string());
    }

    let seg_ids: BTreeSet<i64> =
        document.scenes.iter().flat_map(|s| s.shots.iter().map(|sh| sh.segment_id).chain(s.alternates.iter().copied())).collect();
    let mut spans: HashMap<i64, (f64, f64, f64)> = HashMap::new();
    if !seg_ids.is_empty() {
        let placeholders = vec!["?"; seg_ids.len()].join(",");
        let mut stmt = conn.prepare(&format!(
            "SELECT s.id, s.start_s, s.end_s, a.duration_s
             FROM segments s JOIN assets a ON a.id = s.asset_id
             WHERE s.id IN ({placeholders})"
        ))?;
        spans = stmt
            .query_map(params_from_iter(&seg_ids), |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?, r.get(3)?))))?
            .collect::<rusqlite::Result<_>>()?;
    }

    let mut scene_ids = HashSet::new();
    for scene in &document.scenes {
        let sid = py_repr(&scene.id);
        if !scene_ids.insert(scene.id.as_str()) {
            errors.push(format!("duplicate scene id {sid}"));
        }
        if let Some(beat) = &scene.beat_id
            && !beat_ids.contains(beat.as_str())
        {
            errors.push(format!("scene {sid} references unknown beat {}", py_repr(beat)));
        }
        if scene.shots.is_empty() {
            errors.push(format!("scene {sid} has no shots"));
        }
        for shot in &scene.shots {
            let Some(&(start, end, duration)) = spans.get(&shot.segment_id) else {
                errors.push(format!("scene {sid} references unknown segment {}", shot.segment_id));
                continue;
            };
            if shot.source_end <= shot.source_start {
                errors.push(format!("scene {sid} segment {}: empty/reversed range", shot.segment_id));
            } else if (shot.source_start < start - SPAN_TOLERANCE_S || shot.source_end > end + SPAN_TOLERANCE_S)
                && (shot.source_end > duration + 0.25 || shot.source_start < 0.0)
            {
                errors.push(format!("scene {sid} segment {}: range leaves the asset (0–{duration:.2}s)", shot.segment_id));
            }
        }
        for alt in &scene.alternates {
            if !spans.contains_key(alt) {
                errors.push(format!("scene {sid} lists unknown alternate segment {alt}"));
            }
        }
    }
    Ok(errors)
}

/// Keep user-locked scenes at their relative positions; fill the rest from the regenerated
/// document, in its order. Deterministic — the agent never has to cooperate for locked scenes to
/// survive. Ids stay unique: a fresh scene colliding with a locked id is renamed.
pub fn merge_locked(old_doc: &StoryboardDocument, new_doc: StoryboardDocument) -> StoryboardDocument {
    if !old_doc.scenes.iter().any(|s| s.locked) {
        return new_doc;
    }
    let StoryboardDocument { version, scenes, missing_footage, notes } = new_doc;
    let mut fresh = scenes.into_iter();
    let mut merged = Vec::new();
    for old in &old_doc.scenes {
        if old.locked {
            merged.push(old.clone());
        } else if let Some(next) = fresh.next() {
            merged.push(next);
        }
    }
    merged.extend(fresh); // a longer regeneration appends the remainder
    let mut placed: HashSet<String> = HashSet::new();
    let mut counter = 0;
    let mut out = Vec::new();
    for mut scene in merged {
        if placed.contains(&scene.id) {
            counter += 1;
            while placed.contains(&format!("s{counter}")) {
                counter += 1;
            }
            scene.id = format!("s{counter}");
        }
        placed.insert(scene.id.clone());
        out.push(scene);
    }
    StoryboardDocument { version, scenes: out, missing_footage, notes }
}

// ---------------------------------------------------------------------------
// Untrusted answer parsing with Python semantics (`x or default`, `int(x)`, `float(x)`): any
// shape problem is a parse failure, which callers turn into their documented fallback.
// ---------------------------------------------------------------------------

type Parse<T> = std::result::Result<T, String>;

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn obj(v: &Value) -> Parse<&Map<String, Value>> {
    v.as_object().ok_or_else(|| format!("expected an object, got {v}"))
}

/// `m.get(key) or None` as Python sees it (missing and null are both `None`).
fn field<'v>(m: &'v Map<String, Value>, key: &str) -> Option<&'v Value> {
    m.get(key).filter(|v| truthy(v))
}

/// `m.get(key) or default` into a `str` field.
fn text(m: &Map<String, Value>, key: &str, default: &str) -> Parse<String> {
    match field(m, key) {
        None => Ok(default.into()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(format!("{key}: Input should be a valid string")),
    }
}

/// `str(m.get(key) or "")`.
fn str_of(m: &Map<String, Value>, key: &str) -> String {
    field(m, key).map_or_else(String::new, py_str)
}

fn py_float(v: &Value) -> Parse<f64> {
    match v {
        Value::Number(n) => n.as_f64().ok_or_else(|| "bad number".into()),
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        Value::String(s) => s.trim().parse().map_err(|_| format!("could not convert string to float: {}", py_repr(s))),
        other => Err(format!("float() argument must be a string or a real number, not {other}")),
    }
}

/// `float(m.get(key) or default)`.
fn float_or(m: &Map<String, Value>, key: &str, default: f64) -> Parse<f64> {
    field(m, key).map_or(Ok(default), py_float)
}

fn py_int(v: &Value) -> Parse<i64> {
    match v {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64))
            .ok_or_else(|| format!("cannot convert {n} to integer")),
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::String(s) => s.trim().parse().map_err(|_| format!("invalid literal for int() with base 10: {}", py_repr(s))),
        other => Err(format!("int() argument must be a string or a real number, not {other}")),
    }
}

/// `(x or [])` iterated: lists, strings (characters) and objects (keys).
fn items(v: Option<&Value>) -> Parse<Vec<Value>> {
    match v.filter(|v| truthy(v)) {
        None => Ok(Vec::new()),
        Some(Value::Array(a)) => Ok(a.clone()),
        Some(Value::String(s)) => Ok(s.chars().map(|c| Value::String(c.into())).collect()),
        Some(Value::Object(o)) => Ok(o.keys().map(|k| Value::String(k.clone())).collect()),
        Some(other) => Err(format!("{other} is not iterable")),
    }
}

fn transition(v: Option<&Value>) -> String {
    if v.and_then(Value::as_str) == Some("fade") { "fade" } else { "cut" }.into()
}

/// The `shots` of a scene answer and their summed length.
fn parse_shots(m: &Map<String, Value>) -> Parse<(Vec<SceneShot>, f64)> {
    let mut shots = Vec::new();
    let mut total = 0.0;
    for sh in items(m.get("shots"))? {
        let sh = obj(&sh)?;
        let segment_id = py_int(sh.get("segment_id").ok_or("'segment_id'")?)?;
        let (start, end) = (float_or(sh, "source_start", 0.0)?, float_or(sh, "source_end", 0.0)?);
        total += end - start;
        shots.push(SceneShot {
            transition_out: transition(sh.get("transition_out")),
            // resolved from the segment at validation/compile
            ..SceneShot::new(segment_id, "", start, end)
        });
    }
    Ok((shots, total))
}

fn parse_full_inner(answer: &str, objective: &str) -> Parse<(StoryboardDocument, ScriptDocument)> {
    let data = extract_json(answer)?;
    let data = obj(&data)?;
    // {scene_id: segment_ids}, a later entry for the same scene winning
    let mut alternates: Vec<(Value, Option<Value>)> = Vec::new();
    for a in items(data.get("alternates"))? {
        let a = obj(&a)?;
        let key = a.get("scene_id").cloned().unwrap_or(Value::Null);
        let ids = a.get("segment_ids").cloned();
        alternates.retain(|(k, _)| *k != key);
        alternates.push((key, ids));
    }
    let mut scenes = Vec::new();
    for s in items(data.get("scenes"))? {
        let s = obj(&s)?;
        let id_key = s.get("id").cloned().unwrap_or(Value::Null);
        let alt_ids = alternates.iter().find(|(k, _)| *k == id_key).and_then(|(_, v)| v.as_ref());
        let (shots, est_duration_s) = parse_shots(s)?;
        scenes.push(StoryboardScene {
            id: str_of(s, "id"),
            title: text(s, "title", "")?,
            description: text(s, "description", "")?,
            narrative_role: text(s, "narrative_role", "")?,
            beat_id: match s.get("beat_id") {
                None | Some(Value::Null) => None,
                Some(Value::String(b)) => Some(b.clone()),
                Some(_) => return Err("beat_id: Input should be a valid string".into()),
            },
            shots,
            est_duration_s,
            pacing: text(s, "pacing", "")?,
            transition: transition(s.get("transition")),
            alternates: items(alt_ids)?.iter().map(py_int).collect::<Parse<_>>()?,
            open_issues: items(s.get("open_issues"))?.iter().map(py_str).collect(),
            confidence: float_or(s, "confidence", 0.5)?,
            ..StoryboardScene::default()
        });
    }
    let document = StoryboardDocument {
        scenes,
        missing_footage: items(data.get("missing_footage"))?.iter().map(py_str).collect(),
        notes: str_of(data, "notes"),
        ..StoryboardDocument::default()
    };
    let mut beats = Vec::new();
    for b in items(data.get("beats"))? {
        let b = obj(&b)?;
        beats.push(ScriptBeat {
            id: str_of(b, "id"),
            role: text(b, "role", "")?,
            narration: text(b, "narration", "")?,
            dialogue: text(b, "dialogue", "")?,
            on_screen: text(b, "on_screen", "")?,
        });
    }
    let script = ScriptDocument {
        storyboard_id: String::new(),
        title: text(data, "title", "")?,
        synopsis: text(data, "synopsis", objective)?,
        beats,
        origin: "agent".into(),
    };
    Ok((document, script))
}

/// An agent answer → document + script (asset ids left blank: the catalog resolves them).
pub fn parse_full(answer: &str, objective: &str) -> AgentResult<(StoryboardDocument, ScriptDocument)> {
    parse_full_inner(answer, objective).map_err(AgentError::Unavailable)
}

#[derive(Serialize)]
struct ShotBrief {
    segment_id: i64,
    source_start: f64,
    source_end: f64,
}

#[derive(Serialize)]
struct SceneBrief<'a> {
    id: &'a str,
    title: &'a str,
    description: &'a str,
    narrative_role: &'a str,
    beat_id: &'a Option<String>,
    shots: Vec<ShotBrief>,
}

fn scene_brief(scene: &StoryboardScene) -> SceneBrief<'_> {
    SceneBrief {
        id: &scene.id,
        title: &scene.title,
        description: &scene.description,
        narrative_role: &scene.narrative_role,
        beat_id: &scene.beat_id,
        shots: scene
            .shots
            .iter()
            .map(|sh| ShotBrief { segment_id: sh.segment_id, source_start: sh.source_start, source_end: sh.source_end })
            .collect(),
    }
}

#[derive(Serialize)]
struct DocBrief<'a> {
    scenes: Vec<SceneBrief<'a>>,
    missing_footage: &'a [String],
}

fn head(problems: &[String], n: usize) -> String {
    py_list_repr(&problems[..problems.len().min(n)])
}

/// LLM-backed planning; every stored document passes the catalog gate.
pub struct StoryboardAgent<'a> {
    pub client: &'a VlmClient,
}

impl<'a> StoryboardAgent<'a> {
    pub fn new(client: &'a VlmClient) -> Self {
        Self { client }
    }

    fn ask(&self, user: &str) -> Result<String> {
        self.client.complete_text(SYSTEM_PROMPT, user, Some(&self.client.settings.agent_model), None)
    }

    /// Plan a full storyboard; returns the new storyboard id.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        conn: &Connection,
        objective: &str,
        target_duration_s: f64,
        style: &str,
        name: &str,
        music_path: Option<&str>,
        mode: Option<&str>,
    ) -> AgentResult<String> {
        let digest = build_digest(conn, 150)?;
        let user = format!(
            "Objective: {objective}\nTarget duration: {target_duration_s:.0} seconds\nStyle: {style}\n\n\
             Catalog digest:\n{}\n\nReturn the JSON object now.",
            dumps_indent(&digest)
        );
        let (mut document, mut script) = parse_full(&self.ask(&user)?, objective)?;
        let problems = validate_document(conn, &document, &script)?;
        if !problems.is_empty() {
            // One bounded repair round: the errors go back with the digest.
            eprintln!("warning: agent draft invalid, requesting repair: {}", py_list_repr(&problems));
            let user2 = format!(
                "Your previous storyboard had these contract violations:\n{}\n\nOriginal request:\n{user}\n\n\
                 Return a corrected JSON object now.",
                dumps_indent(&problems)
            );
            (document, script) = parse_full(&self.ask(&user2)?, objective)?;
            let problems = validate_document(conn, &document, &script)?;
            if !problems.is_empty() {
                return Err(AgentError::Unavailable(format!(
                    "agent storyboard still invalid after repair: {}",
                    head(&problems, 4)
                )));
            }
        }
        let title = if script.title.is_empty() { name.to_string() } else { script.title.clone() };
        Ok(doc::create_board(
            conn,
            &title,
            objective,
            style,
            target_duration_s,
            &mut document,
            &mut script,
            music_path,
            mode,
            "agent",
            Some("storyboard agent"),
        )?)
    }

    /// Regenerate the whole board (locked scenes preserved) or one scene.
    ///
    /// Returns the new current version. A single-scene failure leaves the scene untouched and
    /// records an open issue instead of aborting.
    pub fn regenerate(&self, conn: &Connection, storyboard_id: &str, scene_id: Option<&str>) -> AgentResult<i64> {
        let row = doc::get_board(conn, storyboard_id)?;
        let (mut document, _) = doc::load_document(conn, storyboard_id, None)?;
        let script = doc::load_script(conn, storyboard_id)?
            .unwrap_or_else(|| ScriptDocument { storyboard_id: storyboard_id.into(), ..ScriptDocument::default() });

        if let Some(scene_id) = scene_id {
            let idx = document
                .scenes
                .iter()
                .position(|s| s.id == scene_id)
                .ok_or_else(|| Error::new(format!("storyboard has no scene {}", py_repr(scene_id))))?;
            return match self.regen_one_scene(conn, &row, &document, &script, idx) {
                Ok(mut replacement) => {
                    replacement.stale = false;
                    document.scenes[idx] = replacement;
                    let note = format!("scene {scene_id} regenerated");
                    Ok(doc::save_document(conn, storyboard_id, &mut document, "agent", Some(&note))?)
                }
                Err(AgentError::Unavailable(e)) => {
                    eprintln!("warning: scene regeneration failed, keeping current scene: {e}");
                    let why: String = e.chars().take(120).collect();
                    document.scenes[idx].open_issues.push(format!("regeneration failed: {why}"));
                    let note = format!("scene {scene_id} regeneration failed (scene kept)");
                    Ok(doc::save_document(conn, storyboard_id, &mut document, "agent", Some(&note))?)
                }
                Err(e) => Err(e),
            };
        }

        let digest = build_digest(conn, 150)?;
        let brief = DocBrief {
            scenes: document.scenes.iter().map(scene_brief).collect(),
            missing_footage: &document.missing_footage,
        };
        let user = format!(
            "Objective: {}\nTarget duration: {:.0} seconds\nStyle: {}\n\n\
             The current storyboard (to improve upon — do not just copy it):\n{}\n\n\
             Catalog digest:\n{}\n\nReturn the JSON object now.",
            row.objective,
            row.target_duration_s,
            row.style,
            dumps_indent(&brief),
            dumps_indent(&digest)
        );
        let (new_doc, new_script) = parse_full(&self.ask(&user)?, &row.objective)?;
        let problems = validate_document(conn, &new_doc, &new_script)?;
        if !problems.is_empty() {
            eprintln!("warning: agent regeneration invalid after one draft: {}", py_list_repr(&problems));
            return Err(AgentError::Unavailable(format!("regenerated storyboard invalid: {}", head(&problems, 4))));
        }
        let mut merged = merge_locked(&document, new_doc);
        Ok(doc::save_document(conn, storyboard_id, &mut merged, "agent", Some("full regeneration"))?)
    }

    fn regen_one_scene(
        &self,
        conn: &Connection,
        row: &Board,
        document: &StoryboardDocument,
        script: &ScriptDocument,
        i: usize,
    ) -> AgentResult<StoryboardScene> {
        let scene = &document.scenes[i];
        let digest = build_digest(conn, 150)?;
        let neighbors: Vec<SceneBrief> = [i.checked_sub(1), Some(i + 1)]
            .into_iter()
            .flatten()
            .filter_map(|j| document.scenes.get(j))
            .map(scene_brief)
            .collect();
        let user = format!(
            "Objective: {}\nStyle: {}\n\n\
             Rewrite ONLY this storyboard scene:\n{}\n\n\
             Neighbouring scenes for continuity:\n{}\n\n\
             Script beats:\n{}\n\n\
             Catalog digest:\n{}\n\n{SCENE_ANSWER}",
            row.objective,
            row.style,
            model_dump_indent(scene),
            dumps_indent(&neighbors),
            dumps_indent(&script.beats),
            dumps_indent(&digest)
        );
        let answer = self.ask(&user)?;
        let replacement = parse_scene(&answer, scene).map_err(AgentError::Unavailable)?;
        let probe = StoryboardDocument { scenes: vec![replacement], ..StoryboardDocument::default() };
        let problems = validate_document(conn, &probe, script)?;
        if !problems.is_empty() {
            return Err(AgentError::Unavailable(format!("regenerated scene invalid: {}", head(&problems, 3))));
        }
        Ok(probe.scenes.into_iter().next().expect("one scene"))
    }
}

/// A single-scene answer (or the first of its `scenes`) over the scene it replaces.
fn parse_scene(answer: &str, scene: &StoryboardScene) -> Parse<StoryboardScene> {
    let mut data = extract_json(answer)?;
    if let Some(Value::Array(scenes)) = data.get("scenes") {
        data = scenes.first().cloned().ok_or("list index out of range")?;
    }
    let data = obj(&data)?; // the scene keeps its identity
    let (shots, est_duration_s) = parse_shots(data)?;
    Ok(StoryboardScene {
        id: scene.id.clone(),
        title: text(data, "title", &scene.title)?,
        description: text(data, "description", &scene.description)?,
        narrative_role: text(data, "narrative_role", &scene.narrative_role)?,
        beat_id: match field(data, "beat_id") {
            None => scene.beat_id.clone(),
            Some(Value::String(b)) => Some(b.clone()),
            Some(_) => return Err("beat_id: Input should be a valid string".into()),
        },
        shots,
        est_duration_s,
        pacing: text(data, "pacing", "")?,
        transition: transition(data.get("transition")),
        alternates: scene.alternates.clone(),
        open_issues: items(data.get("open_issues"))?.iter().map(py_str).collect(),
        confidence: float_or(data, "confidence", 0.5)?,
        locked: scene.locked,
        stale: false,
    })
}

/// Agent-first generation with the deterministic planner as the documented fallback. Returns
/// `(storyboard_id, origin)` with origin `agent` or `planner`. The CLI passes
/// `VlmClient::new(settings)`.
pub fn generate_with_fallback(
    conn: &Connection,
    client: &VlmClient,
    objective: &str,
    target_duration_s: f64,
    style: &str,
    name: &str,
) -> Result<(String, &'static str)> {
    if client.configured() {
        match StoryboardAgent::new(client).generate(conn, objective, target_duration_s, style, name, None, None) {
            Ok(board_id) => return Ok((board_id, "agent")),
            Err(AgentError::Unavailable(e)) => {
                eprintln!("warning: agent generation failed ({e}) — falling back to planner");
            }
            Err(AgentError::Other(e)) => return Err(e),
        }
    }
    let board_id = doc::build_deterministic(conn, objective, target_duration_s, style, name, None, None)?;
    Ok((board_id, "planner"))
}
