//! Script stage: transcripts + scene descriptions → the *continuity* of a food vlog.
//!
//! Output is an ordered EDL: the spoken lines and food shots, in story order. No length target
//! (the story decides) and no compositing (overlays, trims, music belong to the editing stage). An
//! LLM reads the noisy transcript and the scene log in capture order, tells it as a small story
//! that is mostly about the food, and picks the lines and shots. A first call plans the story
//! (premise, hook, threads that need both halves, ending); the cut is checked against that plan
//! and re-asked once if it opens or ends wrongly or tells a thread by halves. Code then guarantees:
//!
//! - each dish is shown once, from its single best shot (the VLM looks at the candidate frames
//!   and judges; no second angle or moment of the same dish), and
//! - nothing repeats: no stretch of footage plays twice (speech claims its time first, food shots
//!   take the free part of their window), and a shot whose frame is near-identical to an earlier
//!   shot of the same take is dropped (analysis windows of one continuous scene would otherwise
//!   yield a run of look-alikes).
//!
//! shortcut: a food shot is a free 4 s slice of the analysis window that lists the dish (the VLM
//! says which dishes a window shows, not when); shorter analysis windows
//! (`AUTOVID_COARSE_WINDOW_S=8`) make this accurate enough. Upgrade: per-frame dish timing.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use autovid_core::config::Settings;
use autovid_core::edl::{self, Edl, EdlItem};
use autovid_core::{AskJson, Error, Result};
use autovid_llm::VlmClient;
use autovid_media::frames::frame_at;
use autovid_media::kinds::classify;
use autovid_media::media::{DEFAULT_QUALITY, b64_jpeg, data_uri};
use autovid_media::transcribe::transcribe_file;
use autovid_music::{analyze_music, fit_to_song, lyric_matches};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::py_round;

/// Consecutive picks closer than this become one continuous clip.
pub const MERGE_GAP_S: f64 = 1.5;
/// Breathing room so words aren't clipped.
pub const PAD_BEFORE_S: f64 = 0.2;
pub const PAD_AFTER_S: f64 = 0.3;
/// Length of a food shot.
pub const SHOT_S: f64 = 4.0;
/// A free slice shorter than this is not worth a shot (not core's `edl::MIN_SHOT_S`).
pub const MIN_SHOT_S: f64 = 1.5;
/// Food windows shown to the dish judge (best-quality first).
pub const MAX_CANDIDATES: usize = 30;
/// Food focus: spoken seconds allowed per food second before one re-ask.
pub const SPEECH_PER_FOOD: f64 = 1.5;
/// Frame fingerprints (64 bits) closer than this = the same look (measured: one continuous scene
/// 4-17, different scenes 22+).
pub const SAME_SCENE_BITS: u32 = 18;
/// Python's default EDL name for `write_script`.
pub const DEFAULT_NAME: &str = "script-cut";

pub const SYSTEM: &str = "You are the story editor of a FOOD vlog. You get speech-to-text of raw footage \
(often Taglish; some lines are mis-heard or gibberish) plus scene descriptions, in capture \
order. Decide the continuity: which spoken lines and which food shots tell the story, and in \
what order. Someone else edits the pictures later; you only order the material.

The food is the star:
- Show EVERY food shot S you are given: each is already the single best shot of one dish (the \
editor adds any you skip), so there is nothing to choose between; only decide where each goes.
- Put most of the runtime on the food: arrival, close-ups, tasting and reactions. Spoken lines \
only where they carry the story (the plan, ordering, tasting reactions, the verdict): about a \
third of the runtime at most, never more than two or three spoken lines in a row without a food \
shot, and skip lines that just chat or repeat each other.
- Group the shots naturally (the dish ordered, then the dish arriving; or the table spread, then \
each dish), and follow a shot with the line that reacts to it when there is one.
- Never repeat yourself: each dish appears once.

Story shape: open on a hook (the most striking or funniest moment, ideally the best-looking \
dish), then brief setup (where we are, what we want), the outing and its small stakes, the \
payoff (the food and the reactions), and a closing line that resolves the story rather than \
repeating the intro. Keep chronological order except for the hook. No fixed length: include \
everything the story needs and nothing it does not (skip gibberish, filler, repeated lines, \
waiting chatter; never pick a menu board).

Spoken lines are marked L<id>; food shots (scenes showing a dish) are marked S<id>. Pick by id \
only; never invent ids. In a beat, list lines and shots in the order they should play.

Reply with JSON only: {\"title\": str, \"beats\": [{\"label\": str, \"order\": [\"L12\", \"S40\", ...]}, ...]}";

pub const SPINE_SYSTEM: &str = "You plan the story of a vlog before it is cut. You get speech-to-text of raw \
footage (often Taglish; some lines are mis-heard) plus scene descriptions, in capture order. \
Spoken lines are marked L<id>, food shots S<id>. Do not cut anything yet; write the plan:

- premise: one sentence: what this video is about and why it is worth watching.
- acts: the outing from start to finish as 3 to 6 stages in order (where we are going, getting \
there, arriving, ordering, the food, the verdict...). refs = the 1 to 3 best ids that show that \
stage; only stages the footage really has.
- hook: up to 3 ids of the most striking moments to open on.
- threads: at most 4, the ones a viewer who was not there would be lost without: a remark and \
the reason for it, a plan and what came of it, a joke and its punchline, a dish and the story \
behind it. refs = only the few ids that are indispensable to it (usually 2 to 4), setup and \
payoff together; leave out chatter, repeats and garbled lines. Only threads whose pieces really \
are in the log.
- ending: up to 3 ids that can close the video as a payoff (the tasting, a reaction, the \
verdict, a line that resolves the story), never a line that only sets something up.

Pick by id only; never invent ids. Reply with JSON only: \
{\"premise\": str, \"acts\": [{\"name\": str, \"refs\": [\"L3\"]}], \"hook\": [\"S4\"], \"threads\": [{\"name\": str, \"refs\": [\"L12\", \"S40\"]}], \"ending\": [\"L90\"]}";

pub const JUDGE_SYSTEM: &str = "You judge candidate food shots for a food vlog. Each candidate is one image \
with an id (S<n>) and the dishes an earlier pass listed (noisy: the same plate can be named \
differently in each). Group the candidates by the DISTINCT DISH they actually show: different \
angles or moments of the same dish are one dish; a wide table scene with many plates is ONE \
\"table spread\" candidate, not one per plate. For each dish pick the single best shot: the dish is \
clearly visible and the subject, sharp, well lit, appetizing, not hidden by hands or people. A \
candidate marked TIMELAPSE is a time-compressed view of the whole meal: prefer another shot of a \
dish when there is one.

Reply with JSON only: {\"dishes\": [{\"dish\": str, \"best\": <S number>}, ...]}";

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Beat {
    pub label: String,
    /// "L<id>" spoken line | "S<id>" food shot
    #[serde(default)]
    pub order: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Script {
    #[serde(default)]
    pub title: String,
    pub beats: Vec<Beat>,
}

/// Also used for an act: a named stage of the outing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Thread {
    pub name: String,
    pub refs: Vec<String>,
}

/// The story plan the cut is checked against (all-empty = no rules, e.g. the plan call failed).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Spine {
    pub premise: String,
    pub acts: Vec<Thread>,
    pub hook: Vec<String>,
    pub threads: Vec<Thread>,
    pub ending: Vec<String>,
}

/// A transcript row the story can pick (`L<id>`).
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub id: i64,
    pub asset_id: String,
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
    /// The asset's `original_name`.
    pub name: String,
}

/// An analysis window that shows a dish (`S<id>`).
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub id: i64,
    pub asset_id: String,
    pub name: String,
    pub path: String,
    pub start: f64,
    pub end: f64,
    pub foods: Vec<String>,
    pub quality: f64,
    pub timelapse: bool,
}

/// The footage log in capture order, transcript rows by id, food shots in log order.
#[derive(Debug, Clone, Default)]
pub struct Source {
    pub text: String,
    pub lines: HashMap<i64, Line>,
    pub shots: Vec<Shot>,
}

impl Source {
    pub fn shot(&self, id: i64) -> Option<&Shot> {
        self.shots.iter().find(|s| s.id == id)
    }

    pub fn shot_ids(&self) -> BTreeSet<i64> {
        self.shots.iter().map(|s| s.id).collect()
    }
}

/// A scratch directory removed on drop (Python's `tempfile.TemporaryDirectory`).
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Result<Self> {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "autovid-script-{}-{}",
            std::process::id(),
            N.fetch_add(1, AtomicOrdering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 64-bit difference hash of the frame at `ts` (None when it cannot be read).
pub fn fingerprint(settings: &Settings, path: &str, ts: f64) -> Option<u64> {
    let px = (|| -> Result<Vec<u8>> {
        let tmp = TempDir::new()?;
        let (_, frame) = frame_at(settings, Path::new(path), ts, &tmp.0.join("f.jpg"), Some(96))?;
        let rgb = image::open(&frame).map_err(|e| Error::new(e.to_string()))?.to_rgb8();
        // PIL's convert("L"): ITU-R 601-2 luma, fixed point
        let gray = image::GrayImage::from_fn(rgb.width(), rgb.height(), |x, y| {
            let [r, g, b] = rgb.get_pixel(x, y).0;
            image::Luma([((u32::from(r) * 19595 + u32::from(g) * 38470 + u32::from(b) * 7471 + 0x8000) >> 16) as u8])
        });
        // PIL's default resize filter is bicubic (a = -0.5), i.e. Catmull-Rom
        Ok(image::imageops::resize(&gray, 9, 8, image::imageops::FilterType::CatmullRom).into_raw())
    })();
    let Ok(px) = px else { return None }; // unreadable frame: treat as "not a repeat"
    let mut bits = 0u64;
    for row in 0..8 {
        for col in 0..8 {
            bits = (bits << 1) | u64::from(px[row * 9 + col + 1] > px[row * 9 + col]);
        }
    }
    Some(bits)
}

fn fmt_clock(s: f64) -> String {
    let s = s as i64;
    format!("{}:{:02}", s.div_euclid(60), s.rem_euclid(60))
}

/// Python's `float(x or 0)` for a JSON value.
fn num(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) if !s.is_empty() => s.trim().parse().unwrap_or(0.0),
        Some(Value::Bool(true)) => 1.0,
        _ => 0.0,
    }
}

/// Footage log in capture order, transcript rows by id, food shots by id.
///
/// `keep`: only these food windows become S shots (the dish judge's picks); others stay plain scenes.
pub fn source_prompt(conn: &Connection, keep: Option<&BTreeSet<i64>>) -> Result<Source> {
    let mut src = Source::default();
    let mut out: Vec<String> = Vec::new();
    let kinds = classify(conn)?;
    let mut stmt = conn.prepare("SELECT id, original_name, path, duration_s FROM assets ORDER BY original_name")?;
    let assets: Vec<(String, String, String, f64)> =
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.collect::<rusqlite::Result<_>>()?;
    let mut rows_q = conn.prepare("SELECT id, start_s, end_s, text FROM transcripts WHERE asset_id = ? ORDER BY start_s")?;
    let mut windows_q = conn.prepare(
        "SELECT id, window_start, window_end, response_json FROM analyses \
         WHERE asset_id = ? AND provider != 'none' ORDER BY window_start",
    )?;
    for (n, (asset_id, name, path, duration_s)) in assets.iter().enumerate() {
        let rows: Vec<(i64, f64, f64, String)> = rows_q
            .query_map(params![asset_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let windows: Vec<(i64, f64, f64, String)> = windows_q
            .query_map(params![asset_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<_>>()?;
        if rows.is_empty() && windows.is_empty() {
            continue;
        }
        out.push(format!("\n## Take {} ({name}, {duration_s:.0}s)", n + 1));
        let mut events: Vec<(f64, String)> = Vec::new(); // so scenes, shots and speech interleave in time order
        for (id, start, end, response) in windows {
            let j: Value = serde_json::from_str(&response)?;
            let desc: String = j.get("description").and_then(Value::as_str).unwrap_or("").chars().take(140).collect();
            let foods: Vec<String> = j
                .get("foods")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(|f| f.trim().to_string())
                .filter(|f| !f.is_empty())
                .collect();
            if !foods.is_empty() && !desc.to_lowercase().contains("menu") && keep.is_none_or(|k| k.contains(&id)) {
                let quality = num(j.get("highlight_score")) * (1.0 - num(j.get("uncertainty")));
                events.push((start, format!("S{id} @{} [food: {}] {desc}", fmt_clock(start), foods.join(", "))));
                src.shots.push(Shot {
                    id,
                    asset_id: asset_id.clone(),
                    name: name.clone(),
                    path: path.clone(),
                    start,
                    end: end.min(*duration_s),
                    foods,
                    quality,
                    timelapse: kinds.get(asset_id).is_some_and(|k| k.contains("timelapse")),
                });
            } else {
                events.push((start, format!("[scene @{}] {desc}", fmt_clock(start))));
            }
        }
        for (id, start_s, end_s, text) in rows {
            events.push((start_s, format!("L{id} @{}: {text}", fmt_clock(start_s))));
            src.lines.insert(id, Line { id, asset_id: asset_id.clone(), start_s, end_s, text, name: name.clone() });
        }
        events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        out.extend(events.into_iter().map(|(_, text)| text));
    }
    src.text = out.join("\n");
    Ok(src)
}

/// Shots ordered best quality first, ties in log order (Python's stable sort on `-quality`).
fn by_quality(shots: &[Shot]) -> Vec<&Shot> {
    let mut v: Vec<&Shot> = shots.iter().collect();
    v.sort_by(|a, b| b.quality.partial_cmp(&a.quality).unwrap_or(Ordering::Equal));
    v
}

/// The judge's picks; any malformed part fails the whole reply, as in Python.
fn judged(reply: &Value) -> std::result::Result<BTreeSet<i64>, String> {
    let dishes = match reply.get("dishes") {
        None => return Ok(BTreeSet::new()),
        Some(Value::Array(d)) => d,
        Some(other) => return Err(format!("'dishes' is not a list: {other}")),
    };
    dishes
        .iter()
        .map(|d| {
            // the model answers "S64" as often as 64
            let best = match d.get("best") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.to_string(),
                Some(other) => return Err(format!("invalid literal for int(): {other}")),
                None => return Err("'best'".into()),
            };
            best.trim_start_matches(['S', 's']).trim().parse::<i64>().map_err(|_| format!("invalid literal for int(): {best:?}"))
        })
        .collect()
}

/// Ids of the one best shot per distinct dish, judged by looking at each candidate's frame.
pub fn pick_best_shots(vlm: &VlmClient, shots: &[Shot]) -> BTreeSet<i64> {
    let all: BTreeSet<i64> = shots.iter().map(|s| s.id).collect();
    if shots.len() <= 1 {
        return all;
    }
    let mut candidates = by_quality(shots);
    candidates.truncate(MAX_CANDIDATES);
    let mut parts = vec![json!({"type": "text", "text": "Candidates:"})];
    let tmp = TempDir::new();
    for s in candidates {
        parts.push(json!({"type": "text", "text": format!(
            "S{} (listed: {}; {} @{}{})",
            s.id,
            s.foods.join(", "),
            s.name,
            fmt_clock(s.start),
            if s.timelapse { "; TIMELAPSE" } else { "" }
        )}));
        let frame = tmp.as_ref().map_err(|e| Error::new(e.to_string())).and_then(|tmp| {
            let (_, f) = frame_at(&vlm.settings, Path::new(&s.path), f64::midpoint(s.start, s.end), &tmp.0.join(format!("{}.jpg", s.id)), Some(512))?;
            b64_jpeg(&f, 512, DEFAULT_QUALITY)
        });
        match frame {
            Ok(b64) => parts.push(json!({"type": "image_url", "image_url": {"url": data_uri(&b64)}})),
            Err(e) => eprintln!("warning: no frame for shot S{}: {e}", s.id), // judge from the listing alone
        }
    }
    drop(tmp);
    let mut best = match vlm.ask_json_parts(JUDGE_SYSTEM, parts).map_err(|e| e.to_string()).and_then(|r| judged(&r)) {
        Ok(b) => b.intersection(&all).copied().collect(),
        Err(e) => {
            eprintln!("warning: dish judge failed ({e}) — keeping every food shot");
            BTreeSet::new()
        }
    };
    if best.is_empty() {
        best = all;
    }
    let shot = |i: i64| shots.iter().find(|s| s.id == i).expect("picked from shots");
    // a timelapse is one long, near-identical view of the table: at most its single best shot
    let timelapses: BTreeSet<&str> = best.iter().map(|&i| shot(i)).filter(|s| s.timelapse).map(|s| s.asset_id.as_str()).collect();
    for asset_id in timelapses {
        let mut mine: Vec<&Shot> = best.iter().map(|&i| shot(i)).filter(|s| s.asset_id == asset_id).collect();
        mine.sort_by(|a, b| b.quality.partial_cmp(&a.quality).unwrap_or(Ordering::Equal));
        for s in &mine[1..] {
            best.remove(&s.id);
        }
    }
    best
}

fn ask(vlm: &dyn AskJson, footage: &str) -> Result<Script> {
    serde_json::from_value(vlm.ask_json(SYSTEM, footage)?)
        .map_err(|e| Error::new(format!("script reply had the wrong shape: {e}")))
}

/// A second opinion on a cut already in hand: a malformed reply keeps the first cut.
fn reask(vlm: &dyn AskJson, prompt: &str) -> Option<Script> {
    ask(vlm, prompt).inspect_err(|e| eprintln!("warning: re-ask failed ({e}) — keeping the first cut")).ok()
}

/// The story plan; a failed or malformed plan means no story rules, never a failed run.
pub fn plan(vlm: &dyn AskJson, prompt: &str) -> Spine {
    let spine = vlm.ask_json(SPINE_SYSTEM, prompt).and_then(|v| Ok(serde_json::from_value(v)?));
    spine.unwrap_or_else(|e| {
        eprintln!("warning: story plan failed ({e}) — cutting without story rules");
        Spine::default()
    })
}

/// The plan as extra prompt lines for the story call.
pub fn plan_text(spine: &Spine) -> String {
    if spine.acts.is_empty() && spine.hook.is_empty() && spine.threads.is_empty() && spine.ending.is_empty() {
        return String::new();
    }
    let mut out = vec!["\n\nStory plan (follow it):".to_string(), format!("- premise: {}", spine.premise)];
    if !spine.acts.is_empty() {
        let acts: Vec<String> = spine.acts.iter().map(|a| format!("{} ({})", a.name, a.refs.join(", "))).collect();
        out.push(format!(
            "- tell the whole outing in this order, with at least one of each stage's ids \
             (the food focus never cuts a stage): {}",
            acts.join("; ")
        ));
    }
    if !spine.hook.is_empty() {
        out.push(format!("- open on one of: {}", spine.hook.join(", ")));
    }
    if !spine.ending.is_empty() {
        out.push(format!("- end on one of: {}", spine.ending.join(", ")));
    }
    for t in spine.threads.iter().filter(|t| t.refs.len() > 1) {
        out.push(format!("- thread \"{}\" is all or nothing, keep every one of {} or none", t.name, t.refs.join(", ")));
    }
    out.join("\n")
}

/// A ref, normalized (`strip().upper()`), with its kind letter and id when it has the
/// `<letter><digits>` shape (an id too long for i64 names no row: -1).
fn parse_ref(r: &str) -> (String, Option<(char, i64)>) {
    let r = r.trim().to_uppercase();
    let mut chars = r.chars();
    let kind = chars.next();
    let rest = chars.as_str();
    let shaped = !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    let parsed = kind.filter(|_| shaped).map(|k| (k, rest.parse().unwrap_or(-1)));
    (r, parsed)
}

pub enum Pick<'a> {
    Line(&'a Line),
    Shot(&'a Shot),
}

/// (beat label, line | shot) in script order, unknown ids and repeats dropped.
pub fn picked<'a>(script: &Script, src: &'a Source) -> Vec<(String, Pick<'a>)> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for beat in &script.beats {
        for r in &beat.order {
            let (r, parsed) = parse_ref(r);
            let Some((kind, id)) = parsed else { continue };
            if seen.contains(&r) {
                continue;
            }
            let pick = match kind {
                'L' => src.lines.get(&id).map(Pick::Line),
                'S' => src.shot(id).map(Pick::Shot),
                _ => None,
            };
            if let Some(p) = pick {
                seen.insert(r);
                out.push((beat.label.clone(), p));
            }
        }
    }
    out
}

/// Where the cut breaks the plan: wrong opening or ending, a missing stage, a thread told by halves.
pub fn story_problems(spine: &Spine, script: &Script, src: &Source) -> Vec<String> {
    let valid = |refs: &[String]| -> Vec<String> {
        refs.iter()
            .map(|r| parse_ref(r))
            .filter(|(_, p)| match p {
                Some(('L', id)) => src.lines.contains_key(id),
                Some(('S', id)) => src.shot(*id).is_some(),
                _ => false,
            })
            .map(|(r, _)| r)
            .collect()
    };
    let picks: Vec<String> = picked(script, src)
        .into_iter()
        .map(|(_, p)| match p {
            Pick::Line(l) => format!("L{}", l.id),
            Pick::Shot(s) => format!("S{}", s.id),
        })
        .collect();
    let (Some(first), Some(last)) = (picks.first(), picks.last()) else { return Vec::new() };
    let mut out = Vec::new();
    let hook = valid(&spine.hook);
    if !hook.is_empty() && !hook.contains(first) {
        out.push(format!("open on one of {}, not {first}", hook.join(", ")));
    }
    let end = valid(&spine.ending);
    if !end.is_empty() && !end.contains(last) {
        out.push(format!("end on one of {}, not {last}", end.join(", ")));
    }
    // a skipped food shot is added back later anyway
    let mut have: BTreeSet<String> = picks.iter().cloned().collect();
    have.extend(src.shots.iter().map(|s| format!("S{}", s.id)));
    for a in &spine.acts {
        let refs = valid(&a.refs);
        if !refs.is_empty() && !refs.iter().any(|r| have.contains(r)) {
            out.push(format!("stage \"{}\" is missing: add one of {}", a.name, refs.join(", ")));
        }
    }
    for t in &spine.threads {
        let refs = valid(&t.refs);
        let missing: Vec<&str> = refs.iter().filter(|r| !have.contains(*r)).map(String::as_str).collect();
        if !missing.is_empty() && missing.len() < refs.len() {
            out.push(format!(
                "thread \"{}\" is told by halves: add {}, or remove the rest of it",
                t.name,
                missing.join(", ")
            ));
        }
    }
    out
}

/// The best `SHOT_S`-or-shorter slice of `window` that touches no `blocked` range, or None.
///
/// Best = the longest free stretch (ties: closest to the window centre), centred in that stretch.
pub fn free_slice(window: (f64, f64), blocked: &[(f64, f64)]) -> Option<(f64, f64)> {
    let (ws, we) = window;
    let mut sorted = blocked.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let (mut free, mut cursor) = (Vec::new(), ws);
    for (bs, be) in sorted {
        if be <= cursor || bs >= we {
            continue;
        }
        if bs > cursor {
            free.push((cursor, bs));
        }
        cursor = cursor.max(be);
    }
    if cursor < we {
        free.push((cursor, we));
    }
    let centre = f64::midpoint(ws, we);
    // a sliver squeezed between speech clips is not a shot: the dish is already on screen while they talk
    let need = MIN_SHOT_S.max(SHOT_S.min(we - ws) / 2.0);
    let key = |f: &(f64, f64)| ((f.1 - f.0).min(SHOT_S), -(f64::midpoint(f.0, f.1) - centre).abs());
    let mut best: Option<(f64, f64)> = None;
    for f in free.into_iter().filter(|f| f.1 - f.0 >= need) {
        if best.is_none_or(|b| key(&f).partial_cmp(&key(&b)) == Some(Ordering::Greater)) {
            best = Some(f);
        }
    }
    let (s, e) = best?;
    let length = (e - s).min(SHOT_S);
    let start = (centre - length / 2.0).max(s).min(e - length);
    Some((py_round(start, 3), py_round(start + length, 3)))
}

/// A whole-asset segment the EDL can reference (render cuts sub-spans from the source).
///
/// verdict `script_source` keeps it out of the classic storyboard's candidate pool.
pub fn cover_segment(conn: &Connection, asset_id: &str, duration_s: f64) -> Result<i64> {
    let row: Option<i64> = conn
        .query_row(
            "SELECT id FROM segments WHERE asset_id = ? AND verdict = 'script_source'",
            params![asset_id],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(id) = row {
        return Ok(id);
    }
    conn.execute(
        "INSERT INTO segments (asset_id, start_s, end_s, description, verdict, review_status) \
         VALUES (?, 0, ?, 'full footage (script source)', 'script_source', 'auto')",
        params![asset_id, duration_s],
    )?;
    Ok(conn.last_insert_rowid())
}

#[allow(clippy::large_enum_variant)] // a handful of slots per cut
enum Slot<'a> {
    Line { label: String, key: (String, f64), item: EdlItem },
    Shot { label: String, key: (String, f64), shot: &'a Shot, span: Option<(f64, f64)> },
}

impl Slot<'_> {
    fn label(&self) -> &str {
        match self {
            Slot::Line { label, .. } | Slot::Shot { label, .. } => label,
        }
    }

    fn key(&self) -> &(String, f64) {
        match self {
            Slot::Line { key, .. } | Slot::Shot { key, .. } => key,
        }
    }
}

/// `(original_name, duration_s)` by asset id.
pub type Assets = HashMap<String, (String, f64)>;

/// What [`build`] remembers while placing food shots: used ranges and kept looks per asset.
struct Placer<'f> {
    blocked: HashMap<String, Vec<(f64, f64)>>,
    prints: HashMap<String, Vec<u64>>,
    fingerprint: &'f dyn Fn(&str, f64) -> Option<u64>,
}

impl Placer<'_> {
    /// Fit `shot` (reserving its range) unless it overlaps used footage or repeats a kept look.
    fn place(&mut self, shot: &Shot) -> Option<(f64, f64)> {
        let span = free_slice((shot.start, shot.end), self.blocked.get(&shot.asset_id).map_or(&[][..], Vec::as_slice))?;
        let fp = (self.fingerprint)(&shot.path, f64::midpoint(span.0, span.1));
        if let Some(fp) = fp {
            let kept = self.prints.entry(shot.asset_id.clone()).or_default();
            if kept.iter().any(|k| (fp ^ k).count_ones() <= SAME_SCENE_BITS) {
                eprintln!("dropped a look-alike shot ({} @{:.0}s)", shot.name, shot.start);
                return None;
            }
            kept.push(fp);
        }
        self.blocked.entry(shot.asset_id.clone()).or_default().push(span);
        Some(span)
    }
}

/// Turn the LLM's story into EDL items; returns (items, speech seconds, food seconds).
pub fn build(
    conn: &Connection,
    script: &Script,
    src: &Source,
    assets: &Assets,
    fingerprint: &dyn Fn(&str, f64) -> Option<u64>,
) -> Result<(Vec<EdlItem>, f64, f64)> {
    let picks = picked(script, src);
    if picks.is_empty() {
        return Err(Error::new("the model picked no usable lines"));
    }
    let duration = |asset_id: &str| assets.get(asset_id).map_or(0.0, |a| a.1);

    // 1. Speech first: merge adjacent picks of one take into continuous clips, trimmed so no two
    //    spoken clips of a take replay the same moment (their padding can overlap).
    let mut slots: Vec<Slot> = Vec::new();
    let mut prev: Option<(String, f64)> = None;
    for (label, pick) in picks {
        let r = match pick {
            Pick::Shot(shot) => {
                slots.push(Slot::Shot { label, key: (shot.name.clone(), shot.start), shot, span: None });
                prev = None;
                continue;
            }
            Pick::Line(r) => r,
        };
        let dur = duration(&r.asset_id);
        let merges = prev.as_ref().is_some_and(|(a, end)| *a == r.asset_id && (0.0..=MERGE_GAP_S).contains(&(r.start_s - end)));
        if let (true, Some(Slot::Line { item, .. })) = (merges, slots.last_mut()) {
            item.source_end = py_round(dur.min(r.end_s + PAD_AFTER_S), 3);
            item.note.push(' ');
            item.note.push_str(&r.text);
        } else {
            let mut start = (r.start_s - PAD_BEFORE_S).max(0.0);
            let mut end = dur.min(r.end_s + PAD_AFTER_S);
            for s in &slots {
                if let Slot::Line { item: o, .. } = s
                    && o.asset_id == r.asset_id
                    && start < o.source_end
                    && end > o.source_start
                {
                    // overlaps an earlier clip
                    if start >= o.source_start {
                        start = o.source_end;
                    } else {
                        end = o.source_start;
                    }
                }
            }
            if end - start >= 0.3 {
                let mut item = EdlItem::new(cover_segment(conn, &r.asset_id, dur)?, r.asset_id.clone(), py_round(start, 3), py_round(end, 3));
                item.note = format!("{label}: {}", r.text);
                item.audio = "clip".into();
                slots.push(Slot::Line { label, key: (r.name.clone(), r.start_s), item });
            }
        }
        prev = Some((r.asset_id.clone(), r.end_s));
    }

    // 2. Food shots take what speech left free; look-alikes of an earlier shot are dropped.
    let mut placer = Placer { blocked: HashMap::new(), prints: HashMap::new(), fingerprint };
    for s in &slots {
        if let Slot::Line { item, .. } = s {
            placer.blocked.entry(item.asset_id.clone()).or_default().push((item.source_start, item.source_end));
        }
    }
    let mut kept: Vec<Slot> = Vec::new();
    for mut s in slots {
        if let Slot::Shot { shot, span, .. } = &mut s {
            match placer.place(shot) {
                Some(placed) => *span = Some(placed),
                None => continue,
            }
        }
        kept.push(s);
    }
    let mut slots = kept;

    // 3. Every food moment the story skipped is added where it falls in capture order (best frames
    //    first, so a static scene keeps its best shot and the rest drop out as look-alikes).
    for shot in by_quality(&src.shots) {
        if slots.iter().any(|s| matches!(s, Slot::Shot { shot: x, .. } if x.id == shot.id)) {
            continue;
        }
        let Some(span) = placer.place(shot) else { continue };
        let key = (shot.name.clone(), shot.start);
        let at = slots
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.key().partial_cmp(&key), Some(Ordering::Less | Ordering::Equal)))
            .map(|(i, _)| i + 1)
            .max()
            .unwrap_or(slots.len().min(1));
        let label = if at > 0 { slots[at - 1].label().to_string() } else { "Food".into() };
        eprintln!("added a food moment the story left out ({} @{:.0}s)", shot.name, shot.start);
        slots.insert(at, Slot::Shot { label, key, shot, span: Some(span) });
    }

    let mut items = Vec::with_capacity(slots.len());
    for s in slots {
        match s {
            Slot::Line { item, .. } => items.push(item),
            Slot::Shot { label, shot, span, .. } => {
                let (start, end) = span.expect("placed shots have a span");
                let mut item = EdlItem::new(cover_segment(conn, &shot.asset_id, duration(&shot.asset_id))?, shot.asset_id.clone(), start, end);
                item.note = format!("{label}: [food] {}", shot.foods.join(", "));
                item.audio = "clip".into();
                items.push(item);
            }
        }
    }
    let food_s: f64 = items.iter().filter(|i| i.note.contains("[food]")).map(EdlItem::span).sum();
    let total: f64 = items.iter().map(EdlItem::span).sum();
    Ok((items, total - food_s, food_s))
}

/// Ask the LLM for the story, turn it into an EDL (saved); returns (EDL, title).
///
/// With `music` the song plays under the cut: lowered under speech, alone over food shots, whose
/// ends are trimmed onto its beats. Python's defaults: `name` [`DEFAULT_NAME`], `fingerprint`
/// [`fingerprint`] with the client's settings.
pub fn write_script(
    conn: &Connection,
    vlm: &VlmClient,
    objective: &str,
    name: &str,
    fingerprint: &dyn Fn(&str, f64) -> Option<u64>,
    music: Option<&Path>,
) -> Result<(Edl, String)> {
    let mut src = source_prompt(conn, None)?;
    if src.lines.is_empty() {
        return Err(Error::new("no transcripts in the catalog — run `transcribe` first"));
    }
    let best = pick_best_shots(vlm, &src.shots);
    if best != src.shot_ids() {
        src = source_prompt(conn, Some(&best))?;
    }
    let mut stmt = conn.prepare("SELECT id, original_name, duration_s FROM assets")?;
    let assets: Assets = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, (r.get(1)?, r.get(2)?))))?
        .collect::<rusqlite::Result<_>>()?;
    let text: &dyn AskJson = vlm;
    let mut prompt = format!("Objective: {objective}\n{}", src.text);
    let spine = plan(text, &prompt);
    prompt += &plan_text(&spine);

    let mut script = ask(text, &prompt)?;
    let problems = story_problems(&spine, &script, &src);
    if !problems.is_empty() {
        eprintln!("story breaks its plan ({}) — asking once more", problems.join("; "));
        let retry = reask(
            text,
            &format!("{prompt}\n\nYour story breaks the plan:\n- {}\nFix these and keep everything else.", problems.join("\n- ")),
        );
        // only accept an improvement
        if let Some(retry) = retry.filter(|r| story_problems(&spine, r, &src).len() < problems.len()) {
            script = retry;
        }
    }
    let (mut items, speech_s, food_s) = build(conn, &script, &src, &assets, fingerprint)?;
    if food_s != 0.0 && speech_s > SPEECH_PER_FOOD * food_s {
        // Food focus is the point and the LLM drifts towards talk, so give it a measured budget once.
        let budget = SPEECH_PER_FOOD * food_s;
        eprintln!("{speech_s:.0}s of speech vs {food_s:.0}s of food — asking for a food-focused cut");
        let retry = reask(
            text,
            &format!(
                "{prompt}\n\nYour story has {speech_s:.0}s of spoken lines but only {food_s:.0}s \
                 of food. Make it food-focused: the spoken lines must total at most {budget:.0}s. \
                 Keep the best lines (plan, ordering, reactions, verdict), cut the chatter, and \
                 keep every food shot."
            ),
        );
        if let Some(retry) = retry {
            let (items2, speech2, food2) = build(conn, &retry, &src, &assets, fingerprint)?;
            // only accept an improvement that keeps the plan
            if speech2 / food2.max(1.0) < speech_s / food_s
                && story_problems(&spine, &retry, &src).len() <= story_problems(&spine, &script, &src).len()
            {
                script = retry;
                items = items2;
            }
        }
    }

    edl::settle_ends(conn, &mut items)?;
    let mut offset = 0.0;
    if let Some(music) = music {
        for i in &mut items {
            i.audio = if i.note.contains("[food]") { "music" } else { "duck" }.into();
        }
        let food = |i: &EdlItem| i.audio == "music";
        // an instrumental or a missing whisper still gets a beat cut
        let lyrics = transcribe_file(&vlm.settings, music).map_or_else(
            |e| {
                eprintln!("warning: could not read the song's lyrics ({e})");
                Vec::new()
            },
            |t| t.0,
        );
        let matches = lyric_matches(text, &lyrics, &items, food);
        offset = fit_to_song(&mut items, &analyze_music(&vlm.settings, music)?, &lyrics, &matches, food, edl::MIN_SHOT_S);
        eprintln!("{} lyric lines, {} matched to shots; song starts at {offset:.1}s", lyrics.len(), matches.len());
    }
    let mut board = Edl {
        name: name.into(),
        objective: objective.into(),
        style: "script".into(),
        items,
        story: Some(serde_json::to_value(&spine)?),
        music_path: music.map(|m| m.display().to_string()),
        music_offset_s: offset,
        ..Edl::default()
    };
    board.target_duration_s = py_round(board.duration_s(), 1); // no target: record what the story came to
    edl::save(conn, &mut board)?;
    Ok((board, script.title))
}
