//! The decision tools, answered by Liquid's hosted d1 decisions API.
//!
//! Each tool asks d1 fixed typed questions (choice / noul / score) about a short text state,
//! optionally with frames or audio, then turns the answers into the bounded output its
//! [`crate::shapes`] model describes. The model only ever picks among fixed labels; numbers such
//! as intervals and duration limits are applied in code.
//!
//! Thresholds are plain cut-offs on uncalibrated probabilities: treat outputs as work-queue hints.

use std::fmt;
use std::time::Duration;

use autovid_core::config::Settings;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde::ser::{SerializeMap, Serializer};
use serde::Serialize;
use serde_json::{Value, json};

use crate::http::{Transport, head};

/// The API call failed or answered in an unexpected shape.
#[derive(Debug, Clone, PartialEq)]
pub struct D1Error(pub String);

impl fmt::Display for D1Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for D1Error {}

type D1Result<T> = Result<T, D1Error>;

fn err<T>(msg: impl Into<String>) -> D1Result<T> {
    Err(D1Error(msg.into()))
}

// ---------------------------------------------------------------------------
// Questions (serialized in this order, as Python's dicts are)
// ---------------------------------------------------------------------------

/// What a question's `criteria` holds: labels with their meaning (choice) or levels (score).
pub enum Criteria {
    None,
    Labels(&'static [(&'static str, &'static str)]),
    Levels(&'static [&'static str]),
}

/// One typed question: `kind` is `choice`, `noul` or `score`.
pub struct Question {
    pub kind: &'static str,
    pub instructions: &'static str,
    pub criteria: Criteria,
}

impl Serialize for Question {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(None)?;
        m.serialize_entry("type", self.kind)?;
        m.serialize_entry("instructions", self.instructions)?;
        match self.criteria {
            Criteria::None => {}
            Criteria::Labels(labels) => m.serialize_entry("criteria", &Ordered(labels))?,
            Criteria::Levels(levels) => m.serialize_entry("criteria", levels)?,
        }
        m.end()
    }
}

/// An insertion-ordered JSON object.
pub struct Ordered<T: 'static>(pub &'static [(&'static str, T)]);

impl<T: Serialize> Serialize for Ordered<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().map(|(k, v)| (k, v)))
    }
}

pub type Questions = Ordered<Question>;

const fn choice(instructions: &'static str, labels: &'static [(&'static str, &'static str)]) -> Question {
    Question { kind: "choice", instructions, criteria: Criteria::Labels(labels) }
}

const fn noul(instructions: &'static str) -> Question {
    Question { kind: "noul", instructions, criteria: Criteria::None }
}

const fn score(instructions: &'static str, levels: &'static [&'static str]) -> Question {
    Question { kind: "score", instructions, criteria: Criteria::Levels(levels) }
}

const REGION_ACTIONS: &[(&str, &str)] = &[
    ("sufficient", "the existing frames describe the region well enough; no more sampling needed"),
    ("densify", "something interesting is happening but the current frames are too sparse; sample this region more densely"),
    ("inspect_more", "a specific spot is unclear and needs a few extra frames around it, without densifying the whole region"),
    ("flag_review", "the statistics are confusing or contradictory; a human should look at this region"),
];

pub const REGION_Q: Questions = Ordered(&[
    ("action", choice(
        "Given the sampler statistics in `region`, what should the video analyzer do with this region next?",
        REGION_ACTIONS)),
    ("has_content", noul(
        "Does `region` look like it contains meaningful content (action, people, events, notable scene changes) rather than dead time?")),
    ("ambiguity", score("How ambiguous is what is happening in `region`?", &[
        "clearly understood", "mostly clear with minor gaps", "significantly unclear", "cannot tell what is happening"])),
]);

macro_rules! sides {
    () => {
        "at most three frames shortly before/after the candidate cut"
    };
}

const BOUNDARY_SCENES: &[(&str, &str)] = &[
    ("same_scene", "one continuous scene: same place, subjects and lighting"),
    ("different_scene", "two different scenes: the place, subject, shot size or lighting changes"),
    ("hard_to_tell", "the frames are too similar, blurred, or too few to judge"),
];

pub const BOUNDARY_Q: Questions = Ordered(&[
    ("different_scene", choice(
        concat!("The attached frames show ", sides!(), ". Do the two sides show two clearly different scenes (place, subject, or camera setup)?"),
        BOUNDARY_SCENES)),
    ("is_cut", noul(concat!(
        "Do ", sides!(), " indicate a deliberate edit cut between them (an abrupt transition rather than continuous camera movement)?"))),
    ("cut_position", score(
        "If the true cut is not exactly at the candidate, where is it relative to the candidate frame?",
        &["clearly before the candidate frame", "essentially at the candidate frame", "clearly after the candidate frame"])),
]);

const CONTINUITY_RELATIONS: &[(&str, &str)] = &[
    ("same_scene", "one continuous scene: same setting and subjects, the activity continues across the boundary"),
    ("different_scene", "different scenes: the setting, subjects or activity clearly change at the boundary"),
    ("needs_verification", "the evidence is insufficient or contradictory; the boundary should be inspected more closely before deciding"),
];

pub const CONTINUITY_Q: Questions = Ordered(&[
    ("relation", choice(
        "`context` summarizes two adjacent windows of one video; when images are attached, the first shows the end of the left window and the second the start of the right window. Do the two windows belong to the same continuous scene?",
        CONTINUITY_RELATIONS)),
    ("shared_subjects", noul("Do the two windows share the same main subjects and setting?")),
    ("change_magnitude", score("How much changes between the left and right window?", &[
        "nothing changes: same scene continues",
        "subtle: minor drift within one scene",
        "clear: a different shot or subject, possibly the same scene",
        "complete: entirely different scene"])),
]);

const SEGMENT_VERDICTS: &[(&str, &str)] = &[
    ("accept", "the evidence supports the description; the clip is meaningful and usable in an edit"),
    ("needs_evidence", "possibly meaningful, but the frames or description are insufficient to be confident"),
    ("reject", "not meaningful: dead time, accidental recording, or nothing happens"),
    ("flag_review", "the evidence and description disagree, or the content needs a human decision"),
];

pub const SEGMENT_Q: Questions = Ordered(&[
    ("verdict", choice(
        "Judging `summary` together with the attached evidence frames, what should happen to this candidate clip?",
        SEGMENT_VERDICTS)),
    ("is_highlight", noul(
        "Could `summary` (with the frames) be a highlight worth keeping in a rough cut (action, emotion, key moment)?")),
    ("self_contained", noul(
        "Do the frames and `summary` describe a self-contained moment — the action starts and finishes inside the clip?")),
    ("quality", score("How good is this clip as edit material?", &[
        "poor: unusable (unreadable, shaky, empty)", "fair: usable but weak",
        "good: solid material", "excellent: standout material"])),
]);

const SEQUENCE_ACTIONS: &[(&str, &str)] = &[
    ("approve", "the clip choices and pacing fit this section of the music"),
    ("replace_clip", "the pacing works but one of the clips does not fit the music's mood here, or repeats footage used just before it"),
    ("slow_pace", "the cuts are too frequent for the music in this section; fewer, longer shots would fit"),
    ("fast_pace", "the cuts are too sparse for the music in this section; more frequent cuts would fit the rhythm"),
];

const SEQUENCE_CONCERNS: &[(&str, &str)] = &[
    ("none", "no notable weakness"),
    ("pacing", "the cutting rhythm does not match the music"),
    ("repetition", "clips look or sound too similar to each other"),
    ("mood_fit", "the footage mood does not match this part of the music"),
];

pub const SEQUENCE_Q: Questions = Ordered(&[
    ("action", choice(
        "Given the drafted music-section cut plan in `plan`, what should the editor change, if anything?",
        SEQUENCE_ACTIONS)),
    ("concern", choice("What is the main weakness of `plan`, if any?", SEQUENCE_CONCERNS)),
]);

const MOODS: &[(&str, &str)] = &[
    ("calm", "quiet, sparse, ambient or slow; little rhythmic drive"),
    ("neutral", "steady background music without a strong character"),
    ("energetic", "clear rhythm and movement; would suit active visuals"),
    ("driving", "intense, loud, propulsive; demands fast cutting"),
];

pub const MOOD_Q: Questions = Ordered(&[
    ("mood", choice(
        "Listen to the audio clip described in `context`. What is its overall musical character?",
        MOODS)),
    ("energy", score("How much energy does the audio have?", &[
        "very low: near silence or ambient wash", "low: gentle and restrained",
        "high: busy and assertive", "very high: loud and intense"])),
    ("builds", noul("Does the audio build in intensity toward the end (a rise or drop about to happen)?")),
]);

const LOOKS: &[(&str, &str)] = &[
    ("overcast", "grey, cloudy or flat daylight; the scene looks dull and needs warmth and life"),
    ("lush", "bright daylight on greenery, mountains, fields or sky; colours are already good"),
    ("golden", "sunset, sunrise, dusk or warm lamplight; warm light worth enhancing"),
    ("night", "dark: night, a dim room, low light, mostly shadows"),
    ("water", "rain, river, pool, sea or underwater; wet, blue-green tones"),
    ("people", "close-up of people or faces talking; skin tones matter most"),
];

pub const LOOK_Q: Questions = Ordered(&[
    ("look", choice(
        "The attached frame is one shot of a travel vlog (`context` says what happens). Which colour look suits this shot best?",
        LOOKS)),
    ("exposure", score("How is the frame exposed?", &["too dark", "well exposed", "too bright"])),
]);

/// region: densify halves the interval.
pub const DENSIFY_FACTOR: f64 = 0.5;
/// boundary: P(cut) needed to call a verified boundary.
pub const CUT_YES: f64 = 0.5;
/// segment verdict tightening.
pub const HIGHLIGHT_ACCEPT: f64 = 0.7;
pub const COMPLETE_ACTION: f64 = 0.5;
pub const MOOD_SR: usize = 16000;
pub const MOOD_MAX_S: usize = 30;

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct Media {
    content_type: &'static str,
    base64: String,
}

#[derive(Serialize)]
struct Body<'a, Q: Serialize + ?Sized> {
    model: &'a str,
    state: &'a Value,
    questions: &'a Q,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    images: Vec<Media>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    audio: Vec<Media>,
}

/// One `systemone` call; `images` are base64 JPEGs, `audio_wav` a WAV file. Returns the raw reply.
pub fn ask<Q: Serialize + ?Sized>(
    settings: &Settings,
    http: &dyn Transport,
    state: &Value,
    questions: &Q,
    images: &[String],
    audio_wav: Option<&[u8]>,
) -> D1Result<Value> {
    if settings.liquid_api_key.is_empty() {
        return err("no AUTOVID_LIQUID_API_KEY set");
    }
    let body = Body {
        model: &settings.decision_model,
        state,
        questions,
        images: images.iter().map(|b| Media { content_type: "image/jpeg", base64: b.clone() }).collect(),
        audio: audio_wav
            .filter(|a| !a.is_empty())
            .map_or_default(|a| vec![Media { content_type: "audio/wav", base64: B64.encode(a) }]),
    };
    let bytes = serde_json::to_vec(&body).expect("JSON body");
    let url = settings.liquid_base_url.trim_end_matches('/').to_string() + "/systemone";
    let bearer = format!("Bearer {}", settings.liquid_api_key);
    let headers = [("Authorization", bearer.as_str()), ("Content-Type", "application/json")];
    let r = http
        .send("POST", &url, &headers, Some(&bytes), Duration::from_secs(60))
        .map_err(|e| D1Error(format!("d1 request failed: {e}")))?;
    if r.status != 200 {
        return err(format!("d1 HTTP {}: {}", r.status, head(&r.body, 300)));
    }
    // Python lets a non-JSON 200 escape as a crash; here it is a d1 failure like any other.
    let raw: Value = serde_json::from_str(&r.body)
        .map_err(|e| D1Error(format!("d1 reply is not JSON ({e}): {}", head(&r.body, 300))))?;
    if !raw.get("answers").is_some_and(Value::is_object) {
        return err(format!("d1 reply has no answers: {}", head(&raw.to_string(), 300)));
    }
    Ok(raw)
}

fn answer<'a>(raw: &'a Value, key: &str, kind: &str) -> D1Result<&'a Value> {
    let entry = &raw["answers"][key];
    if entry.is_object() && entry["type"] == kind && entry.get(kind).is_some() {
        Ok(entry)
    } else {
        let shown = if entry.is_null() { "None".to_string() } else { entry.to_string() };
        err(format!("d1 answer '{key}' is not a {kind}: {shown}"))
    }
}

/// Python's `float(x)` for a JSON value.
fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

fn pick(raw: &Value, key: &str, labels: &[(&str, &str)]) -> D1Result<(String, f64)> {
    let entry = answer(raw, key, "choice")?;
    let label = entry["choice"].as_str().filter(|c| labels.iter().any(|(l, _)| l == c));
    let Some(label) = label else {
        return err(format!("unexpected {key} label {}", entry["choice"]));
    };
    let confidence = match entry.get("confidence") {
        None => 0.0,
        Some(c) => py_float(c).ok_or_else(|| D1Error(format!("malformed confidence at '{key}': {entry}")))?,
    };
    Ok((label.to_string(), confidence))
}

fn yes(raw: &Value, key: &str) -> D1Result<f64> {
    let entry = answer(raw, key, "noul")?;
    py_float(&entry["noul"]).ok_or_else(|| D1Error(format!("malformed noul at '{key}': {entry}")))
}

/// Nearest legend level to d1's expected score, clamped to the legend.
fn level(raw: &Value, key: &str) -> D1Result<(i64, String)> {
    let entry = answer(raw, key, "score")?;
    let malformed = || D1Error(format!("malformed score at '{key}': {entry}"));
    let legend = entry.get("legend").and_then(Value::as_object).cloned().unwrap_or_default();
    let score = py_float(&entry["score"]).filter(|s| s.is_finite()).ok_or_else(malformed)?;
    let top = legend.keys().map(|k| k.trim().parse::<i64>()).collect::<Result<Vec<_>, _>>().map_err(|_| malformed())?;
    let top = top.into_iter().max().ok_or_else(malformed)?;
    // Python's round(): halves go to the even neighbour.
    let level = (score.round_ties_even() as i64).max(0).min(top);
    let text = legend.get(&level.to_string()).ok_or_else(malformed)?;
    Ok((level, text.as_str().map_or_else(|| text.to_string(), str::to_string)))
}

// ---------------------------------------------------------------------------
// Tools → output value of the matching `shapes` model
// ---------------------------------------------------------------------------

fn labels(q: &Questions, key: &str) -> &'static [(&'static str, &'static str)] {
    match q.0.iter().find(|(k, _)| *k == key).map(|(_, q)| &q.criteria) {
        Some(Criteria::Labels(l)) => l,
        _ => &[],
    }
}

pub fn video_region(
    s: &Settings,
    http: &dyn Transport,
    summary: &str,
    current_interval_s: f64,
    min_interval_s: f64,
    max_interval_s: f64,
) -> D1Result<Value> {
    let raw = ask(s, http, &json!({"region": summary}), &REGION_Q, &[], None)?;
    let (action, conf) = pick(&raw, "action", labels(&REGION_Q, "action"))?;
    let (level, text) = level(&raw, "ambiguity")?;
    let suggested = (action == "densify")
        .then(|| (current_interval_s * DENSIFY_FACTOR).min(max_interval_s).max(min_interval_s));
    let has_content = yes(&raw, "has_content")?;
    Ok(json!({"action": action, "suggested_interval_s": suggested, "has_content": has_content,
              "ambiguity_level": level, "ambiguity_text": text, "confidence": conf, "details": raw}))
}

pub fn video_boundary(s: &Settings, http: &dyn Transport, context: &str, before: &[String], after: &[String]) -> D1Result<Value> {
    let images: Vec<String> = before.iter().chain(after).cloned().collect();
    let raw = ask(s, http, &json!({"context": context}), &BOUNDARY_Q, &images, None)?;
    let (scene, conf) = pick(&raw, "different_scene", labels(&BOUNDARY_Q, "different_scene"))?;
    let cut_p = yes(&raw, "is_cut")?;
    let (level, _) = level(&raw, "cut_position")?;
    let verdict = if scene == "different_scene" && cut_p >= CUT_YES {
        "boundary"
    } else if scene == "same_scene" && cut_p < CUT_YES {
        "not_boundary"
    } else {
        "shift"
    };
    let hint = ["before", "at", "after"]
        .get(level as usize)
        .ok_or_else(|| D1Error(format!("cut_position level {level} is outside before/at/after")))?;
    Ok(json!({"verdict": verdict, "position_hint": hint, "cut_probability": cut_p, "confidence": conf,
              "details": raw}))
}

pub fn video_continuity(s: &Settings, http: &dyn Transport, context: &str, images: &[String]) -> D1Result<Value> {
    let raw = ask(s, http, &json!({"context": context}), &CONTINUITY_Q, images, None)?;
    let (relation, conf) = pick(&raw, "relation", labels(&CONTINUITY_Q, "relation"))?;
    let (level, text) = level(&raw, "change_magnitude")?;
    let shared = yes(&raw, "shared_subjects")?;
    Ok(json!({"relation": relation, "shared_subjects": shared, "change_level": level, "change_text": text,
              "confidence": conf, "details": raw}))
}

pub fn video_segment(
    s: &Settings,
    http: &dyn Transport,
    summary: &str,
    frames: &[String],
    duration_s: Option<f64>,
    min_duration_s: f64,
) -> D1Result<Value> {
    let raw = ask(s, http, &json!({"summary": summary}), &SEGMENT_Q, frames, None)?;
    let (mut verdict, conf) = pick(&raw, "verdict", labels(&SEGMENT_Q, "verdict"))?;
    let (highlight, complete) = (yes(&raw, "is_highlight")?, yes(&raw, "self_contained")?);
    let (level, text) = level(&raw, "quality")?;
    // Contradiction: called a highlight but judged not meaningful, or vice versa.
    if (highlight >= HIGHLIGHT_ACCEPT && verdict == "reject") || (highlight < 1.0 - HIGHLIGHT_ACCEPT && verdict == "accept") {
        verdict = "flag_review".into();
    // A confident, complete highlight is accepted even when d1 hedged; a too-short clip never is.
    } else if verdict == "needs_evidence"
        && highlight >= HIGHLIGHT_ACCEPT
        && complete >= COMPLETE_ACTION
        && duration_s.is_none_or(|d| d >= min_duration_s)
    {
        verdict = "accept".into();
    } else if verdict == "accept" && duration_s.is_some_and(|d| d < min_duration_s) {
        verdict = "needs_evidence".into();
    }
    Ok(json!({"verdict": verdict, "is_highlight": highlight, "self_contained": complete, "quality_level": level,
              "quality_text": text, "confidence": conf, "details": raw}))
}

pub fn music_sequence(s: &Settings, http: &dyn Transport, plan: &str) -> D1Result<Value> {
    let raw = ask(s, http, &json!({"plan": plan}), &SEQUENCE_Q, &[], None)?;
    let (action, conf) = pick(&raw, "action", labels(&SEQUENCE_Q, "action"))?;
    let (concern, _) = pick(&raw, "concern", labels(&SEQUENCE_Q, "concern"))?;
    Ok(json!({"action": action, "concern": concern, "confidence": conf, "details": raw}))
}

/// A mono 16-bit PCM WAV file (Python's `wave` module output).
fn wav(pcm: &[u8], rate: u32) -> Vec<u8> {
    let n = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + n).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// `audio_pcm16_b64`: 16 kHz mono int16 PCM; sent as a WAV of at most 30 s.
pub fn music_mood(s: &Settings, http: &dyn Transport, context: &str, audio_pcm16_b64: &str) -> D1Result<Value> {
    let pcm = B64.decode(audio_pcm16_b64).map_err(|e| D1Error(format!("audio is not valid base64: {e}")))?;
    let pcm = &pcm[..pcm.len().min(MOOD_MAX_S * MOOD_SR * 2)];
    if pcm.is_empty() {
        return err("audio decoded to zero samples");
    }
    let raw = ask(s, http, &json!({"context": context}), &MOOD_Q, &[], Some(&wav(pcm, MOOD_SR as u32)))?;
    let (mood, conf) = pick(&raw, "mood", labels(&MOOD_Q, "mood"))?;
    let (level, _) = level(&raw, "energy")?;
    let builds = yes(&raw, "builds")?;
    Ok(json!({"mood": mood, "energy_level": level, "builds": builds, "confidence": conf, "details": raw}))
}

/// Colour look for one shot from its middle frame; `exposure_level` 0 dark, 1 fine, 2 bright.
pub fn shot_look(s: &Settings, http: &dyn Transport, context: &str, frame: &str) -> D1Result<Value> {
    let raw = ask(s, http, &json!({"context": context}), &LOOK_Q, &[frame.to_string()], None)?;
    let (look, conf) = pick(&raw, "look", labels(&LOOK_Q, "look"))?;
    let (level, _) = level(&raw, "exposure")?;
    Ok(json!({"look": look, "exposure_level": level, "confidence": conf, "details": raw}))
}

/// The tool names `DecisionClient` calls (Python's `TOOLS` table).
pub const TOOLS: [&str; 7] = [
    "decision_video_region",
    "decision_video_boundary",
    "decision_video_continuity",
    "decision_video_segment",
    "decision_music_sequence",
    "decision_music_mood",
    "decision_shot_look",
];

/// Run tool `name` with Python-style keyword `args` (an object), e.g.
/// `{"summary": …, "current_interval_s": 2.0}`. `None` for an unknown tool name.
pub fn call(name: &str, s: &Settings, http: &dyn Transport, args: &Value) -> Option<D1Result<Value>> {
    let text = |k: &str| args[k].as_str().unwrap_or_default();
    let num = |k: &str, default: f64| args[k].as_f64().unwrap_or(default);
    let list = |k: &str| -> Vec<String> {
        args[k].as_array().map_or_default(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
    };
    Some(match name {
        "decision_video_region" => video_region(
            s, http, text("summary"), num("current_interval_s", 0.0), num("min_interval_s", 0.5), num("max_interval_s", 30.0)),
        "decision_video_boundary" => video_boundary(s, http, text("context"), &list("before"), &list("after")),
        "decision_video_continuity" => video_continuity(s, http, text("context"), &list("images")),
        "decision_video_segment" => video_segment(
            s, http, text("summary"), &list("frames"), args["duration_s"].as_f64(), num("min_duration_s", 0.5)),
        "decision_music_sequence" => music_sequence(s, http, text("plan")),
        "decision_music_mood" => music_mood(s, http, text("context"), text("audio_pcm16_b64")),
        "decision_shot_look" => shot_look(s, http, text("context"), text("frame")),
        _ => return None,
    })
}
