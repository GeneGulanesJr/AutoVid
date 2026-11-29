//! Decision-layer client: Liquid's hosted d1 decisions API (see [`crate::d1`]).
//!
//! Every analyzer decision (sampling policy, boundary verification, segment acceptance, music
//! review, shot look) goes through here. Three modes (`Settings::decision_mode`):
//!
//! - `auto` (default): call d1; if it fails (or no API key is set), fall back to documented
//!   heuristics so the pipeline keeps running.
//! - `d1`: d1 is required; a failure is an error.
//! - `heuristic`: never call it.
//!
//! Every decision — heuristic or model — is logged to the `decisions` table with the action,
//! confidence, engine and elapsed time, so decision-guided processing stays measurable.

use std::fmt;
use std::time::Instant;

use autovid_core::config::Settings;
use rusqlite::{Connection, params};
use serde::Serialize;
use serde_json::{Value, json};

use crate::d1;
use crate::http::{Transport, UreqTransport};
use crate::pyjson;
use crate::shapes::{
    MusicMoodOutput, MusicSequenceOutput, Shape, ShotLookOutput, VideoBoundaryOutput, VideoContinuityOutput,
    VideoRegionOutput, VideoSegmentOutput,
};

/// Why a decision could not be made by d1.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionError {
    /// The d1 API could not be reached or the call failed. `auto` mode falls back on this.
    Unavailable(String),
    /// A tool's output does not match its `shapes` model: a code bug, not an outage — it always
    /// propagates instead of triggering the heuristic fallback.
    Protocol(String),
}

impl fmt::Display for DecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) | Self::Protocol(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for DecisionError {}

impl From<DecisionError> for autovid_core::Error {
    fn from(e: DecisionError) -> Self {
        autovid_core::Error::new(e.to_string())
    }
}

pub type DecisionResult<T> = Result<T, DecisionError>;

// ---------------------------------------------------------------------------
// Inputs / results
// ---------------------------------------------------------------------------

/// What the sampler knows about a region — composed into the model state.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RegionStats {
    pub asset_id: String,
    pub region_id: String,
    pub start_s: f64,
    pub end_s: f64,
    pub scene_changes: i64,
    pub mean_motion: f64,
    pub max_motion: f64,
    pub current_interval_s: f64,
    pub vlm_uncertainty: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionAction {
    /// sufficient | densify | `inspect_more` | `flag_review`
    pub action: String,
    pub suggested_interval_s: Option<f64>,
    pub has_content: f64,
    pub ambiguity_level: i64,
    pub confidence: f64,
    /// "heuristic" or the engine identity from the server.
    pub engine: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BoundaryVerdict {
    /// boundary | shift | `not_boundary`
    pub verdict: String,
    /// before | at | after
    pub position_hint: String,
    pub cut_probability: f64,
    pub confidence: f64,
    pub engine: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContinuityVerdict {
    /// `same_scene` | `different_scene` | `needs_verification`
    pub relation: String,
    pub shared_subjects: f64,
    pub change_level: i64,
    pub confidence: f64,
    pub engine: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SequenceReview {
    /// approve | `replace_clip` | `slow_pace` | `fast_pace`
    pub action: String,
    /// none | pacing | repetition | `mood_fit`
    pub concern: String,
    pub confidence: f64,
    pub engine: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoodVerdict {
    /// calm | neutral | energetic | driving
    pub mood: String,
    pub energy_level: i64,
    pub builds: f64,
    pub confidence: f64,
    pub engine: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LookVerdict {
    /// overcast | lush | golden | night | water | people
    pub look: String,
    /// 0 too dark, 1 fine, 2 too bright
    pub exposure_level: i64,
    pub confidence: f64,
    pub engine: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SegmentVerdict {
    /// accept | `needs_evidence` | reject | `flag_review`
    pub verdict: String,
    pub is_highlight: f64,
    pub self_contained: f64,
    pub quality_level: i64,
    pub confidence: f64,
    pub engine: String,
    pub elapsed_ms: f64,
}

// ---------------------------------------------------------------------------
// Tool backend
// ---------------------------------------------------------------------------

/// Runs one decision tool (`name` from [`d1::TOOLS`], Python-style keyword `args`) and returns its
/// output object. Tests pass a closure `|name, args| -> DecisionResult<Value>` instead of d1.
pub trait ToolCaller {
    fn call_tool(&self, name: &str, args: &Value) -> DecisionResult<Value>;
}

impl<F: Fn(&str, &Value) -> DecisionResult<Value>> ToolCaller for F {
    fn call_tool(&self, name: &str, args: &Value) -> DecisionResult<Value> {
        self(name, args)
    }
}

/// The real backend: the hosted d1 API over one pooled HTTP connection.
pub struct D1Tools {
    pub settings: Settings,
    pub http: Box<dyn Transport>,
}

impl ToolCaller for D1Tools {
    /// Any d1 failure is "unavailable".
    fn call_tool(&self, name: &str, args: &Value) -> DecisionResult<Value> {
        match d1::call(name, &self.settings, self.http.as_ref(), args) {
            Some(out) => out.map_err(|e| DecisionError::Unavailable(format!("{name}: {e}"))),
            None => Err(DecisionError::Protocol(format!("unknown decision tool {name}"))),
        }
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Typed wrapper around the d1 decision tools + fallbacks.
pub struct DecisionClient<'a> {
    pub settings: Settings,
    /// `auto` | `d1` | `heuristic` (from `settings.decision_mode`).
    pub mode: String,
    conn: Option<&'a Connection>,
    tools: Box<dyn ToolCaller + 'a>,
}

impl<'a> DecisionClient<'a> {
    /// A client calling d1 over HTTP; decisions are logged to `conn` when given.
    pub fn new(settings: Settings, conn: Option<&'a Connection>) -> Self {
        let tools = D1Tools { settings: settings.clone(), http: Box::new(UreqTransport::default()) };
        Self::with_tools(settings, conn, tools)
    }

    /// A client over any tool backend (a [`D1Tools`] with a fake transport, or a closure).
    pub fn with_tools(settings: Settings, conn: Option<&'a Connection>, tools: impl ToolCaller + 'a) -> Self {
        Self { mode: settings.decision_mode.clone(), settings, conn, tools: Box::new(tools) }
    }

    /// The tool's raw output, or `None` when the heuristic should answer: heuristic mode, or d1
    /// unavailable outside `d1` mode.
    fn try_tool(&self, name: &str, args: &Value, fallback: &str) -> DecisionResult<Option<Value>> {
        if self.mode == "heuristic" {
            return Ok(None);
        }
        match self.tools.call_tool(name, args) {
            Ok(raw) => Ok(Some(raw)),
            Err(DecisionError::Unavailable(e)) if self.mode != "d1" => {
                eprintln!("warning: Decision server unavailable, {fallback}: {e}");
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// Next bounded sampling action for a region.
    pub fn decide_region(&self, stats: &RegionStats) -> DecisionResult<RegionAction> {
        #[derive(Serialize)]
        struct Payload<'s> {
            stats: &'s RegionStats,
        }
        let started = Instant::now();
        let tool = "decision_video_region";
        let args = json!({
            "summary": pyjson::dumps(stats, true),
            "current_interval_s": stats.current_interval_s,
            "min_interval_s": 0.5,
            "max_interval_s": 30.0,
        });
        if let Some(raw) = self.try_tool(tool, &args, "heuristic fallback")? {
            let out = region_from_tool(&raw)?;
            self.log(Some(&stats.asset_id), tool, &out.action, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        let out = region_heuristic(stats, started);
        self.log(Some(&stats.asset_id), tool, &out.action, &Payload { stats }, out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Verify a candidate cut from frames before/after it.
    pub fn decide_boundary(&self, asset_id: &str, context: &str, before: &[String], after: &[String]) -> DecisionResult<BoundaryVerdict> {
        let started = Instant::now();
        let tool = "decision_video_boundary";
        let args = json!({"context": context, "before": before, "after": after});
        if let Some(raw) = self.try_tool(tool, &args, "heuristic fallback")? {
            let out = parse::<VideoBoundaryOutput>(&raw, "boundary")?;
            let out = BoundaryVerdict {
                verdict: out.verdict,
                position_hint: out.position_hint,
                cut_probability: out.cut_probability,
                confidence: out.confidence,
                engine: engine_of(&raw),
                elapsed_ms: 0.0,
            };
            self.log(Some(asset_id), tool, &out.verdict, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        // No vision in fallback mode: never claim a boundary we cannot see.
        let out = BoundaryVerdict {
            verdict: "shift".into(),
            position_hint: "at".into(),
            cut_probability: 0.5,
            confidence: 0.0,
            engine: "heuristic".into(),
            elapsed_ms: ms(started),
        };
        self.log(Some(asset_id), tool, &out.verdict, &json!({"reason": "fallback"}), out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Do two adjacent windows belong to one continuous scene?
    ///
    /// `images` (end-of-left, start-of-right frames) go to d1. Fallback: trust the scene-change
    /// detector — a nearby cut means different scenes, no cut means the scene continues.
    pub fn decide_continuity(&self, asset_id: &str, context: &str, images: &[String], near_cut: bool) -> DecisionResult<ContinuityVerdict> {
        let started = Instant::now();
        let tool = "decision_video_continuity";
        let args = json!({"context": context, "images": images});
        if let Some(raw) = self.try_tool(tool, &args, "heuristic fallback")? {
            let out = parse::<VideoContinuityOutput>(&raw, "continuity")?;
            let out = ContinuityVerdict {
                relation: out.relation,
                shared_subjects: out.shared_subjects,
                change_level: out.change_level,
                confidence: out.confidence,
                engine: engine_of(&raw),
                elapsed_ms: 0.0,
            };
            self.log(Some(asset_id), tool, &out.relation, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        let out = ContinuityVerdict {
            relation: if near_cut { "different_scene" } else { "same_scene" }.into(),
            shared_subjects: 0.5,
            change_level: if near_cut { 2 } else { 0 },
            confidence: 0.0,
            engine: "heuristic".into(),
            elapsed_ms: ms(started),
        };
        let payload = json!({"near_cut": near_cut, "reason": "fallback"});
        self.log(Some(asset_id), tool, &out.relation, &payload, out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Review a drafted music-section cut plan (bounded planner adjustments).
    ///
    /// Music plans span multiple assets, so the decision is logged without an asset. Fallback:
    /// approve — the deterministic planner stands.
    pub fn decide_sequence_review(&self, context: &str) -> DecisionResult<SequenceReview> {
        let started = Instant::now();
        let tool = "decision_music_sequence";
        if let Some(raw) = self.try_tool(tool, &json!({"plan": context}), "heuristic fallback")? {
            let out = parse::<MusicSequenceOutput>(&raw, "sequence review")?;
            let out = SequenceReview {
                action: out.action,
                concern: out.concern,
                confidence: out.confidence,
                engine: engine_of(&raw),
                elapsed_ms: 0.0,
            };
            self.log(None, tool, &out.action, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        let out = SequenceReview {
            action: "approve".into(),
            concern: "none".into(),
            confidence: 0.0,
            engine: "heuristic".into(),
            elapsed_ms: ms(started),
        };
        self.log(None, tool, &out.action, &json!({"reason": "fallback"}), out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Classify a music section by listening (`audio_b64`: 16 kHz mono int16 PCM, base64).
    /// Fallback: `fallback_mood` — the caller's energy-derived guess (Python default "neutral").
    pub fn decide_music_mood(&self, context: &str, audio_b64: &str, fallback_mood: &str) -> DecisionResult<MoodVerdict> {
        let started = Instant::now();
        let tool = "decision_music_mood";
        let args = json!({"context": context, "audio_pcm16_b64": audio_b64});
        if let Some(raw) = self.try_tool(tool, &args, "energy fallback")? {
            let out = parse::<MusicMoodOutput>(&raw, "mood")?;
            let out = MoodVerdict {
                mood: out.mood,
                energy_level: out.energy_level,
                builds: out.builds,
                confidence: out.confidence,
                engine: engine_of(&raw),
                elapsed_ms: 0.0,
            };
            self.log(None, tool, &out.mood, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        let out = MoodVerdict {
            mood: fallback_mood.into(),
            energy_level: 1,
            builds: 0.0,
            confidence: 0.0,
            engine: "heuristic".into(),
            elapsed_ms: ms(started),
        };
        let payload = json!({"fallback_mood": fallback_mood});
        self.log(None, tool, &out.mood, &payload, out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Colour look for one shot from its middle frame. Fallback: the all-round "overcast" look.
    pub fn decide_look(&self, asset_id: &str, context: &str, frame: &str) -> DecisionResult<LookVerdict> {
        let started = Instant::now();
        let tool = "decision_shot_look";
        let args = json!({"context": context, "frame": frame});
        if let Some(raw) = self.try_tool(tool, &args, "default look")? {
            let out = parse::<ShotLookOutput>(&raw, "look")?;
            let out = LookVerdict {
                look: out.look,
                exposure_level: out.exposure_level,
                confidence: out.confidence,
                engine: engine_of(&raw),
                elapsed_ms: 0.0,
            };
            self.log(Some(asset_id), tool, &out.look, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        let out = LookVerdict {
            look: "overcast".into(),
            exposure_level: 1,
            confidence: 0.0,
            engine: "heuristic".into(),
            elapsed_ms: ms(started),
        };
        self.log(Some(asset_id), tool, &out.look, &json!({"reason": "fallback"}), out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Accept/reject a candidate clip from evidence frames + summary (Python default
    /// `min_duration_s` 0.5).
    pub fn decide_segment(
        &self,
        asset_id: &str,
        summary: &str,
        frames: &[String],
        duration_s: Option<f64>,
        min_duration_s: f64,
    ) -> DecisionResult<SegmentVerdict> {
        let started = Instant::now();
        let tool = "decision_video_segment";
        let args = json!({"summary": summary, "frames": frames, "duration_s": duration_s, "min_duration_s": min_duration_s});
        if let Some(raw) = self.try_tool(tool, &args, "heuristic fallback")? {
            let out = parse::<VideoSegmentOutput>(&raw, "segment")?;
            let out = SegmentVerdict {
                verdict: out.verdict,
                is_highlight: out.is_highlight,
                self_contained: out.self_contained,
                quality_level: out.quality_level,
                confidence: out.confidence,
                engine: engine_of(&raw),
                elapsed_ms: 0.0,
            };
            self.log(Some(asset_id), tool, &out.verdict, &raw, out.confidence, &out.engine, out.elapsed_ms);
            return Ok(out);
        }
        let out = SegmentVerdict {
            verdict: "needs_evidence".into(),
            is_highlight: 0.5,
            self_contained: 0.5,
            quality_level: 1,
            confidence: 0.0,
            engine: "heuristic".into(),
            elapsed_ms: ms(started),
        };
        self.log(Some(asset_id), tool, &out.verdict, &json!({"reason": "fallback"}), out.confidence, "heuristic", out.elapsed_ms);
        Ok(out)
    }

    /// Append one row to `decisions`; a failure is reported, never raised.
    #[allow(clippy::too_many_arguments)]
    fn log<P: Serialize + ?Sized>(
        &self,
        asset_id: Option<&str>,
        tool: &str,
        action: &str,
        payload: &P,
        confidence: f64,
        engine: &str,
        elapsed_ms: f64,
    ) {
        let Some(conn) = self.conn else { return };
        let mut payload_json = pyjson::dumps(payload, false);
        // Audit trail, not a data store — cap dumps (the text is ASCII, so bytes are chars).
        payload_json.truncate(4096);
        let result = conn.execute(
            "INSERT INTO decisions (asset_id, tool, action, payload_json, confidence, engine_version, elapsed_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![asset_id, tool, action, payload_json, confidence, engine, elapsed_ms],
        );
        if let Err(e) = result {
            eprintln!("error: Failed to log decision ({}/{tool}): {e}", asset_id.unwrap_or("None"));
        }
    }
}

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn parse<T: Shape>(raw: &Value, what: &str) -> DecisionResult<T> {
    T::from_value(raw).map_err(|e| DecisionError::Protocol(format!("unexpected {what} output: {e}")))
}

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

/// The engine identity: the output's `model`, else its d1 reply's `model`, else "d1".
fn engine_of(raw: &Value) -> String {
    let model = Some(&raw["model"]).filter(|m| truthy(m)).or_else(|| Some(&raw["details"]["model"]).filter(|m| truthy(m)));
    match model {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => "d1".into(),
    }
}

fn region_from_tool(raw: &Value) -> DecisionResult<RegionAction> {
    let out = parse::<VideoRegionOutput>(raw, "region")?;
    Ok(RegionAction {
        engine: engine_of(raw),
        elapsed_ms: out.details.get("elapsed_ms").and_then(Value::as_f64).unwrap_or(0.0),
        action: out.action,
        suggested_interval_s: out.suggested_interval_s,
        has_content: out.has_content,
        ambiguity_level: out.ambiguity_level,
        confidence: out.confidence,
    })
}

/// Motion/scene-change rules; conservative stand-in for the model.
fn region_heuristic(stats: &RegionStats, started: Instant) -> RegionAction {
    let elapsed = ms(started);
    let action = if stats.vlm_uncertainty.is_some_and(|u| u >= 0.6) {
        "flag_review"
    } else if stats.mean_motion >= 0.25 || stats.scene_changes >= 2 {
        "densify"
    } else if stats.mean_motion >= 0.10 || stats.scene_changes == 1 {
        "inspect_more"
    } else {
        "sufficient"
    };
    RegionAction {
        action: action.into(),
        suggested_interval_s: (action == "densify").then_some(stats.current_interval_s / 2.0),
        has_content: (stats.mean_motion * 4.0).min(1.0),
        ambiguity_level: if action == "flag_review" { 3 } else { 1 },
        confidence: 0.0,
        engine: "heuristic".into(),
        elapsed_ms: elapsed,
    }
}
