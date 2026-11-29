//! EDL validation — an EDL must be renderable before anyone spends minutes on it. Errors block
//! rendering; warnings surface to the reviewer without blocking.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use autovid_core::Result;
use autovid_core::edl::Edl;
use rusqlite::{Connection, params_from_iter};
use serde::Serialize;

use crate::py_repr;

/// An item may leave the segment's span (the source file is what gets cut) but never the asset's
/// duration.
pub const ASSET_TOLERANCE_S: f64 = 0.25;
pub const SEGMENT_TOLERANCE_S: f64 = 0.05;
pub const GAP_TOLERANCE_S: f64 = 0.5;
/// Mirrors [`crate::storyboard::OVERSHOOT_TOLERANCE`].
pub const TARGET_TOLERANCE: f64 = 1.2;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ValidationIssue {
    /// error | warning
    pub severity: String,
    pub code: String,
    pub item_index: Option<usize>,
    pub clip_id: Option<i64>,
    pub message: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct EdlValidation {
    pub errors: Vec<ValidationIssue>,
    pub warnings: Vec<ValidationIssue>,
}

impl EdlValidation {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    fn issue(&mut self, severity: &str, code: &str, message: String, at: Option<(usize, i64)>) {
        let bucket = if severity == "error" { &mut self.errors } else { &mut self.warnings };
        bucket.push(ValidationIssue {
            severity: severity.into(),
            code: code.into(),
            item_index: at.map(|a| a.0),
            clip_id: at.map(|a| a.1),
            message,
        });
    }
}

struct Seg {
    asset_id: String,
    start_s: f64,
    end_s: f64,
    source_path: String,
    duration_s: f64,
    width: Option<i64>,
    height: Option<i64>,
    fps: Option<f64>,
    has_audio: Option<i64>,
}

pub fn validate_edl(conn: &Connection, board: &Edl) -> Result<EdlValidation> {
    let mut v = EdlValidation::default();
    if board.items.is_empty() {
        v.issue("error", "empty", "EDL has no items".into(), None);
        return Ok(v);
    }

    // One lookup per distinct segment: span, source path, media properties.
    let ids: BTreeSet<i64> = board.items.iter().map(|i| i.clip_id).collect();
    let placeholders = vec!["?"; ids.len()].join(",");
    let mut stmt = conn.prepare(&format!(
        "SELECT s.id, s.asset_id, s.start_s, s.end_s, a.path AS source_path,
                a.duration_s, a.width, a.height, a.fps, a.has_audio
         FROM segments s JOIN assets a ON a.id = s.asset_id
         WHERE s.id IN ({placeholders})"
    ))?;
    let segs: HashMap<i64, Seg> = stmt
        .query_map(params_from_iter(&ids), |r| {
            Ok((
                r.get(0)?,
                Seg {
                    asset_id: r.get(1)?,
                    start_s: r.get(2)?,
                    end_s: r.get(3)?,
                    source_path: r.get(4)?,
                    duration_s: r.get(5)?,
                    width: r.get(6)?,
                    height: r.get(7)?,
                    fps: r.get(8)?,
                    has_audio: r.get(9)?,
                },
            ))
        })?
        .collect::<rusqlite::Result<_>>()?;

    let mut sizes: BTreeSet<(i64, i64)> = BTreeSet::new();
    let mut rates: Vec<f64> = Vec::new();
    let mut audio_flags: BTreeSet<bool> = BTreeSet::new();
    for (idx, item) in board.items.iter().enumerate() {
        let (n, at) = (idx + 1, Some((idx, item.clip_id)));
        let Some(seg) = segs.get(&item.clip_id) else {
            v.issue("error", "missing_segment", format!("item {n} references unknown segment {}", item.clip_id), at);
            continue;
        };
        if item.source_start < 0.0 || item.source_end <= item.source_start {
            let msg = format!("item {n}: invalid source range {:.2}–{:.2}s", item.source_start, item.source_end);
            v.issue("error", "bad_range", msg, at);
        }
        if item.speed <= 0.0 {
            v.issue("error", "bad_speed", format!("item {n}: speed must be positive"), at);
        }
        if item.source_end > seg.duration_s + ASSET_TOLERANCE_S {
            let msg = format!("item {n}: source end {:.2}s is past the asset's {:.2}s", item.source_end, seg.duration_s);
            v.issue("error", "beyond_asset", msg, at);
        } else if item.source_start < seg.start_s - SEGMENT_TOLERANCE_S || item.source_end > seg.end_s + SEGMENT_TOLERANCE_S {
            let msg = format!(
                "item {n}: source range leaves the scene span {:.2}–{:.2}s (still cut from the original)",
                seg.start_s, seg.end_s
            );
            v.issue("warning", "beyond_segment", msg, at);
        }
        if !item.asset_id.is_empty() && seg.asset_id != item.asset_id {
            let msg = format!("item {n}: asset_id {} differs from segment {}'s asset", py_repr(&item.asset_id), item.clip_id);
            v.issue("warning", "asset_mismatch", msg, at);
        }
        if !Path::new(&seg.source_path).exists() {
            v.issue("error", "missing_source", format!("item {n}: source file missing: {}", seg.source_path), at);
        }
        if let (Some(w), Some(h)) = (seg.width.filter(|&w| w != 0), seg.height.filter(|&h| h != 0)) {
            sizes.insert((w, h));
        }
        if let Some(fps) = seg.fps.filter(|&f| f != 0.0) {
            rates.push(fps);
        }
        audio_flags.insert(seg.has_audio.is_some_and(|a| a != 0));

        // Timeline placement (v2 items): overlaps corrupt the cut; gaps mean the timeline
        // silently diverges from the plan.
        if let (Some(ts), Some(te)) = (item.timeline_start, item.timeline_end) {
            if te <= ts {
                v.issue("error", "bad_timeline", format!("item {n}: timeline end {te:.2} ≤ start {ts:.2}"), at);
            }
            if let Some(prev_end) = idx.checked_sub(1).and_then(|p| board.items[p].timeline_end) {
                if ts < prev_end - 1e-6 {
                    let msg = format!("item {n} starts at {ts:.2}s before item {idx} ends at {prev_end:.2}s");
                    v.issue("error", "overlap", msg, at);
                }
                if ts > prev_end + GAP_TOLERANCE_S {
                    v.issue("warning", "gap", format!("{:.2}s gap between items {idx} and {n}", ts - prev_end), at);
                }
            }
        }
    }

    if sizes.len() > 1 {
        let list = sizes.iter().map(|(w, h)| format!("{w}x{h}")).collect::<Vec<_>>().join(", ");
        let msg = format!(
            "items span multiple resolutions ({list}) — the renderer conforms them to the majority size \
             (letterboxed re-encode, so rendering is slower)"
        );
        v.issue("warning", "mixed_resolution", msg, None);
    }
    if audio_flags.len() > 1 {
        let msg = "items mix audio and silent sources — the renderer adds silence to the silent ones \
                   so the audio track stays aligned";
        v.issue("warning", "mixed_audio", msg.into(), None);
    }
    if !rates.is_empty() {
        let (lo, hi) = rates.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| (lo.min(r), hi.max(r)));
        if hi - lo > hi * 0.01 {
            let msg = format!(
                "items span frame rates {lo:.2}–{hi:.2} fps — the renderer converts them to one rate when it conforms the clips"
            );
            v.issue("warning", "mixed_fps", msg, None);
        }
    }

    if board.target_duration_s > 0.0 {
        let dur = board.duration_s();
        if dur > board.target_duration_s * TARGET_TOLERANCE {
            let msg = format!(
                "duration {dur:.1}s exceeds the {:.1}s target beyond the {TARGET_TOLERANCE:.1}× tolerance",
                board.target_duration_s
            );
            v.issue("warning", "over_target", msg, None);
        }
    }
    Ok(v)
}
