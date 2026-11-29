//! Music-driven edit decision planner.
//!
//! Takes the scene catalog (accepted/approved segments) plus a [`MusicAnalysis`] and produces a
//! stored, editable EDL v2: every item carries timeline positions, the musical event it cuts on,
//! its transition, and audio handling. Rendering the EDL never re-asks the models.
//!
//! Three modes share the same music analysis:
//!
//! - `beat` — cuts snap to a beat grid (every `beats_per_cut` beats). Rhythm first.
//! - `cinematic` — each music section is divided at natural proportions and pacing follows the
//!   section's role (long establishing shots in the intro, quick cuts in the climax); cuts may
//!   fall between beats.
//! - `hybrid` (default) — beat-snapped inside sections whose energy is above the track's median,
//!   structure-paced elsewhere.
//!
//! Section roles are derived from the energy curve: first section = intro, last = outro, the
//! highest-energy middle section = climax, the rest = build. The d1 decision layer reviews each
//! section's plan (bounded: approve / replace a clip / slow down / speed up) — it never estimates
//! timing itself.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;

use autovid_core::config::Settings;
use autovid_core::edl::{self, Edl, EdlItem};
use autovid_core::{Error, Result};
use autovid_llm::{DecisionClient, py_json_dumps};
use autovid_music::{MusicAnalysis, MusicSection, section_audio_b64};
use rusqlite::Connection;
use serde::Serialize;

use crate::py_round;
use crate::storyboard::{Candidate, NO_SEGMENTS, TAG_OVERLAP_MAX, by_rank, load_candidates, tag_overlap};

/// A shorter cut makes footage incomprehensible.
pub const MIN_SLOT_S: f64 = 1.5;
pub const MAX_SLOT_S: f64 = 20.0;

/// Beats per cut, per section role, per style.
pub const STYLE_PACING: [(&str, [(&str, i64); 4]); 3] = [
    ("fast_paced", [("intro", 8), ("build", 4), ("climax", 2), ("outro", 6)]),
    ("cinematic", [("intro", 16), ("build", 8), ("climax", 4), ("outro", 12)]),
    ("social", [("intro", 6), ("build", 3), ("climax", 2), ("outro", 4)]),
];
pub const DEFAULT_STYLE: &str = "cinematic";

fn beats_per_cut(style: &str, role: &str) -> i64 {
    let pacing = STYLE_PACING.iter().find(|(s, _)| *s == style).unwrap_or(&STYLE_PACING[1]).1;
    pacing.iter().find(|(r, _)| *r == role).map_or(4, |(_, k)| *k)
}

/// Label music sections intro / build / climax / outro from the energy curve.
pub fn derive_structure(music: &MusicAnalysis) -> Result<Vec<(&'static str, MusicSection)>> {
    let secs = &music.sections;
    if secs.is_empty() {
        return Err(Error::new("music analysis produced no sections"));
    }
    let mut roles = vec!["build"; secs.len()];
    roles[0] = "intro";
    *roles.last_mut().expect("non-empty") = "outro";
    if secs.len() >= 3 {
        let climax = (0..secs.len()).fold(0, |m, i| if secs[i].energy_mean > secs[m].energy_mean { i } else { m });
        if 0 < climax && climax < secs.len() - 1 {
            roles[climax] = "climax";
        }
    }
    Ok(roles.into_iter().zip(secs.iter().copied()).collect())
}

fn beats_between(music: &MusicAnalysis, start: f64, end: f64) -> &[f64] {
    let beats = &music.beats; // ascending
    let a = beats.partition_point(|&b| b < start - 1e-6);
    let b = beats.partition_point(|&b| b < end);
    &beats[a..b.max(a)]
}

fn section_energy(music: &MusicAnalysis, start: f64, end: f64) -> f64 {
    let energies: Vec<f64> = music.sections.iter().filter(|s| s.start < end && s.end > start).map(|s| s.energy_mean).collect();
    if energies.is_empty() { 0.0 } else { energies.iter().sum::<f64>() / energies.len() as f64 }
}

fn uniform(start: f64, length: f64, ideal: f64) -> Vec<f64> {
    let n = ((length / ideal).round_ties_even() as i64).max(1);
    (1..n).map(|i| start + i as f64 * length / n as f64).collect()
}

/// Cut boundaries inside one section; returns consecutive (start, end) pairs.
fn slots(
    music: &MusicAnalysis,
    section_start: f64,
    section_end: f64,
    beats_per_cut: i64,
    mode: &str,
    median_energy: f64,
) -> Vec<(f64, f64)> {
    let length = section_end - section_start;
    let beat_len = if music.tempo_bpm > 0.0 { 60.0 / music.tempo_bpm } else { 0.5 };
    let ideal = (beats_per_cut as f64 * beat_len).clamp(MIN_SLOT_S, MAX_SLOT_S);

    let inner = if mode == "cinematic"
        || (mode == "hybrid" && section_energy(music, section_start, section_end) < median_energy)
    {
        let inner = uniform(section_start, length, ideal);
        if inner.is_empty() {
            return vec![(section_start, section_end)];
        }
        inner
    } else {
        let inner: Vec<f64> = beats_between(music, section_start, section_end)
            .iter()
            .enumerate()
            .filter(|(i, _)| (*i as i64 + 1) % beats_per_cut == 0)
            .map(|(_, &b)| b)
            .filter(|&b| section_start + MIN_SLOT_S <= b && b <= section_end - MIN_SLOT_S)
            .collect();
        // too few beats in the section — fall back to uniform
        if inner.is_empty() { uniform(section_start, length, ideal) } else { inner }
    };
    let mut edges = vec![section_start];
    edges.extend(inner);
    edges.push(section_end);
    edges.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Best unused candidate that can actually fill the slot (no speed tricks).
///
/// `prefer_duration` (calm sections) ranks by clip length so calm music gets the longest, most
/// establishing shots; otherwise by highlight. Relaxation order: fresh + fresh-tags → fresh (any
/// tags) → reuse, and only then a too-short candidate trimmed to fit. `None` only when the pool
/// is empty.
fn pick_clip<'c>(
    candidates: &'c [Candidate],
    used: &HashSet<i64>,
    slot_len: f64,
    prev_tags: &BTreeSet<String>,
    prefer_duration: bool,
) -> Option<&'c Candidate> {
    let mut eligible: Vec<&Candidate> = candidates.iter().filter(|c| c.duration_s() >= slot_len).collect();
    if prefer_duration {
        eligible.sort_by(|a, b| {
            b.duration_s().total_cmp(&a.duration_s()).then(b.score().total_cmp(&a.score())).then(a.start_s.total_cmp(&b.start_s))
        });
    } else {
        eligible.sort_by(|a, b| by_rank(a, b));
    }
    let fresh: Vec<&Candidate> = eligible.iter().copied().filter(|c| !used.contains(&c.segment_id)).collect();
    let pick = |ranked: &[&'c Candidate], distinct: bool| -> Option<&'c Candidate> {
        if distinct
            && !prev_tags.is_empty()
            && let Some(c) = ranked.iter().find(|c| tag_overlap(&c.tags, prev_tags) <= TAG_OVERLAP_MAX)
        {
            return Some(c);
        }
        ranked.first().copied()
    };
    for (pool, distinct) in [(&fresh, true), (&fresh, false), (&eligible, true), (&eligible, false)] {
        if let Some(c) = pick(pool, distinct) {
            return Some(c);
        }
    }
    // last resort: the longest anything, trimmed to the slot
    candidates.iter().fold(None, |best: Option<&Candidate>, c| match best {
        Some(b) if b.duration_s() >= c.duration_s() => Some(b),
        _ => Some(c),
    })
}

struct SectionPlan {
    role: &'static str,
    start: f64,
    end: f64,
    slots: Vec<(f64, f64)>,
    beats_per_cut: i64,
    mood: String,
}

#[derive(Serialize)]
struct MoodContext<'a> {
    role: &'a str,
    section_start: f64,
    section_end: f64,
    measured_energy: f64,
}

#[derive(Serialize)]
struct ClipBrief {
    clip_id: i64,
    tags: [String; 0],
    slot_s: f64,
}

#[derive(Serialize)]
struct ReviewContext<'a> {
    role: &'a str,
    mood: &'a str,
    section_start: f64,
    section_end: f64,
    beats_per_cut: i64,
    clips: Vec<ClipBrief>,
}

/// Python's `x or 1.0` for an optional timeline position.
fn or_one(x: Option<f64>) -> f64 {
    x.filter(|&v| v != 0.0).unwrap_or(1.0)
}

/// Build (and persist) a music-aligned EDL from the scene catalog (Python defaults: mode
/// `hybrid`, style `cinematic`, name `music-cut`, no decisions).
#[allow(clippy::too_many_arguments)]
pub fn plan_music_video(
    conn: &Connection,
    settings: &Settings,
    music: &MusicAnalysis,
    objective: &str,
    mode: &str,
    style: &str,
    name: &str,
    decisions: Option<&DecisionClient>,
) -> Result<Edl> {
    if !["beat", "cinematic", "hybrid"].contains(&mode) {
        return Err(Error::new(format!("unknown mode {} (beat | cinematic | hybrid)", crate::py_repr(mode))));
    }
    let candidates = load_candidates(conn)?;
    if candidates.is_empty() {
        return Err(Error::new(NO_SEGMENTS));
    }

    let mut used: HashSet<i64> = HashSet::new();
    let mut items: Vec<EdlItem> = Vec::new();
    let mut timeline = 0.0;
    let median_energy = if music.sections.is_empty() {
        0.0
    } else {
        let mut e: Vec<f64> = music.sections.iter().map(|s| s.energy_mean).collect();
        e.sort_by(f64::total_cmp);
        e[e.len() / 2]
    };

    let mut plans: Vec<SectionPlan> = Vec::new();
    for (role, sec) in derive_structure(music)? {
        let mut k = beats_per_cut(style, role);
        let mut mood_label = "unmeasured".to_string();
        if let Some(decisions) = decisions {
            // d1 listens to the section and classifies its mood. Slow sections get slower,
            // driving sections get faster; clip preference follows (calm → longer shots).
            // Best-effort: an audio decode or server failure keeps the measured-pacing plan.
            let fallback = if sec.energy_mean >= median_energy { "energetic" } else { "calm" };
            let context = py_json_dumps(
                &MoodContext { role, section_start: sec.start, section_end: sec.end, measured_energy: sec.energy_mean },
                false,
            );
            let mood = section_audio_b64(settings, Path::new(&music.path), sec.start, sec.end, 28.0, 16000, music.waveform.as_deref())
                .map_err(|e| e.to_string())
                .and_then(|audio| decisions.decide_music_mood(&context, &audio, fallback).map_err(|e| e.to_string()));
            match mood {
                Ok(mood) => {
                    if mood.mood == "energetic" || mood.mood == "driving" {
                        k = (k / 2).max(2);
                    } else if mood.mood == "calm" {
                        k = (k * 2).min(16);
                    }
                    mood_label = mood.mood;
                }
                Err(e) => eprintln!("warning: Mood enrichment skipped for {role} section: {e}"),
            }
        }
        plans.push(SectionPlan {
            role,
            start: sec.start,
            end: sec.end,
            slots: slots(music, sec.start, sec.end, k, mode, median_energy),
            beats_per_cut: k,
            mood: mood_label,
        });
    }

    for plan in &plans {
        let mut prev_tags: BTreeSet<String> = BTreeSet::new();
        let prefer_duration = plan.mood == "calm";
        let section_first = items.len(); // this section's items are items[section_first..]
        for &(slot_start, slot_end) in &plan.slots {
            let Some(clip) = pick_clip(&candidates, &used, slot_end - slot_start, &prev_tags, prefer_duration) else {
                continue;
            };
            used.insert(clip.segment_id);
            let src_start = clip.start_s;
            let src_end = (clip.start_s + slot_end - slot_start).min(clip.end_s);
            let slot_len = src_end - src_start; // a trimmed last resort may be shorter
            // first beat within half a beat of the timeline (beats ascending)
            let half = 60.0 / music.tempo_bpm / 2.0 + 1e-6;
            let i = music.beats.partition_point(|&b| b < timeline);
            let beat_idx = [i.checked_sub(1), Some(i)]
                .into_iter()
                .flatten()
                .find(|&j| j < music.beats.len() && (music.beats[j] - timeline).abs() <= half);
            items.push(EdlItem {
                timeline_start: Some(py_round(timeline, 3)),
                timeline_end: Some(py_round(timeline + slot_len, 3)),
                beat_ref: beat_idx.map(|j| format!("beat {}", j + 1)),
                audio: "music".into(),
                ..EdlItem::new(clip.segment_id, clip.asset_id.clone(), py_round(src_start, 3), py_round(src_end, 3))
            });
            prev_tags.clone_from(&clip.tags);
            timeline += slot_len;
        }

        let section_len = items.len() - section_first;
        let Some(decisions) = decisions.filter(|_| section_len > 0) else { continue };
        let context = ReviewContext {
            role: plan.role,
            mood: &plan.mood,
            section_start: plan.start,
            section_end: plan.end,
            beats_per_cut: plan.beats_per_cut,
            // Exactly the items this section produced — plan.start is a music-track position and
            // must not be compared with the items' output-timeline positions.
            clips: items[section_first..]
                .iter()
                .map(|i| ClipBrief {
                    clip_id: i.clip_id,
                    tags: [],
                    slot_s: py_round(i.timeline_end.unwrap_or(0.0) - i.timeline_start.unwrap_or(0.0), 2),
                })
                .collect(),
        };
        let review = decisions.decide_sequence_review(&py_json_dumps(&context, false))?;
        if review.action == "replace_clip" && section_len >= 2 {
            // swap the section's middle item for the best unused candidate
            let mid = section_first + (section_len / 2).max(1);
            let old = items[mid].clone();
            let mut taken = used.clone();
            taken.insert(old.clip_id);
            let slot = or_one(old.timeline_end) - or_one(old.timeline_start);
            if let Some(rep) = pick_clip(&candidates, &taken, slot, &BTreeSet::new(), false)
                && rep.segment_id != old.clip_id
            {
                used.remove(&old.clip_id);
                used.insert(rep.segment_id);
                items[mid] = EdlItem {
                    timeline_start: old.timeline_start,
                    timeline_end: old.timeline_end,
                    beat_ref: old.beat_ref.clone(),
                    audio: "music".into(),
                    note: "replaced by decision layer".into(),
                    ..EdlItem::new(rep.segment_id, rep.asset_id.clone(), rep.start_s, rep.start_s + old.span())
                };
            }
        }
    }

    let mut board = Edl {
        name: name.into(),
        objective: objective.into(),
        style: style.into(),
        target_duration_s: py_round(music.duration_s, 3),
        items,
        music_path: Some(music.path.clone()),
        mode: Some(mode.into()),
        ..Edl::default()
    };
    edl::save(conn, &mut board)?;
    Ok(board)
}
