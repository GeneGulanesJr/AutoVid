//! Refinement stage — hierarchical temporal scene segmentation, phases 2–5.
//!
//! Phase 1 (coarse fixed-time windows, one VLM description each) lives in [`crate::analyze`].
//! This stage turns that window stream into a scene catalog:
//!
//! - **Phase 2 — continuity**: the decision layer judges every adjacent window pair
//!   (descriptions plus end-of-left/start-of-right frames) → merge, split, or verify.
//! - **Phase 3 — refinement**: `needs_verification` pairs with a nearby scene-change detection
//!   cut get frame-level boundary verification around that cut; a confirmed cut both splits the
//!   pair and refines the shared edge to the cut timestamp.
//! - **Phase 4 — merging**: adjacent windows judged the same continuous scene merge into one
//!   logical scene, written to `scenes` (`source='vlm-merge'`, with real spans).
//! - **Phase 5 — catalog**: every logical scene reaching the highlight threshold becomes a
//!   candidate segment; segment acceptance and clip extraction follow.
//!
//! All timestamps remain on the original source timeline.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use autovid_core::config::Settings;
use autovid_core::edl::round3;
use autovid_core::{Error, Result, db};
use autovid_llm::{DecisionClient, py_json_dumps};
use autovid_media::clips::{clip_filename, extract_clip};
use autovid_media::frames::frame_at;
use autovid_media::ingest::get_asset;
use autovid_media::kinds::classify;
use autovid_media::media::{DEFAULT_MAX_WIDTH, DEFAULT_QUALITY};
use rusqlite::{Connection, params};
use serde::Serialize;
use serde_json::Value;

use crate::{fail_stage, py_str, truthy};

pub const SHIFT_STEP_S: f64 = 0.25;
/// Frame offset on each side of a candidate cut.
pub const BOUNDARY_CONTEXT_S: f64 = 0.3;
/// A detector cut within this of a shared window edge is "near".
pub const REFINE_WINDOW_S: f64 = 1.5;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RefineResult {
    pub asset_id: String,
    pub windows: usize,
    pub scenes: usize,
    pub boundaries_verified: usize,
    pub boundaries_refined: usize,
    pub segments_accepted: usize,
    pub segments_flagged: usize,
    pub segments_rejected: usize,
    pub clips_extracted: usize,
    pub notes: Vec<String>,
}

/// One temporal-map window with its parsed `response_json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub start: f64,
    pub end: f64,
    pub data: Value,
}

/// A logical scene: merged windows with aggregated description, tags and highlight (max).
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub start: f64,
    pub end: f64,
    pub description: String,
    pub extra_windows: usize,
    pub tags: Vec<String>,
    pub highlight: f64,
    pub windows: Vec<Window>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SegmentStats {
    pub windows: usize,
    pub verified: usize,
    pub refined: usize,
}

fn b64(path: &str) -> Result<String> {
    autovid_media::media::b64_jpeg(Path::new(path), DEFAULT_MAX_WIDTH, DEFAULT_QUALITY)
}

/// Python's `list(dict.fromkeys(xs))` for floats.
fn unique(xs: [f64; 2]) -> Vec<f64> {
    if xs[0] == xs[1] { vec![xs[0]] } else { xs.to_vec() }
}

/// `(before_b64, after_b64)` around a candidate cut.
///
/// `nearby_frame(t)` serves a probe from an already-extracted grid/dense frame within ~±0.3 s
/// instead of spawning one ffmpeg process per probe frame.
fn boundary_frames(
    settings: &Settings,
    asset_id: &str,
    source: &Path,
    ts: f64,
    duration_s: f64,
    nearby_frame: impl Fn(f64) -> Option<String>,
) -> Result<(Vec<String>, Vec<String>)> {
    let before_ts = [(ts - BOUNDARY_CONTEXT_S).max(0.0), (ts - BOUNDARY_CONTEXT_S / 2.0).max(0.0)];
    let after_ts = [(ts + BOUNDARY_CONTEXT_S / 2.0).min(duration_s - 0.05), (ts + BOUNDARY_CONTEXT_S).min(duration_s - 0.05)];
    let frame_dir = settings.assets_dir().join(asset_id).join("probe");
    let mut sides = (Vec::new(), Vec::new());
    for (tag, times) in [("b", before_ts), ("a", after_ts)] {
        let out = if tag == "b" { &mut sides.0 } else { &mut sides.1 };
        for t in unique(times) {
            let path = match nearby_frame(t) {
                Some(p) => p,
                None => frame_at(settings, source, t, &frame_dir.join(format!("{tag}_{ts:.3}_{t:.3}.jpg")), Some(512))?.1.to_string_lossy().into_owned(),
            };
            out.push(b64(&path)?);
        }
    }
    Ok(sides)
}

/// Temporal-map windows with parsed VLM data, in time order.
pub fn analysis_windows(conn: &Connection, asset_id: &str) -> Result<Vec<Window>> {
    let mut stmt = conn.prepare("SELECT window_start, window_end, response_json FROM analyses WHERE asset_id = ?1 ORDER BY window_start")?;
    let rows = stmt.query_map([asset_id], |r| Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?, r.get::<_, String>(2)?)))?;
    let mut wins = Vec::new();
    for row in rows {
        let (start, end, json) = row?;
        wins.push(Window { start, end, data: serde_json::from_str(&json)? });
    }
    Ok(wins)
}

/// Up to `count` evidence frames (base64) spanning `[start, end)`.
fn scene_evidence(conn: &Connection, asset_id: &str, start: f64, end: f64, count: usize) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(
        "SELECT ts, path FROM frames WHERE asset_id = ?1 AND kind IN ('grid', 'dense') AND ts >= ?2 AND ts < ?3 ORDER BY ts",
    )?;
    let paths: Vec<String> = stmt.query_map(params![asset_id, start, end], |r| r.get(1))?.collect::<rusqlite::Result<_>>()?;
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let step = (paths.len() / count).max(1);
    paths.iter().step_by(step).take(count).map(|p| b64(p)).collect()
}

#[derive(Serialize)]
struct WindowSummary<'a> {
    description: String,
    activity: &'a Value,
    environment: &'a Value,
    tags: &'a Value,
}

fn summarize(w: &Window) -> WindowSummary<'_> {
    static NULL: Value = Value::Null;
    static EMPTY: Value = Value::Array(Vec::new());
    let d = &w.data;
    let description = d.get("description").filter(|v| truthy(Some(v))).map_or(String::new(), py_str);
    WindowSummary {
        description: description.chars().take(200).collect(),
        activity: d.get("activity").unwrap_or(&NULL),
        environment: d.get("environment").unwrap_or(&NULL),
        tags: d.get("objects").unwrap_or(&EMPTY),
    }
}

#[derive(Serialize)]
struct ContinuityContext<'a> {
    boundary_ts: f64,
    left_window: WindowSummary<'a>,
    right_window: WindowSummary<'a>,
    detector_cut_near_boundary: bool,
}

#[derive(Serialize)]
struct BoundaryContext {
    candidate_ts: f64,
    detector: &'static str,
    between_windows: bool,
}

/// Phases 2–4: continuity → refinement → merging. Returns the logical scenes (also written to
/// `scenes` with `source='vlm-merge'`).
pub fn segment_scenes(
    conn: &Connection,
    settings: &Settings,
    asset_id: &str,
    source: &Path,
    duration_s: f64,
    decisions: &DecisionClient,
) -> Result<(Vec<Scene>, SegmentStats)> {
    let wins = analysis_windows(conn, asset_id)?;
    let mut stats = SegmentStats { windows: wins.len(), ..SegmentStats::default() };
    if wins.is_empty() {
        return Ok((Vec::new(), stats));
    }

    // One pass over the asset's frames (sorted by ts); the continuity loop bisects this instead
    // of issuing two SQL lookups per window pair. Equal timestamps keep the last path (a dict).
    let mut frame_ts: Vec<f64> = Vec::new();
    let mut frame_path: HashMap<u64, String> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT ts, path FROM frames WHERE asset_id = ?1 AND kind IN ('grid', 'dense') ORDER BY ts")?;
        for row in stmt.query_map([asset_id], |r| Ok((r.get::<_, f64>(0)?, r.get::<_, String>(1)?)))? {
            let (ts, path) = row?;
            frame_ts.push(ts);
            frame_path.insert(ts.to_bits(), path);
        }
    }
    let path_at = |i: usize| frame_path[&frame_ts[i].to_bits()].clone();
    let bisect = |t: f64| frame_ts.partition_point(|x| *x < t);
    let frame_before = |t: f64| Some(bisect(t)).filter(|i| *i > 0).map(|i| path_at(i - 1));
    let frame_at_or_after = |t: f64| Some(bisect(t)).filter(|i| *i < frame_ts.len()).map(path_at);
    // Closest extracted frame within BOUNDARY_CONTEXT_S of t (boundary probes).
    let nearest_frame = |t: f64| {
        let i = bisect(t);
        let mut best: Option<usize> = None;
        for j in [i.checked_sub(1), Some(i)].into_iter().flatten() {
            if j < frame_ts.len() && (frame_ts[j] - t).abs() <= BOUNDARY_CONTEXT_S && best.is_none_or(|b| (frame_ts[j] - t).abs() < (frame_ts[b] - t).abs()) {
                best = Some(j);
            }
        }
        best.map(path_at)
    };

    let mut cuts: Vec<f64> = {
        let mut stmt = conn.prepare("SELECT start_s FROM scenes WHERE asset_id = ?1 AND source LIKE 'scdet%'")?;
        stmt.query_map([asset_id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
    };
    cuts.sort_by(f64::total_cmp);
    let near_cut = |boundary: f64| -> (bool, Option<f64>) {
        if cuts.is_empty() {
            return (false, None);
        }
        let i = cuts.partition_point(|c| *c < boundary);
        let candidates = &cuts[i.saturating_sub(1)..(i + 1).min(cuts.len())];
        let mut nearest = candidates[0];
        for c in &candidates[1..] {
            if (boundary - c).abs() < (boundary - nearest).abs() {
                nearest = *c;
            }
        }
        ((boundary - nearest).abs() <= REFINE_WINDOW_S, Some(nearest))
    };

    let mut groups: Vec<Vec<&Window>> = vec![vec![&wins[0]]];
    let mut refined_edges: Vec<(f64, f64)> = Vec::new(); // window boundary → refined cut ts
    for pair in wins.windows(2) {
        let (left, right) = (&pair[0], &pair[1]);
        let boundary = right.start;
        let (is_near, cut_ts) = near_cut(boundary);
        let context = py_json_dumps(
            &ContinuityContext {
                boundary_ts: boundary,
                left_window: summarize(left),
                right_window: summarize(right),
                detector_cut_near_boundary: is_near,
            },
            false,
        );
        // shortcut: no frames → an empty image list (Python sent None); DecisionClient takes a slice.
        let images = match (frame_before(left.end), frame_at_or_after(right.start)) {
            (Some(l), Some(r)) => vec![b64(&l)?, b64(&r)?],
            _ => Vec::new(),
        };
        let verdict = decisions.decide_continuity(asset_id, &context, &images, is_near)?;
        match verdict.relation.as_str() {
            "same_scene" => {
                groups.last_mut().expect("one group").push(right);
                continue;
            }
            "different_scene" => {
                groups.push(vec![right]);
                continue;
            }
            _ => {}
        }

        // needs_verification → phase 3: inspect around the boundary / nearby cut
        stats.verified += 1;
        if let (true, Some(cut_ts)) = (is_near, cut_ts) {
            let (before, after) = boundary_frames(settings, asset_id, source, cut_ts, duration_s, nearest_frame)?;
            let ctx = py_json_dumps(&BoundaryContext { candidate_ts: round3(cut_ts), detector: "ffmpeg scdet", between_windows: true }, false);
            let bv = decisions.decide_boundary(asset_id, &ctx, &before, &after)?;
            if bv.verdict == "boundary" || bv.verdict == "shift" {
                let delta = match bv.position_hint.as_str() {
                    "after" => SHIFT_STEP_S,
                    "before" => -SHIFT_STEP_S,
                    _ => 0.0,
                };
                let refined = (cut_ts + delta).max(0.05).min(duration_s - 0.05);
                refined_edges.push((boundary, round3(refined)));
                groups.push(vec![right]);
                stats.refined += 1;
            } else {
                // not_boundary → the scene continues across this edge
                groups.last_mut().expect("one group").push(right);
            }
        } else if verdict.change_level >= 2 {
            // no detector evidence, but the descriptions clearly changed
            groups.push(vec![right]);
        } else {
            groups.last_mut().expect("one group").push(right);
        }
    }

    // Phase 4 — materialize logical scenes with refined edges where verified.
    let refined_at = |edge: f64| refined_edges.iter().find(|(b, _)| *b == edge).map(|(_, r)| *r);
    let mut scenes = Vec::with_capacity(groups.len());
    for (gi, group) in groups.iter().enumerate() {
        let (first, last) = (group[0], group[group.len() - 1]);
        let mut start = first.start;
        let mut end = last.end;
        if gi > 0
            && let Some(r) = refined_at(first.start)
        {
            start = r;
        }
        if gi < groups.len() - 1
            && let Some(r) = refined_at(last.end)
        {
            end = r;
        }
        let descriptions: Vec<String> = group
            .iter()
            .filter(|w| truthy(w.data.get("description")) && !truthy(w.data.get("error")))
            .map(|w| py_str(&w.data["description"]))
            .collect();
        let mut tags: Vec<String> = Vec::new();
        for w in group {
            for o in w.data.get("objects").and_then(Value::as_array).into_iter().flatten() {
                let t = py_str(o).trim().to_lowercase();
                if !t.is_empty() && !tags.contains(&t) {
                    tags.push(t);
                }
            }
        }
        let highlight = group
            .iter()
            .filter(|w| !truthy(w.data.get("error")))
            .map(|w| w.data.get("highlight_score").and_then(Value::as_f64).unwrap_or(0.0))
            .fold(None, |m: Option<f64>, h| Some(m.map_or(h, |m| m.max(h))))
            .unwrap_or(0.0);
        scenes.push(Scene {
            start: round3(start),
            end: round3(end),
            description: descriptions.first().cloned().unwrap_or_default(),
            extra_windows: descriptions.len().saturating_sub(1),
            tags,
            highlight,
            windows: group.iter().map(|w| (*w).clone()).collect(),
        });
    }

    conn.execute("DELETE FROM scenes WHERE asset_id = ?1 AND source = 'vlm-merge'", [asset_id])?;
    for s in &scenes {
        conn.execute(
            "INSERT INTO scenes (asset_id, start_s, end_s, score, source) VALUES (?1, ?2, ?3, ?4, 'vlm-merge')",
            params![asset_id, s.start, s.end, s.highlight],
        )?;
    }
    Ok((scenes, stats))
}

#[derive(Serialize)]
struct SceneSummary<'a> {
    description: &'a str,
    tags: &'a [String],
    duration_s: f64,
    window_count: usize,
}

#[derive(Serialize)]
struct Quality {
    quality_level: i64,
}

/// Counts of [`catalog_scenes`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Catalogued {
    pub segment_ids: Vec<i64>,
    pub accepted: usize,
    pub flagged: usize,
    pub rejected: usize,
}

/// Phase 5 — one candidate segment per highlight scene.
pub fn catalog_scenes(
    conn: &Connection,
    settings: &Settings,
    asset_id: &str,
    scenes: &[Scene],
    decisions: &DecisionClient,
    ignore_highlight: bool,
) -> Result<Catalogued> {
    let mut out = Catalogued::default();
    for scene in scenes {
        let (start, end) = (scene.start, scene.end);
        let duration = end - start;
        let mut description = scene.description.clone();
        if scene.extra_windows > 0 {
            let _ = write!(description, " (+{} more windows, same scene)", scene.extra_windows);
        }
        if scene.windows.iter().all(|w| truthy(w.data.get("error"))) {
            // Cold start (VLM unavailable/absent): the scene still becomes a review-queue entry
            // so a human can rescue it.
            conn.execute(
                "INSERT INTO segments (asset_id, start_s, end_s, description, verdict, review_status)
                 VALUES (?1, ?2, ?3, ?4, 'needs_evidence', 'pending')",
                params![asset_id, start, end, "(unanalyzed scene — VLM unavailable; review manually)"],
            )?;
            out.segment_ids.push(conn.last_insert_rowid());
            out.flagged += 1;
            continue;
        }
        // Scenes below this VLM highlight score never become candidate clips
        // (Settings::highlight_threshold; lower it for sparse/abstract footage).
        if scene.highlight < settings.highlight_threshold && !ignore_highlight {
            continue;
        }
        let summary = py_json_dumps(
            &SceneSummary { description: &description, tags: &scene.tags, duration_s: round3(duration), window_count: scene.windows.len() },
            false,
        );
        let evidence = scene_evidence(conn, asset_id, start, end, 4)?;
        if evidence.is_empty() {
            continue;
        }
        let verdict = decisions.decide_segment(asset_id, &summary, &evidence, Some(duration), 0.5)?;
        let review = match verdict.verdict.as_str() {
            "needs_evidence" | "flag_review" => "pending",
            "reject" => "rejected",
            _ => "auto",
        };
        conn.execute(
            "INSERT INTO segments (asset_id, start_s, end_s, description,
                                   highlight_score, verdict, decision_confidence,
                                   review_status, quality_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                asset_id,
                start,
                end,
                description,
                scene.highlight,
                verdict.verdict,
                verdict.confidence,
                review,
                py_json_dumps(&Quality { quality_level: verdict.quality_level }, false)
            ],
        )?;
        out.segment_ids.push(conn.last_insert_rowid());
        match verdict.verdict.as_str() {
            "accept" => out.accepted += 1,
            "reject" => out.rejected += 1,
            _ => out.flagged += 1,
        }
    }
    Ok(out)
}

/// Extract clips for accepted and human-approved segments; provenance kept.
pub fn extract_accepted(conn: &Connection, settings: &Settings, asset_id: &str, source: &Path) -> Result<usize> {
    let rows: Vec<(i64, f64, f64)> = {
        let mut stmt = conn.prepare(
            "SELECT id, start_s, end_s FROM segments
             WHERE asset_id = ?1 AND clip_path IS NULL AND (verdict = 'accept' OR review_status = 'approved')",
        )?;
        stmt.query_map([asset_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?
    };
    let clips_dir = settings.assets_dir().join(asset_id).join("clips");
    for (id, start, end) in &rows {
        let out = clips_dir.join(clip_filename(asset_id, *start, *end));
        extract_clip(settings, source, &out, *start, *end)?;
        conn.execute("UPDATE segments SET clip_path = ?1 WHERE id = ?2", params![out.to_string_lossy(), id])?;
    }
    Ok(rows.len())
}

/// Full cut stage for one analyzed asset: phases 2–5 + extraction.
pub fn cut_asset(conn: &Connection, settings: &Settings, asset_id: &str, decisions: &DecisionClient) -> Result<RefineResult> {
    let asset = get_asset(conn, asset_id)?.ok_or_else(|| Error::new(format!("Unknown asset {asset_id}")))?;
    db::job_start(conn, asset_id, "cut")?;
    let run = || -> Result<RefineResult> {
        let source = Path::new(&asset.path);
        if !source.exists() {
            return Err(Error::new(format!("Source file missing: {}", source.display())));
        }
        let (scenes, stats) = segment_scenes(conn, settings, asset_id, source, asset.duration_s, decisions)?;
        // Talking footage scores low visually but its value is in what is said: don't gate it on looks.
        let speech = classify(conn)?.get(asset_id).is_some_and(|k| k.contains("speech"));
        let catalogued = catalog_scenes(conn, settings, asset_id, &scenes, decisions, speech)?;
        let clips_extracted = extract_accepted(conn, settings, asset_id, source)?;
        conn.execute("UPDATE assets SET status = 'cut', updated_at = datetime('now') WHERE id = ?1", [asset_id])?;
        db::job_finish(conn, asset_id, "cut", None)?;
        Ok(RefineResult {
            asset_id: asset_id.to_string(),
            windows: stats.windows,
            scenes: scenes.len(),
            boundaries_verified: stats.verified,
            boundaries_refined: stats.refined,
            segments_accepted: catalogued.accepted,
            segments_flagged: catalogued.flagged,
            segments_rejected: catalogued.rejected,
            clips_extracted,
            notes: Vec::new(),
        })
    };
    run().or_else(|e| {
        fail_stage(conn, asset_id, "cut", &e)?;
        Err(e)
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use autovid_llm::WindowAnalysis;
    use serde_json::json;

    use super::*;
    use crate::analyze::analyze_asset;
    use crate::testutil::*;

    fn continuity(relation: &str, change_level: i64) -> Value {
        json!({"relation": relation, "shared_subjects": 0.5, "change_level": change_level,
               "change_text": "", "confidence": 0.9, "model": "test"})
    }

    fn boundary(verdict: &str, hint: &str) -> Value {
        json!({"verdict": verdict, "position_hint": hint,
               "cut_probability": if verdict == "boundary" { 0.9 } else { 0.4 }, "confidence": 0.9, "model": "test"})
    }

    fn segment(verdict: &str, confidence: f64, quality_level: i64) -> Value {
        json!({"verdict": verdict, "is_highlight": 0.9, "self_contained": 0.9, "quality_level": quality_level,
               "quality_text": "", "confidence": confidence, "model": "test"})
    }

    /// Analyzed 3-scene clip (9 s, cuts at 3 s and 6 s) in 3 coarse windows.
    fn analyzed(scenes: usize, highlight: f64, description: &'static str) -> Sampled {
        let t = Sampled::new(scenes);
        let vlm = FakeVlm::new(move |_, _, _| Ok(WindowAnalysis { objects: Vec::new(), ..analysis(description, highlight, 0.1) }));
        analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &heuristic(&t.conn)).unwrap();
        t
    }



    fn spans(conn: &Connection) -> Vec<(f64, f64)> {
        query(conn, "SELECT start_s, end_s FROM scenes WHERE source = 'vlm-merge' ORDER BY start_s", |r| Ok((r.get(0)?, r.get(1)?)))
    }

    #[test]
    fn same_scene_continuity_merges_into_one_scene() {
        let t = analyzed(3, 0.8, "synthetic scene");
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_continuity" => Some(continuity("same_scene", 0)),
            "decision_video_segment" => Some(segment("accept", 0.9, 2)),
            _ => None,
        });
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!((result.windows, result.scenes), (3, 1));
        assert_eq!(spans(&t.conn), vec![(0.0, 9.0)]);
        let description: String = t.conn.query_row("SELECT description FROM segments", [], |r| r.get(0)).unwrap();
        assert!(description.contains("(+2 more windows, same scene)"), "{description}");
        assert_eq!(result.clips_extracted, 1);
    }

    #[test]
    fn different_scene_continuity_splits() {
        let t = analyzed(3, 0.8, "synthetic scene");
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_continuity" => Some(continuity("different_scene", 0)),
            "decision_video_segment" => Some(segment("accept", 0.9, 2)),
            _ => None,
        });
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!((result.scenes, result.segments_accepted), (3, 3));
        assert_eq!(spans(&t.conn), vec![(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]);
    }

    #[test]
    fn needs_verification_with_near_cut_confirms_and_refines() {
        let t = analyzed(3, 0.8, "synthetic scene");
        // boundary verification CONFIRMS the first cut and SHIFTS the second
        let calls: RefCell<Vec<f64>> = RefCell::default();
        let decisions = with_tools(&t.conn, |name, args| match name {
            "decision_video_continuity" => Some(continuity("needs_verification", 0)),
            "decision_video_boundary" => {
                let ctx: Value = serde_json::from_str(args["context"].as_str().unwrap()).unwrap();
                calls.borrow_mut().push(ctx["candidate_ts"].as_f64().unwrap());
                assert_eq!(args["before"].as_array().unwrap().len(), 2);
                Some(if calls.borrow().len() == 1 { boundary("boundary", "at") } else { boundary("shift", "after") })
            }
            "decision_video_segment" => Some(segment("accept", 0.9, 2)),
            _ => None,
        });
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!((result.boundaries_verified, result.boundaries_refined), (2, 2));
        let seen = calls.borrow().clone();
        assert!(seen.len() == 2 && (seen[0] - 3.0).abs() < 0.1 && (seen[1] - 6.0).abs() < 0.1, "{seen:?}");
        // edges refined to the verified cut positions (3.0 stays, 6.0 shifts later)
        let c2 = round3(seen[1] + SHIFT_STEP_S);
        assert_eq!(spans(&t.conn), vec![(0.0, round3(seen[0])), (round3(seen[0]), c2), (c2, 9.0)]);
    }

    #[test]
    fn needs_verification_not_boundary_merges() {
        let t = analyzed(3, 0.8, "synthetic scene");
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_continuity" => Some(continuity("needs_verification", 0)),
            "decision_video_boundary" => Some(boundary("not_boundary", "at")),
            _ => None,
        });
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!(result.boundaries_verified, 2);
        assert_eq!(result.scenes, 1); // both boundaries refuted → one merged scene
    }

    #[test]
    fn verification_without_near_cut_uses_description_change() {
        let t = analyzed(3, 0.8, "synthetic scene");
        // suppress the detector hints: no scdet rows → nothing is "near"
        t.conn.execute("DELETE FROM scenes WHERE source LIKE 'scdet%'", []).unwrap();
        let n = RefCell::new(0);
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_continuity" => {
                *n.borrow_mut() += 1;
                // clear description change → split; subtle change → merge
                Some(continuity("needs_verification", if *n.borrow() == 1 { 3 } else { 0 }))
            }
            "decision_video_boundary" => panic!("boundary verification requires a nearby detector cut"),
            "decision_video_segment" => Some(segment("accept", 0.9, 2)),
            _ => None,
        });
        assert_eq!(cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap().scenes, 2);
    }

    #[test]
    fn cut_accepts_highlights_and_extracts_clips() {
        let t = analyzed(3, 0.8, "synthetic scene");
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_continuity" => Some(continuity("different_scene", 0)),
            "decision_video_segment" => Some(segment("accept", 0.9, 2)),
            _ => None,
        });
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!((result.segments_accepted, result.clips_extracted), (3, 3));
        let clips: Vec<(String, f64, f64)> =
            query(&t.conn, "SELECT clip_path, start_s, end_s FROM segments WHERE verdict = 'accept'", |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)));
        assert_eq!(clips.len(), 3);
        for (path, start, end) in &clips {
            let info = autovid_media::probe::probe(&t.coarse, Path::new(path)).unwrap();
            assert!((info.duration_s - (end - start)).abs() < 0.5, "{path}: {}", info.duration_s);
            assert!(path.ends_with(&clip_filename(&t.asset_id, *start, *end)));
        }
        assert_eq!(status(&t.conn, &t.asset_id), "cut");
        assert!(db::job_done(&t.conn, &t.asset_id, "cut").unwrap());
    }

    #[test]
    fn cut_reject_and_flag_go_to_review() {
        let t = analyzed(3, 0.8, "synthetic scene");
        let verdicts = RefCell::new(vec![segment("flag_review", 0.5, 2), segment("needs_evidence", 0.4, 1), segment("reject", 0.8, 0)]);
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_continuity" => Some(continuity("different_scene", 0)),
            "decision_video_segment" => verdicts.borrow_mut().pop(),
            _ => None,
        });
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!((result.segments_rejected, result.segments_flagged, result.clips_extracted), (1, 2, 0));
        let rows: Vec<(String, String)> = query(&t.conn, "SELECT verdict, review_status FROM segments ORDER BY start_s", |r| Ok((r.get(0)?, r.get(1)?)));
        assert_eq!(rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(), ["reject", "needs_evidence", "flag_review"]);
        assert_eq!(rows.iter().map(|r| r.1.as_str()).collect::<Vec<_>>(), ["rejected", "pending", "pending"]);
    }

    #[test]
    fn low_highlights_are_not_proposed() {
        let t = analyzed(2, 0.1, "dead time");
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &heuristic(&t.conn)).unwrap();
        assert_eq!(result.segments_accepted, 0);
        let n: i64 = t.conn.query_row("SELECT COUNT(*) FROM segments", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn cold_start_without_vlm_rescues_via_review() {
        let t = Sampled::new(2);
        let decisions = heuristic(&t.conn);
        let vlm = autovid_llm::VlmClient::new(t.coarse.clone()); // no key
        analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        let result = cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        assert_eq!(result.segments_flagged, 2); // two unanalyzed scenes awaiting review
        let segs: Vec<(i64, String, String)> =
            query(&t.conn, "SELECT id, review_status, description FROM segments ORDER BY start_s", |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)));
        assert!(segs.iter().all(|s| s.1 == "pending" && s.2 == "(unanalyzed scene — VLM unavailable; review manually)"));

        // approval → extraction picks them up (the render half of the Python test is another crate's)
        t.conn.execute("UPDATE segments SET review_status = 'approved'", []).unwrap();
        let source = autovid_media::ingest::get_asset(&t.conn, &t.asset_id).unwrap().unwrap().path;
        assert_eq!(extract_accepted(&t.conn, &t.coarse, &t.asset_id, Path::new(&source)).unwrap(), 2);
        assert_eq!(extract_accepted(&t.conn, &t.coarse, &t.asset_id, Path::new(&source)).unwrap(), 0); // already extracted
    }

    #[test]
    fn speech_driven_assets_skip_the_visual_highlight_gate() {
        // Talking footage scores low visually; its low-highlight scenes must still reach the decision layer.
        let t = Sampled::new(2);
        let decisions = with_tools(&t.conn, |name, _| (name == "decision_video_segment").then(|| segment("accept", 0.8, 2)));
        let scene = Scene {
            start: 0.0,
            end: 5.0,
            description: "two friends chatting".into(),
            extra_windows: 0,
            tags: Vec::new(),
            highlight: 0.1,
            windows: vec![Window { start: 0.0, end: 5.0, data: json!({}) }],
        };
        let count = || -> i64 { t.conn.query_row("SELECT COUNT(*) FROM segments", [], |r| r.get(0)).unwrap() };
        catalog_scenes(&t.conn, &t.settings, &t.asset_id, std::slice::from_ref(&scene), &decisions, false).unwrap();
        assert_eq!(count(), 0); // dropped by the gate
        catalog_scenes(&t.conn, &t.settings, &t.asset_id, &[scene], &decisions, true).unwrap();
        assert_eq!(count(), 1); // kept for speech assets
    }

    #[test]
    fn missing_source_fails_the_stage() {
        let t = analyzed(2, 0.8, "synthetic scene");
        t.conn.execute("UPDATE assets SET path = 'C:/nope/gone.mp4'", []).unwrap();
        let err = cut_asset(&t.conn, &t.coarse, &t.asset_id, &heuristic(&t.conn)).unwrap_err().0;
        assert!(err.starts_with("Source file missing"), "{err}");
        let error: String = t.conn.query_row("SELECT error FROM assets", [], |r| r.get(0)).unwrap();
        assert!(error.starts_with("cut: Source file missing"));
        assert_eq!(status(&t.conn, &t.asset_id), "error");
    }
}
