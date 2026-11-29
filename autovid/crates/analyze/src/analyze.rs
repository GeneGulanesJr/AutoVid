//! Analysis stage: windows → d1 region decisions → VLM descriptions.
//!
//! The temporal map of an asset is its set of `analyses` rows: per window, what the cloud VLM
//! understood, how confident it was, and whether the decision layer flagged it for review.
//!
//! Adaptive sampling happens here: each window's stats go to the decision layer
//! (`decision_video_region`); `densify` extracts extra frames at a tighter interval and
//! `inspect_more` adds two frames around the highest-motion spot before the (single) VLM call,
//! so expensive cloud calls see exactly the frames the cheap local model asked for.

use std::path::Path;

use autovid_core::config::Settings;
use autovid_core::edl::round3;
use autovid_core::{Error, Result, db};
use autovid_llm::decisions::RegionStats;
use autovid_llm::vlm::Usage;
use autovid_llm::{DecisionClient, VlmClient, WindowAnalysis, py_json_dumps};
use autovid_media::frames::{PeriodicFrames, extract_periodic_frames, frame_at};
use autovid_media::ingest::get_asset;
use autovid_media::media::{DEFAULT_MAX_WIDTH, DEFAULT_QUALITY, b64_jpeg};
use rusqlite::{Connection, params};
use serde::Serialize;

use crate::fail_stage;

pub const MAX_FRAMES_PER_CALL: usize = 10;

/// What the analysis stage needs from a VLM: [`VlmClient`] in production, fakes and the
/// benchmark's frame counter otherwise. Every `describe_window` error is "VLM unavailable".
pub trait Vlm {
    fn configured(&self) -> bool;
    /// `frames` is `[(ts, b64_jpeg), …]` in order.
    fn describe_window(&self, frames: &[(f64, String)], previous_description: Option<&str>, window_hint: &str) -> Result<WindowAnalysis>;
    /// Token usage since the last call, clearing it.
    fn take_usage(&self) -> Vec<Usage>;
}

impl Vlm for VlmClient {
    fn configured(&self) -> bool {
        VlmClient::configured(self)
    }

    fn describe_window(&self, frames: &[(f64, String)], previous_description: Option<&str>, window_hint: &str) -> Result<WindowAnalysis> {
        VlmClient::describe_window(self, frames, previous_description, window_hint)
    }

    fn take_usage(&self) -> Vec<Usage> {
        VlmClient::take_usage(self)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnalyzeResult {
    pub asset_id: String,
    pub windows: usize,
    pub dense_frames: usize,
    pub flagged: usize,
    pub unparsed: usize,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub notes: Vec<String>,
}

/// Phase 1 — coarse segmentation: fixed-duration windows over the file.
///
/// Structure is time-based, not scene-cut-based: scene-change hints are recorded separately
/// (sampling) and used later, in the cut stage. The final window absorbs the remainder.
pub fn build_windows(duration_s: f64, coarse_window_s: f64) -> Vec<(f64, f64)> {
    let step = if coarse_window_s <= 0.0 { 60.0 } else { coarse_window_s };
    let mut edges = vec![0.0];
    let mut t = step;
    // A remainder under 0.5 s joins the previous window: it can start after the last frame (96.0 of 96.013 s).
    while t < duration_s - 0.5 {
        edges.push(round3(t));
        t += step;
    }
    edges.push(round3(duration_s));
    edges.windows(2).map(|w| (w[0], w[1])).collect()
}

#[derive(Debug, Clone)]
struct FrameRow {
    ts: f64,
    path: String,
    motion_score: Option<f64>,
}

fn frames_in(conn: &Connection, asset_id: &str, start: f64, end: f64, kind: &str) -> Result<Vec<FrameRow>> {
    let mut stmt = conn.prepare(
        "SELECT ts, path, motion_score FROM frames
         WHERE asset_id = ?1 AND kind = ?2 AND ts >= ?3 AND ts < ?4
         ORDER BY ts",
    )?;
    let rows = stmt.query_map(params![asset_id, kind, start, end], |r| {
        Ok(FrameRow { ts: r.get(0)?, path: r.get(1)?, motion_score: r.get(2)? })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn window_motion(frames: &[FrameRow]) -> (f64, f64) {
    let mut motions: Vec<f64> = frames.iter().skip(1).map(|f| f.motion_score.unwrap_or(0.0)).collect();
    if motions.is_empty() {
        motions.push(0.0);
    }
    let mean = motions.iter().sum::<f64>() / motions.len() as f64;
    (mean, motions.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Extract kind='dense' frames for the span; returns the count actually added.
fn add_dense_frames(conn: &Connection, settings: &Settings, asset_id: &str, source: &Path, start: f64, end: f64, interval_s: f64) -> Result<usize> {
    let span = (end - start).max(0.0);
    if span < interval_s / 2.0 {
        return Ok(0);
    }
    let dense_dir = settings.assets_dir().join(asset_id).join("dense").join(format!("{start:.3}"));
    let existing: Vec<f64> = frames_in(conn, asset_id, start, end, "dense")?.iter().map(|r| round3(r.ts)).collect();
    let prefix = format!("d{start:.3}");
    // Seek-scoped extraction: decode only this window's span, not the whole source.
    let opts = PeriodicFrames { width: Some(512), prefix: &prefix, start_s: Some(start), end_s: Some(end), ..PeriodicFrames::every(interval_s) };
    let mut added = 0;
    for (ts, path) in extract_periodic_frames(settings, source, &dense_dir, &opts)? {
        if start <= ts && ts < end && !existing.contains(&round3(ts)) {
            conn.execute(
                "INSERT OR IGNORE INTO frames (asset_id, ts, kind, path) VALUES (?1, ?2, 'dense', ?3)",
                params![asset_id, round3(ts), path.to_string_lossy()],
            )?;
            added += 1;
        }
    }
    Ok(added)
}

/// Evenly downselect frames so a VLM call stays bounded.
fn select_for_call(rows: &[FrameRow], cap: usize) -> Vec<&FrameRow> {
    if rows.len() <= cap {
        return rows.iter().collect();
    }
    let mut idx: Vec<usize> = Vec::with_capacity(cap);
    for i in 0..cap {
        let j = (i as f64 * (rows.len() - 1) as f64 / (cap - 1) as f64).round() as usize;
        if !idx.contains(&j) {
            idx.push(j);
        }
    }
    idx.into_iter().map(|i| &rows[i]).collect()
}

/// `response_json`: the analysis (or the error), plus the decision that shaped the window.
#[derive(Serialize)]
struct ResponseJson<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
    #[serde(flatten)]
    analysis: Option<&'a WindowAnalysis>,
    decision_action: &'a str,
    flagged: bool,
    engine: &'a str,
}

/// Analyze one sampled asset: windows, adaptive frames, VLM map. Resumable.
pub fn analyze_asset(conn: &Connection, settings: &Settings, asset_id: &str, vlm: &dyn Vlm, decisions: &DecisionClient) -> Result<AnalyzeResult> {
    let asset = get_asset(conn, asset_id)?.ok_or_else(|| Error::new(format!("Unknown asset {asset_id}")))?;
    db::job_start(conn, asset_id, "analyze")?;
    match analyze(conn, settings, asset_id, Path::new(&asset.path), asset.duration_s, vlm, decisions) {
        Ok(result) => Ok(result),
        Err(e) => {
            fail_stage(conn, asset_id, "analyze", &e)?;
            Err(e)
        }
    }
}

fn analyze(
    conn: &Connection,
    settings: &Settings,
    asset_id: &str,
    source: &Path,
    duration: f64,
    vlm: &dyn Vlm,
    decisions: &DecisionClient,
) -> Result<AnalyzeResult> {
    let mut result = AnalyzeResult { asset_id: asset_id.to_string(), ..AnalyzeResult::default() };
    if !source.exists() {
        return Err(Error::new(format!("Source file missing: {}", source.display())));
    }
    let window_s = if duration > settings.fine_window_max_duration_s {
        settings.coarse_window_s
    } else {
        settings.coarse_window_s.min(settings.fine_window_s)
    };
    let windows = build_windows(duration, window_s);
    // A re-run with a different window length (60 s vs 8 s) would leave the old, overlapping
    // windows behind: replace the asset's map as a whole.
    conn.execute("DELETE FROM analyses WHERE asset_id = ?1", [asset_id])?;

    let dense_dir = settings.assets_dir().join(asset_id).join("dense");
    let mut previous_description: Option<String> = None;
    for (start, end) in windows {
        result.windows += 1;
        let mut frames = frames_in(conn, asset_id, start, end, "grid")?;
        if frames.is_empty() {
            // Short/odd window with no grid frame: pin one at its start.
            let out = settings.assets_dir().join(asset_id).join("grid").join(format!("grid_{start:.3}.jpg"));
            let (ts, path) = frame_at(settings, source, start, &out, Some(512))?;
            conn.execute(
                "INSERT OR IGNORE INTO frames (asset_id, ts, kind, path) VALUES (?1, ?2, 'grid', ?3)",
                params![asset_id, round3(ts), path.to_string_lossy()],
            )?;
            frames = frames_in(conn, asset_id, start, end, "grid")?;
        }

        let scene_changes: i64 = conn.query_row(
            "SELECT COUNT(*) AS n FROM scenes WHERE asset_id = ?1 AND start_s > ?2 AND start_s < ?3 AND source = 'scdet'",
            params![asset_id, start, end],
            |r| r.get(0),
        )?;
        let (mean_motion, max_motion) = window_motion(&frames);
        let action = decisions.decide_region(&RegionStats {
            asset_id: asset_id.to_string(),
            region_id: format!("{start:.3}-{end:.3}"),
            start_s: start,
            end_s: end,
            scene_changes,
            mean_motion: round4(mean_motion),
            max_motion: round4(max_motion),
            current_interval_s: settings.grid_interval_s,
            vlm_uncertainty: None,
        })?;

        let suggested = action.suggested_interval_s.filter(|s| *s != 0.0);
        if let (true, Some(interval)) = (action.action == "densify", suggested) {
            result.dense_frames += add_dense_frames(conn, settings, asset_id, source, start, end, interval)?;
            let dense = frames_in(conn, asset_id, start, end, "dense")?;
            if !dense.is_empty() {
                frames = dense;
            }
        } else if action.action == "inspect_more" && frames.len() > 1 {
            let mut hottest = &frames[1];
            for f in &frames[2..] {
                if f.motion_score.unwrap_or(0.0) > hottest.motion_score.unwrap_or(0.0) {
                    hottest = f;
                }
            }
            let hottest_ts = hottest.ts;
            let half = settings.grid_interval_s / 2.0;
            for offset in [-half, half] {
                // The container runs past the last frame (one 24 fps frame is 0.042 s): stay 0.5 s inside.
                let ts = (hottest_ts + offset).max(start).min((end - 0.5).max(start));
                let out = dense_dir.join(format!("insp_{start:.3}_{ts:.3}.jpg"));
                let (_, path) = frame_at(settings, source, ts, &out, Some(512))?;
                conn.execute(
                    "INSERT OR IGNORE INTO frames (asset_id, ts, kind, path) VALUES (?1, ?2, 'dense', ?3)",
                    params![asset_id, round3(ts), path.to_string_lossy()],
                )?;
                result.dense_frames += 1;
            }
            let dense = frames_in(conn, asset_id, start, end, "dense")?;
            if !dense.is_empty() {
                frames = dense;
            }
        }

        // A frame that cannot be encoded is a real failure, not a VLM outage.
        let payload = select_for_call(&frames, MAX_FRAMES_PER_CALL)
            .into_iter()
            .map(|r| Ok((r.ts, b64_jpeg(Path::new(&r.path), DEFAULT_MAX_WIDTH, DEFAULT_QUALITY)?)))
            .collect::<Result<Vec<_>>>()?;
        let (analysis, error) = match vlm.describe_window(&payload, previous_description.as_deref(), "") {
            Ok(a) => {
                previous_description = Some(a.description.clone());
                (Some(a), None)
            }
            Err(e) => {
                result.unparsed += 1;
                result.notes.push(format!("[{start:.1}-{end:.1}s] VLM unavailable: {e}"));
                (None, Some(e.to_string()))
            }
        };

        let usage = vlm.take_usage();
        let window_prompt_tokens: i64 = usage.iter().map(|u| u.prompt_tokens).sum();
        let window_completion_tokens: i64 = usage.iter().map(|u| u.completion_tokens).sum();
        result.prompt_tokens += window_prompt_tokens;
        result.completion_tokens += window_completion_tokens;

        let uncertainty = analysis.as_ref().map_or(1.0, |a| a.uncertainty);
        let flagged = action.action == "flag_review" || analysis.is_none() || uncertainty >= 0.6;
        if flagged {
            result.flagged += 1;
        }
        let response = ResponseJson {
            error: error.as_deref(),
            analysis: analysis.as_ref(),
            decision_action: &action.action,
            flagged,
            engine: &action.engine,
        };
        conn.execute(
            "INSERT INTO analyses (asset_id, window_start, window_end, provider,
                                   model, response_json, prompt_tokens,
                                   completion_tokens, confidence)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(asset_id, window_start) DO UPDATE SET
                 window_end = excluded.window_end,
                 provider = excluded.provider,
                 model = excluded.model,
                 response_json = excluded.response_json,
                 prompt_tokens = excluded.prompt_tokens,
                 completion_tokens = excluded.completion_tokens,
                 confidence = excluded.confidence",
            params![
                asset_id,
                start,
                end,
                if analysis.is_some() { settings.vlm_model.as_str() } else { "none" },
                settings.vlm_model,
                py_json_dumps(&response, false),
                window_prompt_tokens,
                window_completion_tokens,
                round3(1.0 - uncertainty),
            ],
        )?;
    }

    if vlm.configured() && result.windows > 0 && result.unparsed == result.windows {
        // A key is set, so "unavailable" is a real failure (bad model/parameter/key), not the
        // intentional cold start: do not mark the asset analyzed with nothing in it.
        return Err(Error::new(format!(
            "every VLM call failed ({} windows): {}",
            result.windows,
            result.notes.first().map_or("no detail", String::as_str)
        )));
    }
    conn.execute("UPDATE assets SET status = 'analyzed', error = NULL, updated_at = datetime('now') WHERE id = ?1", [asset_id])?;
    db::job_finish(conn, asset_id, "analyze", None)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn build_windows_is_fixed_time_grid() {
        assert_eq!(build_windows(130.0, 60.0), vec![(0.0, 60.0), (60.0, 120.0), (120.0, 130.0)]);
        assert_eq!(build_windows(9.0, 3.0), vec![(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]);
    }

    #[test]
    fn build_windows_single_window_when_short() {
        assert_eq!(build_windows(9.0, 60.0), vec![(0.0, 9.0)]);
        assert_eq!(build_windows(130.0, 0.0), vec![(0.0, 60.0), (60.0, 120.0), (120.0, 130.0)]);
    }

    #[test]
    fn build_windows_folds_a_tiny_remainder_into_the_last_window() {
        // 96.013 s at 16 s windows used to end with (96.0, 96.013): no frame exists there.
        assert_eq!(*build_windows(96.013, 16.0).last().unwrap(), (80.0, 96.013));
    }

    #[test]
    fn select_for_call_downselects_evenly() {
        let rows: Vec<FrameRow> = (0..25).map(|i| FrameRow { ts: f64::from(i), path: String::new(), motion_score: None }).collect();
        let picked: Vec<f64> = select_for_call(&rows, 10).iter().map(|r| r.ts).collect();
        assert_eq!(picked, vec![0.0, 3.0, 5.0, 8.0, 11.0, 13.0, 16.0, 19.0, 21.0, 24.0]);
    }

    #[test]
    fn analyze_builds_temporal_map() {
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let vlm = FakeVlm::new(|n, _, _| Ok(analysis(&format!("window #{n}"), 0.3, 0.1)));
        let result = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        assert_eq!((result.windows, result.unparsed, result.flagged), (3, 0, 0));

        let rows: Vec<(f64, f64, String, f64)> = query(&t.conn, "SELECT window_start, window_end, provider, confidence FROM analyses ORDER BY window_start", |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        });
        assert_eq!(rows.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>(), vec![(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]);
        assert!(rows.iter().all(|r| r.2 == t.coarse.vlm_model && (r.3 - 0.9).abs() < 1e-9));

        // Continuity: each call after the first saw the previous window's description.
        let seen = vlm.seen.borrow();
        assert_eq!(seen[0].1, None);
        assert_eq!(seen[1].1.as_deref(), Some("window #1"));
        assert_eq!(seen[2].1.as_deref(), Some("window #2"));
        assert_eq!(status(&t.conn, &t.asset_id), "analyzed");
        assert!(db::job_done(&t.conn, &t.asset_id, "analyze").unwrap());

        // Same row text as the Python app's json.dumps({**model_dump(), ...}).
        let json: String = t.conn.query_row("SELECT response_json FROM analyses LIMIT 1", [], |r| r.get(0)).unwrap();
        assert!(json.starts_with(r#"{"description": "window #1", "activity": "none", "objects": ["bars"], "foods": [], "environment": "synthetic", "camera_motion": "static", "highlight_score": 0.3, "uncertainty": 0.1, "continues_previous": false, "decision_action": ""#), "{json}");
        assert!(json.ends_with(r#""flagged": false, "engine": "heuristic"}"#), "{json}");
    }

    #[test]
    fn analyze_densifies_on_decision() {
        let t = Sampled::new(3);
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_region" => Some(serde_json::json!({
                "action": "densify", "suggested_interval_s": 1.0, "has_content": 0.9,
                "ambiguity_level": 1, "ambiguity_text": "", "confidence": 0.9, "model": "heuristic"})),
            _ => None,
        });
        let vlm = FakeVlm::new(|_, _, _| Ok(analysis("colored test pattern", 0.3, 0.1)));
        let result = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        assert!(result.dense_frames >= 3, "{}", result.dense_frames); // 3 windows × ~2 dense frames at 1 s
        let dense: i64 = t.conn.query_row("SELECT COUNT(*) FROM frames WHERE kind = 'dense'", [], |r| r.get(0)).unwrap();
        assert_eq!(dense as usize, result.dense_frames);
        let json: String = t.conn.query_row("SELECT response_json FROM analyses LIMIT 1", [], |r| r.get(0)).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&json).unwrap()["decision_action"], "densify");
    }

    #[test]
    fn analyze_inspects_more_around_the_hottest_frame() {
        let t = Sampled::new(3);
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_region" => Some(serde_json::json!({
                "action": "inspect_more", "has_content": 0.5, "ambiguity_level": 1,
                "ambiguity_text": "", "confidence": 0.5})),
            _ => None,
        });
        let vlm = FakeVlm::new(|_, _, _| Ok(analysis("colored test pattern", 0.3, 0.1)));
        let result = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        // grid frames at 0, 2, 4, 6, 8 s: [3, 6) holds one frame, so only two windows get probes
        assert_eq!(result.dense_frames, 4);
        // the VLM saw the two probes (not the grid frames) where they exist
        assert_eq!(vlm.seen.borrow().iter().map(|(n, _)| *n).collect::<Vec<_>>(), vec![2, 1, 2]);
    }

    #[test]
    fn analyze_survives_vlm_outage() {
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let vlm = FakeVlm::new(|_, _, _| Err(Error::new("no key configured")));
        let result = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        assert_eq!((result.windows, result.unparsed, result.flagged), (3, 3, 3)); // unanalyzed windows surface for review
        let rows: Vec<(String, f64, String)> =
            query(&t.conn, "SELECT provider, confidence, response_json FROM analyses", |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)));
        assert!(rows.iter().all(|r| r.0 == "none" && r.1 == 0.0));
        assert!(rows[0].2.starts_with(r#"{"error": "no key configured", "decision_action": ""#), "{}", rows[0].2);
        assert!(rows[0].2.ends_with(r#""flagged": true, "engine": "heuristic"}"#), "{}", rows[0].2);
        // Still 'analyzed': the map exists, its gaps are flagged — not a hard failure.
        assert_eq!(status(&t.conn, &t.asset_id), "analyzed");
    }

    #[test]
    fn analyze_flags_high_uncertainty() {
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let vlm = FakeVlm::new(|_, _, _| Ok(analysis("colored test pattern", 0.3, 0.9)));
        assert_eq!(analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap().flagged, 3);
    }

    #[test]
    fn analyze_fails_the_asset_when_a_configured_vlm_fails_every_window() {
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let mut vlm = FakeVlm::new(|_, _, _| Err(Error::new("400: `temperature` is deprecated for this model.")));
        vlm.configured = true;
        let err = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap_err().0;
        assert!(err.starts_with("every VLM call failed (3 windows)") && err.contains("temperature"), "{err}");
        let (st, error): (String, String) =
            t.conn.query_row("SELECT status, error FROM assets WHERE id = ?1", [&t.asset_id], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        assert!(st == "error" && error.starts_with("analyze: ") && error.contains("temperature")); // not "analyzed" with nothing in it
    }

    #[test]
    fn real_vlm_client_without_key_is_the_cold_start() {
        let t = Sampled::new(2);
        let decisions = heuristic(&t.conn);
        let vlm = VlmClient::new(t.coarse.clone()); // no key: no HTTP at all
        let result = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        assert_eq!((result.windows, result.unparsed), (2, 2));
        assert!(result.notes[0].contains("no AUTOVID_VLM_API_KEY configured"), "{:?}", result.notes);
    }

    #[test]
    fn reanalysis_replaces_rows_instead_of_duplicating() {
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let vlm = FakeVlm::new(|_, _, _| Ok(analysis("colored test pattern", 0.3, 0.1)));
        let first = analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &decisions).unwrap();
        let n: i64 = t.conn.query_row("SELECT COUNT(*) FROM analyses", [], |r| r.get(0)).unwrap();
        assert_eq!(n as usize, first.windows);
    }

    #[test]
    fn short_clips_get_fine_windows_by_default() {
        let t = Sampled::new(3); // a 9 s clip; default coarse_window_s is 60
        let decisions = heuristic(&t.conn);
        let vlm = FakeVlm::new(|_, _, _| Ok(analysis("colored test pattern", 0.3, 0.1)));
        let result = analyze_asset(&t.conn, &t.settings, &t.asset_id, &vlm, &decisions).unwrap();
        assert_eq!(result.windows, 2); // 8 s fine windows: [0,8) and the 1 s remainder
    }

    #[test]
    fn unknown_asset_is_an_error() {
        let t = Sampled::new(2);
        let decisions = heuristic(&t.conn);
        let vlm = FakeVlm::new(|_, _, _| Ok(analysis("x", 0.3, 0.1)));
        assert_eq!(analyze_asset(&t.conn, &t.coarse, "a_nope", &vlm, &decisions).unwrap_err().0, "Unknown asset a_nope");
    }
}
