//! Benchmark: conventional baseline vs decision-guided analysis.
//!
//! Does the d1 decision layer improve boundary accuracy and analysis efficiency compared with
//! fixed-interval sampling + raw scene-change detection? Both modes run against a throwaway fork
//! of the catalog (DB copied to a temp dir), so the live catalog is never touched:
//!
//! - **baseline** — no adaptive sampling (every region "sufficient"), boundaries kept exactly
//!   where scdet put them, segments accepted as-is.
//! - **guided** — the real decision layer (heuristics or d1 per `decision_mode`) drives
//!   densification, boundary verification/shift and segment acceptance.
//!
//! Metrics per mode: VLM frames sent, windows, dense frames added, flagged windows, boundary
//! precision/recall/F1 against a hand-labeled ground truth, accepted segments, wall time.
//! The report lands in `<data_dir>/bench/<name>/` (`report.json`, `report.md`).

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use autovid_core::config::Settings;
use autovid_core::edl::round3;
use autovid_core::{Error, Result, db};
use autovid_llm::decisions::DecisionError;
use autovid_llm::vlm::Usage;
use autovid_llm::{DecisionClient, WindowAnalysis, py_json_dumps};
use autovid_media::sampling::sample_asset;
use rusqlite::{Connection, params};
use serde::Serialize;
use serde_json::{Value, json};

use crate::analyze::{Vlm, analyze_asset};
use crate::refine::cut_asset;

pub const BOUNDARY_TOLERANCE_S: f64 = 0.5;

// ---------------------------------------------------------------------------
// Instrumented wrappers (count what the VLM saw; freeze decisions for baseline)
// ---------------------------------------------------------------------------

/// Proxy around any VLM that counts frames per call.
struct RecordingVlm<'a> {
    inner: &'a dyn Vlm,
    calls: Cell<usize>,
    frames: Cell<usize>,
    unavailable: Cell<usize>,
}

impl Vlm for RecordingVlm<'_> {
    fn configured(&self) -> bool {
        self.inner.configured()
    }

    fn describe_window(&self, frames: &[(f64, String)], previous_description: Option<&str>, window_hint: &str) -> Result<WindowAnalysis> {
        self.calls.set(self.calls.get() + 1);
        self.frames.set(self.frames.get() + frames.len());
        // count outages, keep benchmarking
        self.inner.describe_window(frames, previous_description, window_hint).inspect_err(|_| self.unavailable.set(self.unavailable.get() + 1))
    }

    fn take_usage(&self) -> Vec<Usage> {
        self.inner.take_usage()
    }
}

/// The conventional pipeline: no adaptivity at all (region "sufficient", every boundary kept,
/// every segment accepted). Other tools fall back to the heuristics; nothing is logged.
fn null_decisions() -> DecisionClient<'static> {
    let settings = Settings { decision_mode: "auto".into(), ..Settings::default() };
    DecisionClient::with_tools(settings, None, |name: &str, _: &Value| match name {
        "decision_video_region" => Ok(json!({"action": "sufficient", "suggested_interval_s": null, "has_content": 0.5,
            "ambiguity_level": 0, "ambiguity_text": "", "confidence": 0.0, "model": "baseline"})),
        "decision_video_boundary" => Ok(json!({"verdict": "boundary", "position_hint": "at", "cut_probability": 1.0,
            "confidence": 0.0, "model": "baseline"})),
        "decision_video_segment" => Ok(json!({"verdict": "accept", "is_highlight": 0.5, "self_contained": 0.5,
            "quality_level": 1, "quality_text": "", "confidence": 0.0, "model": "baseline"})),
        _ => Err(DecisionError::Unavailable(format!("{name}: baseline has no override"))),
    })
}

// ---------------------------------------------------------------------------
// Catalog fork (isolated sandbox per benchmark run)
// ---------------------------------------------------------------------------

fn fork_catalog(settings: &Settings) -> Result<(Settings, PathBuf)> {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let fork_dir = std::env::temp_dir().join(format!("autovid-bench-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&fork_dir)?;
    // VACUUM INTO (like Python's backup API, not a file copy) captures WAL-buffered writes.
    let src = Connection::open(settings.db_path())?;
    src.execute("VACUUM INTO ?1", [fork_dir.join("autovid.db").to_string_lossy()])?;
    // The fork starts with an EMPTY assets dir, deliberately: sampling regenerates grid frames
    // from the (unmoved) original sources, and thumb rows keep pointing at the original catalog.
    Ok((Settings { data_dir: fork_dir.clone(), ..settings.clone() }, fork_dir))
}

/// Back to the 'ingested' state so a mode re-samples from scratch.
fn reset_derived(conn: &Connection, fork: &Settings) -> Result<()> {
    conn.execute_batch(
        "DELETE FROM analyses;
         DELETE FROM segments;
         DELETE FROM decisions;
         DELETE FROM scenes;
         DELETE FROM frames WHERE kind != 'thumb';
         DELETE FROM jobs;
         UPDATE assets SET status = 'ingested';",
    )?;
    // Only derived artifacts (grid/dense frames) live in the fork's assets dir.
    let assets = fork.assets_dir();
    if assets.exists() {
        std::fs::remove_dir_all(assets)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Prf {
    pub tp: usize,
    pub fp: usize,
    #[serde(rename = "fn")]
    pub fn_: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

/// Greedy one-to-one matching within `tol` seconds (Python default [`BOUNDARY_TOLERANCE_S`]).
pub fn boundary_prf(pred: &[f64], truth: &[f64], tol: f64) -> Prf {
    let mut remaining = truth.to_vec();
    let mut sorted = pred.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut tp = 0;
    for p in sorted {
        // min((abs(p - t), t)): the closest truth, the earlier one on a tie
        let best = remaining.iter().enumerate().min_by(|(_, a), (_, b)| (p - **a).abs().total_cmp(&(p - **b).abs()).then(a.total_cmp(b)));
        if let Some((i, t)) = best
            && (p - t).abs() <= tol
        {
            tp += 1;
            remaining.remove(i);
        }
    }
    let fp = pred.len() - tp;
    let fn_ = truth.len() - tp;
    let ratio = |a: usize, b: usize| if b > 0 { a as f64 / b as f64 } else { 0.0 };
    let precision = ratio(tp, tp + fp);
    let recall = ratio(tp, tp + fn_);
    let f1 = if precision + recall > 0.0 { 2.0 * precision * recall / (precision + recall) } else { 0.0 };
    Prf { tp, fp, fn_, precision: round3(precision), recall: round3(recall), f1: round3(f1) }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Boundaries {
    pub count: usize,
    pub timestamps: Vec<f64>,
    /// None without ground truth.
    pub prf: Option<Prf>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ModeResult {
    pub mode: String,
    pub windows: usize,
    pub vlm_frames: usize,
    pub vlm_calls: usize,
    pub vlm_outages: usize,
    pub dense_frames: usize,
    pub flagged: usize,
    pub accepted_segments: i64,
    pub boundaries: Boundaries,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchReport {
    pub name: String,
    pub assets: Vec<String>,
    pub boundary_tolerance_s: f64,
    pub decision_mode: String,
    pub baseline: ModeResult,
    pub guided: ModeResult,
}

fn run_mode(mode: &str, fork: &Settings, asset_ids: &[String], vlm: &dyn Vlm, decisions: Option<&DecisionClient>) -> Result<ModeResult> {
    let conn = db::connect(&fork.db_path())?;
    let recording = RecordingVlm { inner: vlm, calls: Cell::new(0), frames: Cell::new(0), unavailable: Cell::new(0) };
    let null = null_decisions();
    let client = decisions.unwrap_or(&null);
    let started = Instant::now();
    let mut result = ModeResult { mode: mode.to_string(), ..ModeResult::default() };
    let mut boundaries: Vec<f64> = Vec::new();

    for asset_id in asset_ids {
        reset_derived(&conn, fork)?;
        sample_asset(&conn, fork, asset_id)?; // fresh scdet boundaries + grid frames
        let outcome = analyze_asset(&conn, fork, asset_id, &recording, client)?;
        result.windows += outcome.windows;
        result.dense_frames += outcome.dense_frames;
        result.flagged += outcome.flagged;
        if decisions.is_some() {
            cut_asset(&conn, fork, asset_id, client)?;
        } else {
            // baseline: raw scdet boundaries, all candidates accepted
            let rows: Vec<(f64, f64, String)> = {
                let mut stmt = conn.prepare("SELECT window_start, window_end, response_json FROM analyses WHERE asset_id = ?1")?;
                stmt.query_map([asset_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?
            };
            for (start, end, json) in rows {
                let data: Value = serde_json::from_str(&json)?;
                if crate::truthy(data.get("error")) {
                    continue;
                }
                conn.execute(
                    "INSERT INTO segments (asset_id, start_s, end_s, description, highlight_score, verdict, decision_confidence, review_status)
                     VALUES (?1, ?2, ?3, '', ?4, 'accept', 0, 'auto')",
                    params![asset_id, start, end, data.get("highlight_score").and_then(Value::as_f64).unwrap_or(0.0)],
                )?;
            }
        }
        let mut stmt = conn.prepare("SELECT start_s FROM scenes WHERE source LIKE 'scdet%'")?;
        for ts in stmt.query_map([], |r| r.get::<_, f64>(0))? {
            boundaries.push(round3(ts?));
        }
        result.accepted_segments += conn.query_row("SELECT COUNT(*) AS n FROM segments WHERE verdict = 'accept'", [], |r| r.get::<_, i64>(0))?;
    }

    result.vlm_calls = recording.calls.get();
    result.vlm_frames = recording.frames.get();
    result.vlm_outages = recording.unavailable.get();
    result.elapsed_s = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    boundaries.sort_by(f64::total_cmp);
    result.boundaries = Boundaries { count: boundaries.len(), timestamps: boundaries, prf: None };
    Ok(result)
}

/// Run both modes on a forked catalog; write the report to `<data_dir>/bench/<name>`.
///
/// `ground_truth` maps asset id (or original filename) → true boundary timestamps in seconds.
/// Filenames are resolved against the catalog. Python's `decisions=None` runs both modes as the
/// baseline.
pub fn run_benchmark(
    conn: &Connection,
    settings: &Settings,
    vlm: &dyn Vlm,
    decisions: Option<&DecisionClient>,
    ground_truth: &BTreeMap<String, Vec<f64>>,
    name: &str,
) -> Result<BenchReport> {
    let ids: Vec<String> = {
        let mut stmt = conn.prepare("SELECT id FROM assets WHERE status IN ('sampled','analyzed','cut','organized') ORDER BY created_at")?;
        stmt.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
    };
    if ids.is_empty() {
        return Err(Error::new("nothing to benchmark: ingest and sample an asset first"));
    }

    let mut by_name: HashMap<String, String> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT id, original_name, dup_paths_json FROM assets")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?)))?;
        for row in rows {
            let (id, original_name, dups) = row?;
            by_name.insert(original_name, id.clone());
            let dups: Vec<String> = serde_json::from_str(dups.as_deref().filter(|d| !d.is_empty()).unwrap_or("[]")).unwrap_or_default();
            for dup in dups {
                if let Some(file) = Path::new(&dup).file_name() {
                    by_name.insert(file.to_string_lossy().into_owned(), id.clone());
                }
            }
        }
    }
    let mut truth: HashMap<String, Vec<f64>> = HashMap::new();
    for (key, stamps) in ground_truth {
        truth.insert(by_name.get(key).unwrap_or(key).clone(), stamps.clone());
    }

    let (fork, fork_dir) = fork_catalog(settings)?;
    let modes = run_mode("baseline", &fork, &ids, vlm, None).and_then(|b| Ok((b, run_mode("guided", &fork, &ids, vlm, decisions)?)));
    let _ = std::fs::remove_dir_all(&fork_dir);
    let (mut baseline, mut guided) = modes?;

    let truth_all: Vec<f64> = ids.iter().flat_map(|id| truth.get(id).cloned().unwrap_or_default()).collect();
    for mode in [&mut baseline, &mut guided] {
        mode.boundaries.prf = (!truth_all.is_empty()).then(|| boundary_prf(&mode.boundaries.timestamps, &truth_all, BOUNDARY_TOLERANCE_S));
    }

    let report = BenchReport {
        name: name.to_string(),
        assets: ids,
        boundary_tolerance_s: BOUNDARY_TOLERANCE_S,
        decision_mode: settings.decision_mode.clone(),
        baseline,
        guided,
    };
    let out_dir = settings.data_dir.join("bench").join(name);
    std::fs::create_dir_all(&out_dir)?;
    std::fs::write(out_dir.join("report.json"), serde_json::to_string_pretty(&report)?)?;
    std::fs::write(out_dir.join("report.md"), markdown(&report))?;
    Ok(report)
}

fn markdown(report: &BenchReport) -> String {
    let (b, g) = (&report.baseline, &report.guided);
    let prf = |mode: &ModeResult| match mode.boundaries.prf {
        None => "n/a (no ground truth)".to_string(),
        Some(p) => format!("P={:.2} R={:.2} F1={:.2} (tp={} fp={} fn={})", p.precision, p.recall, p.f1, p.tp, p.fp, p.fn_),
    };
    let float = |x: f64| py_json_dumps(&x, false); // Python's str(float)
    let lines = [
        format!("# AutoVid benchmark: {}", report.name),
        String::new(),
        format!(
            "Decision mode: `{}` · tolerance ±{}s · assets: {}",
            report.decision_mode,
            float(report.boundary_tolerance_s),
            report.assets.join(", ")
        ),
        String::new(),
        "| metric | baseline (fixed + scdet) | guided (decision layer) |".into(),
        "| --- | --- | --- |".into(),
        format!("| VLM frames sent | {} | {} |", b.vlm_frames, g.vlm_frames),
        format!("| VLM calls | {} | {} |", b.vlm_calls, g.vlm_calls),
        format!("| windows | {} | {} |", b.windows, g.windows),
        format!("| dense frames added | {} | {} |", b.dense_frames, g.dense_frames),
        format!("| flagged windows | {} | {} |", b.flagged, g.flagged),
        format!("| boundaries kept | {} | {} |", b.boundaries.count, g.boundaries.count),
        format!("| boundary P/R/F1 | {} | {} |", prf(b), prf(g)),
        format!("| accepted segments | {} | {} |", b.accepted_segments, g.accepted_segments),
        format!("| wall time (s) | {} | {} |", float(b.elapsed_s), float(g.elapsed_s)),
        String::new(),
        "Lower VLM frames at equal-or-better F1 means the decision layer is paying for itself; every guided decision is logged in the decisions table.".into(),
    ];
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    /// Bench tests share one process id in fork names: run them one at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn canned() -> FakeVlm {
        FakeVlm::new(|_, _, _| Ok(WindowAnalysis { objects: Vec::new(), ..analysis("scene", 0.8, 0.1) }))
    }

    fn truth(key: &str) -> BTreeMap<String, Vec<f64>> {
        BTreeMap::from([(key.to_string(), vec![3.0, 6.0])])
    }

    #[test]
    fn boundary_prf_counts() {
        assert_eq!(boundary_prf(&[3.0, 6.0], &[3.1, 6.2], 0.5).tp, 2);
        let out = boundary_prf(&[3.0, 5.0], &[3.1, 6.0], 0.5); // 5.0 matches nothing (tol 0.5)
        assert_eq!((out.tp, out.fp, out.fn_), (1, 1, 1));
        assert_eq!((out.precision, out.recall, out.f1), (0.5, 0.5, 0.5));
        assert_eq!(boundary_prf(&[], &[3.0], 0.5).recall, 0.0);
        assert_eq!(boundary_prf(&[], &[], 0.5).f1, 0.0);
        assert_eq!(boundary_prf(&[3.0], &[2.8, 3.2], 0.5).fn_, 1); // equidistant: one match only
    }

    #[test]
    fn benchmark_runs_both_modes_and_reports() {
        let _serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let report = run_benchmark(&t.conn, &t.coarse, &canned(), Some(&decisions), &truth(&t.asset_id), "exp1").unwrap();
        assert_eq!((report.baseline.mode.as_str(), report.guided.mode.as_str()), ("baseline", "guided"));
        assert_eq!(report.baseline.dense_frames, 0); // baseline never densifies
        assert_eq!(report.baseline.vlm_calls, 3);
        for mode in [&report.baseline, &report.guided] {
            assert!(mode.boundaries.prf.unwrap().tp >= 1, "{mode:?}");
        }
        assert_eq!(report.baseline.accepted_segments, 3); // every analyzed window

        // live catalog untouched by the benchmark (both modes ran in the fork)
        let count = |sql: &str| -> i64 { t.conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        assert_eq!(count("SELECT COUNT(*) FROM analyses"), 0);
        assert_eq!(count("SELECT COUNT(*) FROM segments"), 0);
        assert_eq!(status(&t.conn, &t.asset_id), "sampled");

        let dir = t.coarse.data_dir.join("bench").join("exp1");
        let md = std::fs::read_to_string(dir.join("report.md")).unwrap();
        assert!(md.contains("baseline") && md.contains("guided") && md.contains("F1"), "{md}");
        let json: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("report.json")).unwrap()).unwrap();
        assert_eq!(json["guided"]["boundaries"]["prf"]["fn"], json!(report.guided.boundaries.prf.unwrap().fn_));
        // sandbox cleaned up
        let pid = format!("autovid-bench-{}-", std::process::id());
        let leftovers = std::fs::read_dir(std::env::temp_dir()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&pid)).count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn benchmark_ground_truth_by_filename() {
        let _serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let t = Sampled::new(3);
        let decisions = heuristic(&t.conn);
        let report = run_benchmark(&t.conn, &t.coarse, &canned(), Some(&decisions), &truth("ms.mp4"), "by-name").unwrap();
        assert!(report.guided.boundaries.prf.unwrap().tp >= 1);
    }

    #[test]
    fn benchmark_without_truth_reports_na() {
        let _serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let t = Sampled::new(2);
        let report = run_benchmark(&t.conn, &t.coarse, &canned(), None, &BTreeMap::new(), "none").unwrap();
        assert!(report.baseline.boundaries.prf.is_none());
        let md = std::fs::read_to_string(t.coarse.data_dir.join("bench/none/report.md")).unwrap();
        assert!(md.contains("n/a (no ground truth)"));
    }

    #[test]
    fn benchmark_requires_sampled_assets() {
        let dir = tmp_dir();
        let settings = Settings { data_dir: dir.join("catalog"), ..Settings::default() };
        let conn = db::connect(&settings.db_path()).unwrap();
        let err = run_benchmark(&conn, &settings, &canned(), None, &BTreeMap::new(), "bench").unwrap_err();
        assert!(err.0.contains("nothing to benchmark"));
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}
