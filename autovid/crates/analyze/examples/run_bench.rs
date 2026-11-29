//! Run the boundary benchmark on the synthetic fixture (port of `tools/run_bench.py`).
//!
//! Creates a throwaway catalog, ingests + samples the `bench_fixture` output, then runs
//! `run_benchmark` per decision mode against the same fixture:
//!
//! - `synthetic-heuristic` — baseline vs the heuristic decision layer (no model).
//! - `synthetic-d1`        — baseline vs the live d1 decision layer (only with `--d1` and
//!   `AUTOVID_LIQUID_API_KEY` set; it is a paid API).
//!
//! The VLM is deliberately unconfigured: windows go unanalyzed (flagged), which keeps the run
//! hermetic and free, while the boundary P/R/F1 metric — scdet + decision layer — stays fully
//! meaningful. Reports are copied into `<out>/<name>/` (default: the repo's `bench/`).
//!
//!     cargo run -p autovid-analyze --example run_bench -- <fixture folder> [<out folder>] [--d1]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use autovid_analyze::bench::run_benchmark;
use autovid_core::config::{Settings, repo_root};
use autovid_core::db;
use autovid_llm::{DecisionClient, VlmClient};

fn main() -> autovid_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let positional: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    let fixture = positional.first().map_or_else(|| repo_root().join("bench").join("fixture"), PathBuf::from);
    let out_root = positional.get(1).map_or_else(|| repo_root().join("bench"), PathBuf::from);
    let truth: BTreeMap<String, Vec<f64>> = serde_json::from_str(&std::fs::read_to_string(fixture.join("truth.json"))?)?;

    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let data_dir = std::env::temp_dir().join(format!("autovid-bench-cat-{nanos}"));
    let base = Settings { data_dir: data_dir.clone(), vlm_api_key: String::new(), decision_mode: "heuristic".into(), ..Settings::default() };
    let conn = db::connect(&base.db_path())?;
    let report = autovid_media::ingest::ingest_folder(&conn, &base, &fixture, false, None)?;
    println!("ingested {} assets, duplicates {}", report.added.len(), report.duplicates.len());
    for asset in autovid_media::sampling::pending_assets(&conn, "ingested")? {
        autovid_media::sampling::sample_asset(&conn, &base, &asset.id)?;
    }

    // Python runs d1 whenever .env holds a key; here it is opt-in (`--d1`) because it is a paid API.
    let key = if args.iter().any(|a| a == "--d1") { Settings::load().liquid_api_key } else { String::new() };
    let mut modes = vec!["heuristic"];
    if !key.is_empty() {
        modes.push("d1");
    }
    println!("decision modes to run: {modes:?} (Liquid key {})", if key.is_empty() { "not set" } else { "set" });

    for mode in modes {
        let s = Settings { coarse_window_s: 10.0, decision_mode: mode.into(), liquid_api_key: key.clone(), ..base.clone() };
        let decisions = DecisionClient::new(s.clone(), Some(&conn));
        let started = Instant::now();
        let name = format!("synthetic-{mode}");
        let rep = run_benchmark(&conn, &s, &VlmClient::new(s.clone()), Some(&decisions), &truth, &name)?;
        let f1 = |m: &autovid_analyze::bench::ModeResult| m.boundaries.prf.map_or("n/a".into(), |p| p.f1.to_string());
        println!("[{mode}] done in {:.0}s — baseline F1={} guided F1={}", started.elapsed().as_secs_f64(), f1(&rep.baseline), f1(&rep.guided));
        let out = out_root.join(&name);
        std::fs::create_dir_all(&out)?;
        for f in ["report.json", "report.md"] {
            std::fs::copy(data_dir.join("bench").join(&name).join(f), out.join(f))?;
        }
        println!("report → {}", out.display());
    }
    drop(conn);
    let _ = std::fs::remove_dir_all(data_dir);
    Ok(())
}
