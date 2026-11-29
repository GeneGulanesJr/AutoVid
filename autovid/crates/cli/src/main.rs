//! `autovid`: the command line of the AutoVid pipeline (port of the Python app's `cli.py`).
//! Same commands, options, defaults, messages and exit codes; rendering runs `autovid-engine`.
// The doc comments below are the --help text, read in a terminal, not rustdoc.
#![allow(clippy::doc_markdown)]

mod table;

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use autovid_analyze::{analyze_asset, apply_rename, cut_asset, organize_asset, run_benchmark, search, slugify, undo_rename};
use autovid_core::config::Settings;
use autovid_core::edl::{self, Edl, MIN_SHOT_S};
use autovid_core::{Error, Result, db};
use autovid_llm::{DecisionClient, VlmClient};
use autovid_media::ingest::ingest_folder;
use autovid_media::sampling::{pending_assets, sample_asset};
use autovid_media::transcribe::transcribe_asset;
use autovid_script::{Finding, check_edl, fingerprint, write_script};
use autovid_storyboard::validate::validate_edl;
use autovid_storyboard::{doc, planner, storyboard};
use clap::{Parser, Subcommand};
use rusqlite::{Connection, params};

#[derive(Parser)]
#[command(name = "autovid", about = "AutoVid — AI-powered automatic video editor.", arg_required_else_help = true)]
struct Cli {
    /// Catalog dir (default AUTOVID_DATA_DIR; for `run`: catalog/<folder name>).
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Folder → catalog → story in one go: ingest, sample, transcribe, analyze, then (with --objective)
    /// story, check and render. Resumes where it left off; re-run it after adding footage.
    Run {
        /// Folder of raw videos.
        #[arg(value_parser = existing_dir)]
        folder: PathBuf,
        /// What the vlog is about. When given, also writes the story, lints it and renders a preview.
        #[arg(long)]
        objective: Option<String>,
        /// Name of the story EDL.
        #[arg(long, default_value = "story")]
        name: String,
        /// Song to play under the story; food-shot cuts land on its beats.
        #[arg(long, value_parser = existing_file)]
        music: Option<PathBuf>,
        /// Scan subfolders (off by default: they often hold earlier outputs).
        #[arg(long, overrides_with = "no_recursive")]
        recursive: bool,
        #[arg(long, overrides_with = "recursive", hide = true)]
        no_recursive: bool,
        /// Redo transcribe and analyze for every asset.
        #[arg(long)]
        force: bool,
    },
    /// Discover videos, dedupe by content, store metadata, generate thumbnails.
    Ingest {
        /// Folder of raw videos.
        #[arg(value_parser = existing_dir)]
        folder: PathBuf,
        /// Scan subfolders (default; --no-recursive to stay at the top level).
        #[arg(long, overrides_with = "no_recursive")]
        recursive: bool,
        #[arg(long, overrides_with = "recursive")]
        no_recursive: bool,
    },
    /// Baseline sampling: scene boundaries + grid frames + motion metrics.
    Sample {
        /// Specific asset id (a_…).
        asset_id: Option<String>,
        /// Sample every ingested asset.
        #[arg(long)]
        all: bool,
    },
    /// Build the temporal map: D1-guided window sampling + cloud VLM descriptions.
    Analyze {
        /// Specific asset id (a_…).
        asset_id: Option<String>,
        /// Analyze every sampled asset.
        #[arg(long)]
        all: bool,
        /// Also re-analyze assets already analyzed (replaces their analyses; re-run `cut` afterwards).
        #[arg(long)]
        force: bool,
    },
    /// Verify boundaries, accept candidate segments, extract clips.
    Cut {
        /// Specific asset id (a_…).
        asset_id: Option<String>,
        /// Cut every analyzed asset.
        #[arg(long)]
        all: bool,
    },
    /// Tag segments, flag quality, suggest recoverable filenames.
    Organize {
        /// Specific asset id (a_…).
        asset_id: Option<String>,
        /// Organize every cut asset.
        #[arg(long)]
        all: bool,
    },
    /// Search the segment catalog.
    Search {
        /// Text to find in descriptions, tags, names.
        query: String,
    },
    /// Rename an extracted clip to its suggested name (journal-backed, reversible).
    Rename {
        /// Segment whose clip to rename.
        segment_id: Option<i64>,
        /// Rename-journal id to revert.
        #[arg(long)]
        undo: Option<i64>,
    },
    /// Lint an EDL: replayed footage, look-alike food shots, tiny clips, food share, mixed formats.
    Check {
        /// EDL id or name (default: the most recent).
        edl: Option<String>,
    },
    /// Speech-to-text (local whisper.cpp) → timestamped utterances for the script stage.
    Transcribe {
        /// Specific asset id (a_…).
        asset_id: Option<String>,
        /// Transcribe every asset with audio.
        #[arg(long)]
        all: bool,
    },
    /// LLM orders the spoken lines and food shots into a story (continuity only; needs `transcribe`).
    Script {
        /// What the vlog is about, e.g. 'mall day + pancake breakfast'.
        objective: String,
        /// EDL name.
        #[arg(long, default_value = "script-cut")]
        name: String,
        /// Song to play under the cut; food-shot cuts land on its beats.
        #[arg(long, value_parser = existing_file)]
        music: Option<PathBuf>,
    },
    /// Select accepted segments into an ordered, editable EDL.
    Storyboard {
        /// Editing objective, e.g. '60s hike recap'.
        objective: String,
        /// Target duration in seconds.
        #[arg(long, default_value_t = 30.0)]
        duration: f64,
        /// fast_paced | social | cinematic | informative.
        #[arg(long, default_value = "cinematic")]
        style: String,
        /// EDL name.
        #[arg(long, default_value = "rough-cut")]
        name: String,
    },
    /// Storyboard Agent: script + storyboard from the catalog.
    ///
    /// Uses the text LLM when AUTOVID_VLM_API_KEY is set (catalog-gated — it can only reference real
    /// segments); otherwise, or on invalid drafts, falls back to the deterministic planner.
    Agent {
        /// Editing objective, e.g. '60s hike recap'.
        objective: String,
        /// Target duration in seconds.
        #[arg(long, default_value_t = 30.0)]
        duration: f64,
        /// fast_paced | social | cinematic | informative.
        #[arg(long, default_value = "cinematic")]
        style: String,
        /// Storyboard name.
        #[arg(long, default_value = "storyboard")]
        name: String,
        /// Skip compiling to an EDL.
        #[arg(long)]
        plan_only: bool,
    },
    /// List saved storyboards (the agent/planner planning artifacts).
    Boards,
    /// List saved EDLs.
    Edls,
    /// Render an EDL to MP4 with autovid-engine: <catalog>/renders/<id>/<name>.mp4.
    ///
    /// The engine reads the catalog directly, so the old `engine-export` command is gone.
    Render {
        /// EDL id (see `autovid edls`).
        edl_id: String,
    },
    /// Play an EDL in autovid-engine's preview window.
    Preview {
        /// EDL id (see `autovid edls`).
        edl_id: String,
    },
    /// Review UI: catalog, review queue, EDL editor, render preview.
    Serve {
        /// Bind address (the server listens on 127.0.0.1 only).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind port.
        #[arg(long, default_value_t = 8766)]
        port: u16,
    },
    /// Compare fixed-interval baseline vs decision-guided processing.
    Bench {
        /// JSON: {asset name or id: [true boundary seconds…]}
        ground_truth: PathBuf,
        /// Report name (catalog/bench/<name>/).
        #[arg(long, default_value = "bench")]
        name: String,
    },
    /// Human review decision: make a flagged segment (in)eligible for storyboards.
    Approve {
        /// Segment id from the review queue.
        segment_id: i64,
        /// Reject instead of approve.
        #[arg(long)]
        reject: bool,
    },
    /// Plan (and render) a music-driven edit from the scene catalog.
    ///
    /// Beats, tempo, energy and sections are measured from the music; clip selection and cut
    /// placement come from the catalog; the decision layer reviews each section's draft plan.
    Musicvideo {
        /// Music/BGM file (any ffmpeg-readable audio).
        #[arg(value_parser = existing_path)]
        music: PathBuf,
        /// What the edit is for, e.g. 'event recap'.
        #[arg(long, default_value = "")]
        objective: String,
        /// beat | cinematic | hybrid cut placement.
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Pacing preset (beats per cut by section role).
        #[arg(long, default_value = "cinematic")]
        style: String,
        /// EDL / render name.
        #[arg(long, default_value = "music-cut")]
        name: String,
        /// Render after planning (default).
        #[arg(long, overrides_with = "plan_only")]
        render: bool,
        /// Plan only, do not render.
        #[arg(long, overrides_with = "render")]
        plan_only: bool,
    },
    /// d1 looks at each shot's middle frame and picks its colour look (overcast / lush / golden / night /
    /// water / people) and exposure fix; the next render applies them shot by shot.
    Grade {
        /// EDL(s) to grade (see `autovid edls`).
        #[arg(required = true)]
        edl_ids: Vec<String>,
    },
    /// Score an existing cut with a song: its peak lands on the shot that shows the world, the song comes
    /// in earlier at a cut, dips under talking, and the shots after the peak follow its beats. Each
    /// variation is saved as a new EDL; the original is untouched.
    Music {
        /// EDL to put the song on (see `autovid edls`).
        edl_id: String,
        /// Song file.
        #[arg(value_parser = existing_file)]
        song: PathBuf,
        /// The song's best moment, m:ss (e.g. 1:52); it lands on the peak shot.
        #[arg(long, value_parser = clock)]
        peak: f64,
        /// Peak shot number(s) (1-based, see `autovid edls`); default: the LLM picks the shots that show
        /// the world.
        #[arg(long)]
        at: Vec<i64>,
        /// How many peak shots to try when the LLM picks.
        #[arg(long, default_value_t = 2)]
        variants: usize,
        /// Render each variation (default).
        #[arg(long, overrides_with = "plan_only")]
        render: bool,
        /// Plan only, do not render.
        #[arg(long, overrides_with = "render")]
        plan_only: bool,
    },
    /// Launch the AutoVid desktop app (settings, pipeline, review, music).
    App {
        /// Port for the app server.
        #[arg(long, default_value_t = 8766)]
        port: u16,
        /// Open in a browser tab (the app always opens in the browser; kept for compatibility).
        #[arg(long)]
        browser: bool,
        /// Write a double-clickable AutoVid.bat to the Desktop and exit.
        #[arg(long)]
        make_launcher: bool,
    },
    /// Catalog overview: assets, pipeline status, scene/frame counts.
    Status,
}

fn existing_path(s: &str) -> std::result::Result<PathBuf, String> {
    let p = PathBuf::from(s);
    if p.exists() { Ok(p) } else { Err(format!("Path '{s}' does not exist.")) }
}

fn existing_dir(s: &str) -> std::result::Result<PathBuf, String> {
    let p = existing_path(s).map_err(|_| format!("Directory '{s}' does not exist."))?;
    if p.is_dir() { Ok(p) } else { Err(format!("Directory '{s}' is a file.")) }
}

fn existing_file(s: &str) -> std::result::Result<PathBuf, String> {
    let p = existing_path(s).map_err(|_| format!("File '{s}' does not exist."))?;
    if p.is_dir() { Err(format!("File '{s}' is a directory.")) } else { Ok(p) }
}

/// '1:52' / '112' / '1:52.5' → seconds.
fn clock(text: &str) -> std::result::Result<f64, String> {
    let (m, s) = text.rsplit_once(':').unwrap_or(("", text));
    let bad = || format!("not a time: '{text}' (use m:ss)");
    let m: f64 = if m.is_empty() { 0.0 } else { m.trim().parse().map_err(|_| bad())? };
    Ok(m * 60.0 + s.trim().parse::<f64>().map_err(|_| bad())?)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn settings_for(data_dir: Option<&Path>) -> Settings {
    let mut s = Settings::load();
    if let Some(d) = data_dir {
        s.data_dir = d.to_path_buf();
    }
    s
}

/// Print check findings; true when any of them is a failure.
fn print_findings(findings: &[Finding]) -> bool {
    for f in findings {
        println!("  {:4} {}: {}", f.level.to_uppercase(), f.name, f.detail);
    }
    findings.iter().any(|f| f.level == "fail")
}

fn lint(conn: &Connection, settings: &Settings, board: &Edl) -> Result<Vec<Finding>> {
    check_edl(conn, board, &|path, ts| fingerprint(settings, path, ts))
}

fn chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// One stage over many assets: one bad asset must not stop the rest.
fn stage(label: &str, ids: &[String], f: impl Fn(&str) -> Result<()>) {
    for id in ids {
        if let Err(e) = f(id) {
            println!("{label} {id}: {e}");
        }
    }
    println!("{label}: {} asset(s)", ids.len());
}

fn pending(conn: &Connection, statuses: &[&str]) -> Result<Vec<String>> {
    let mut ids = Vec::new();
    for st in statuses {
        ids.extend(pending_assets(conn, st)?.into_iter().map(|a| a.id));
    }
    Ok(ids)
}

fn analyze_statuses(force: bool) -> &'static [&'static str] {
    if force { &["sampled", "analyzed", "cut", "organized"] } else { &["sampled"] }
}

fn audio_assets(conn: &Connection) -> Result<Vec<String>> {
    let mut stmt = conn.prepare("SELECT id FROM assets WHERE has_audio = 1 ORDER BY original_name")?;
    let ids = stmt.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    Ok(ids)
}

/// The folder's name as a catalog name, like the Python `re.sub(r"[^a-z0-9]+", "-", …)`.
fn folder_slug(folder: &Path) -> String {
    let name = std::fs::canonicalize(folder)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default()
        .to_lowercase();
    let dashed: String = name.chars().map(|c| if c.is_ascii_lowercase() || c.is_ascii_digit() { c } else { '-' }).collect();
    let slug = dashed.split('-').filter(|w| !w.is_empty()).collect::<Vec<_>>().join("-");
    if slug.is_empty() { "footage".into() } else { slug }
}

// --- rendering through autovid-engine -------------------------------------------------------

/// `autovid-engine` next to this program, else on PATH.
fn engine_exe() -> PathBuf {
    let name = format!("autovid-engine{}", std::env::consts::EXE_SUFFIX);
    std::env::current_exe().ok().map(|e| e.with_file_name(&name)).filter(|p| p.is_file()).unwrap_or_else(|| PathBuf::from(name))
}

/// Invalid cuts are refused before minutes of rendering produce a broken file.
fn validate(conn: &Connection, board: &Edl) -> Result<()> {
    let v = validate_edl(conn, board)?;
    if v.ok() {
        return Ok(());
    }
    let details: Vec<&str> = v.errors.iter().map(|e| e.message.as_str()).collect();
    Err(Error::new(format!("EDL failed validation: {}", details.join("; "))))
}

/// PATH with the FFmpeg 9.0 shared build first: the engine links its DLLs and would not start
/// (0xc0000135) outside `dev-env.cmd` without it.
fn engine_path_env() -> std::ffi::OsString {
    let dlls = autovid_core::config::repo_root().join(".deps").join("ffmpeg-9.0").join("bin");
    let rest = std::env::var_os("PATH").unwrap_or_default();
    std::env::join_paths(std::iter::once(dlls).chain(std::env::split_paths(&rest))).unwrap_or(rest)
}

fn run_engine(settings: &Settings, edl_id: &str, args: &[&OsStr]) -> Result<()> {
    let exe = engine_exe();
    let status = Command::new(&exe)
        .env("PATH", engine_path_env())
        .arg("--edl")
        .arg(edl_id)
        .arg("--data-dir")
        .arg(std::path::absolute(&settings.data_dir)?)
        .args(args)
        .status()
        .map_err(|e| {
            Error::new(format!(
                "could not start {}: {e} (build it with `cargo build --release -p autovid-engine` and put it \
                 next to autovid.exe or on PATH)",
                exe.display()
            ))
        })?;
    if status.success() { Ok(()) } else { Err(Error::new(format!("autovid-engine failed ({status})"))) }
}

/// Validate, render with the engine, return the MP4 path.
fn render_edl(conn: &Connection, settings: &Settings, board: &Edl) -> Result<PathBuf> {
    validate(conn, board)?;
    let dir = std::path::absolute(&settings.data_dir)?.join("renders").join(&board.id);
    std::fs::create_dir_all(&dir)?;
    let out = dir.join(format!("{}.mp4", slugify(&board.name, 6)));
    run_engine(settings, &board.id, &["render".as_ref(), "-o".as_ref(), out.as_os_str()])?;
    // the engine leaves its chunks next to the output
    let _ = std::fs::remove_dir_all(dir.join(".render-tmp"));
    Ok(out)
}

fn mmss(s: f64) -> String {
    format!("{}:{:04.1}", (s / 60.0).floor() as i64, s.rem_euclid(60.0))
}

// --- commands --------------------------------------------------------------------------------

#[expect(clippy::too_many_lines, reason = "one match arm per command, like cli.py")]
fn run(cli: Cli) -> Result<u8> {
    let data_dir = cli.data_dir.as_deref();
    match cli.command {
        Cmd::Run { folder, objective, name, music, recursive, no_recursive: _, force } => {
            let mut settings = Settings::load();
            settings.data_dir = data_dir.map_or_else(|| settings.data_dir.join(folder_slug(&folder)), Path::to_path_buf);
            let conn = db::connect(&settings.db_path())?;
            let shown = settings.data_dir.display();
            println!("catalog: {shown}  (use --data-dir {shown} with other commands)");

            let vlm = VlmClient::new(settings.clone());
            if vlm.configured() {
                // fail now, with the server's reason, not after the slow stages
                if let Err(e) = vlm.ping() {
                    println!("{e}");
                    return Ok(1);
                }
            } else {
                println!("No AUTOVID_VLM_API_KEY set: scene analysis will be left for manual review.");
            }

            let report = ingest_folder(&conn, &settings, &folder, recursive, None)?;
            println!(
                "ingest: {} added, {} unchanged, {} duplicates, {} failed",
                report.added.len(),
                report.skipped.len(),
                report.duplicates.len(),
                report.failed.len()
            );
            stage("sample", &pending(&conn, &["ingested"])?, |aid| sample_asset(&conn, &settings, aid).map(drop));
            let mut to_transcribe = Vec::new();
            for id in audio_assets(&conn)? {
                if force || !db::job_done(&conn, &id, "transcribe")? {
                    to_transcribe.push(id);
                }
            }
            stage("transcribe", &to_transcribe, |aid| transcribe_asset(&conn, &settings, aid).map(drop));
            let decisions = DecisionClient::new(settings.clone(), Some(&conn));
            stage("analyze", &pending(&conn, analyze_statuses(force))?, |aid| {
                analyze_asset(&conn, &settings, aid, &vlm, &decisions).map(drop)
            });

            let Some(objective) = objective else {
                println!("Add --objective \"…\" to write the story, check it and render a preview.");
                return Ok(0);
            };
            let music = music.map(std::path::absolute).transpose()?;
            let fp = |path: &str, ts: f64| fingerprint(&settings, path, ts);
            let (board, title) = match write_script(&conn, &vlm, &objective, &name, &fp, music.as_deref()) {
                Ok(done) => done,
                Err(e) => {
                    println!("story: {e}");
                    return Ok(1);
                }
            };
            println!("story \u{201c}{title}\u{201d}: EDL {}, {} items, {:.1}s", board.id, board.items.len(), board.duration_s());
            let failed = print_findings(&lint(&conn, &settings, &board)?);
            println!("preview: {}", render_edl(&conn, &settings, &board)?.display());
            Ok(u8::from(failed))
        }

        Cmd::Ingest { folder, recursive: _, no_recursive } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let report = ingest_folder(&conn, &settings, &folder, !no_recursive, None)?;
            let rows: Vec<Vec<String>> = [
                ("added", &report.added),
                ("duplicates", &report.duplicates),
                ("unchanged (skipped)", &report.skipped),
                ("failed", &report.failed),
            ]
            .into_iter()
            .map(|(label, items)| {
                let files = if items.is_empty() { "—".into() } else { items.iter().take(5).cloned().collect::<Vec<_>>().join("\n") };
                vec![label.into(), items.len().to_string(), files]
            })
            .collect();
            table::print("Ingest summary", &[("outcome", false), ("count", true), ("files", false)], &rows);
            Ok(0)
        }

        Cmd::Sample { asset_id, all: _ } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            // an explicit asset wins over --all
            let targets = match asset_id {
                Some(id) => vec![id],
                None => pending(&conn, &["ingested"])?,
            };
            if targets.is_empty() {
                println!("Nothing to sample (no ingested assets).");
                return Ok(0);
            }
            for aid in &targets {
                match sample_asset(&conn, &settings, aid) {
                    Ok(r) => println!("{aid}: {} scene changes, {} grid frames", r.scene_changes, r.grid_frames),
                    Err(e) => println!("{aid}: {e}"),
                }
            }
            Ok(0)
        }

        Cmd::Analyze { asset_id, all, force } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let targets = match asset_id {
                Some(id) if !all => vec![id],
                _ => pending(&conn, analyze_statuses(force))?,
            };
            if targets.is_empty() {
                println!("Nothing to analyze (no sampled assets).");
                return Ok(0);
            }
            let vlm = VlmClient::new(settings.clone());
            if !vlm.configured() {
                println!(
                    "No AUTOVID_VLM_API_KEY set — windows will be marked uncertain and flagged for review \
                     (decision layer still runs)."
                );
            } else if let Err(e) = vlm.ping() {
                // a bad key / model / parameter fails here, before any frame work
                println!("{e}");
                return Ok(1);
            }
            let decisions = DecisionClient::new(settings.clone(), Some(&conn));
            for aid in &targets {
                match analyze_asset(&conn, &settings, aid, &vlm, &decisions) {
                    Ok(r) => {
                        println!(
                            "{aid}: {} windows, {} dense frames, {} flagged, {} tokens",
                            r.windows,
                            r.dense_frames,
                            r.flagged,
                            r.prompt_tokens + r.completion_tokens
                        );
                        for note in &r.notes {
                            println!("  {note}");
                        }
                    }
                    Err(e) => println!("{aid}: {e}"),
                }
            }
            Ok(0)
        }

        Cmd::Cut { asset_id, all } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let targets = match asset_id {
                Some(id) if !all => vec![id],
                _ => pending(&conn, &["analyzed"])?,
            };
            if targets.is_empty() {
                println!("Nothing to cut (no analyzed assets).");
                return Ok(0);
            }
            let decisions = DecisionClient::new(settings.clone(), Some(&conn));
            for aid in &targets {
                match cut_asset(&conn, &settings, aid, &decisions) {
                    Ok(r) => println!(
                        "{aid}: {} windows → {} scenes ({} boundaries verified, {} refined), segments {} accepted / \
                         {} flagged / {} rejected, {} clips",
                        r.windows,
                        r.scenes,
                        r.boundaries_verified,
                        r.boundaries_refined,
                        r.segments_accepted,
                        r.segments_flagged,
                        r.segments_rejected,
                        r.clips_extracted
                    ),
                    Err(e) => println!("{aid}: {e}"),
                }
            }
            Ok(0)
        }

        Cmd::Organize { asset_id, all } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let targets = match asset_id {
                Some(id) if !all => vec![id],
                _ => pending(&conn, &["cut"])?,
            };
            if targets.is_empty() {
                println!("Nothing to organize (no cut assets).");
                return Ok(0);
            }
            for aid in &targets {
                match organize_asset(&conn, &settings, aid) {
                    Ok(r) => println!("{aid}: {} segments tagged", r.segments_tagged),
                    Err(e) => println!("{aid}: {e}"),
                }
            }
            Ok(0)
        }

        Cmd::Search { query } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let hits = search(&conn, &query, 50)?;
            if hits.is_empty() {
                println!("No matches.");
                return Ok(0);
            }
            let rows: Vec<Vec<String>> = hits
                .iter()
                .map(|h| {
                    let s = &h.segment;
                    let tags: Vec<String> = serde_json::from_str(&s.tags_json).unwrap_or_default();
                    vec![
                        s.id.to_string(),
                        format!("{:.1}–{:.1}s", s.start_s, s.end_s),
                        s.verdict.clone().filter(|v| !v.is_empty()).unwrap_or_else(|| "—".into()),
                        s.highlight_score.map_or_else(|| "—".into(), |v| format!("{v:.2}")),
                        s.description.clone(),
                        tags.join(", "),
                        if s.clip_path.as_deref().is_some_and(|c| !c.is_empty()) { "yes" } else { "no" }.into(),
                    ]
                })
                .collect();
            table::print(
                &format!("Search: '{query}' ({} hits)", hits.len()),
                &[("seg", true), ("span", false), ("verdict", false), ("score", true), ("description", false), ("tags", false), ("clip", false)],
                &rows,
            );
            Ok(0)
        }

        Cmd::Rename { segment_id, undo } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            if let Some(undo) = undo {
                undo_rename(&conn, undo)?;
                println!("Reverted rename #{undo}.");
                return Ok(0);
            }
            let Some(segment_id) = segment_id else {
                println!("Provide a SEGMENT_ID or --undo RENAME_ID.");
                return Ok(1);
            };
            let rename_id = apply_rename(&conn, segment_id)?;
            let new_path: String = conn.query_row("SELECT new_path FROM renames WHERE id = ?1", [rename_id], |r| r.get(0))?;
            println!("Renamed (journal #{rename_id}): {new_path}");
            Ok(0)
        }

        Cmd::Check { edl } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let row: Option<(String, String)> = rusqlite::OptionalExtension::optional(conn.query_row(
                "SELECT id, name FROM edls WHERE ?1 IS NULL OR id = ?1 OR name = ?1 ORDER BY updated_at DESC LIMIT 1",
                params![edl],
                |r| Ok((r.get(0)?, r.get(1)?)),
            ))?;
            let Some((id, name)) = row else {
                println!("{}", edl.map_or_else(|| "No EDLs yet.".into(), |e| format!("No EDL '{e}'.")));
                return Ok(1);
            };
            println!("{name} ({id})");
            Ok(u8::from(print_findings(&lint(&conn, &settings, &edl::load(&conn, &id)?)?)))
        }

        Cmd::Transcribe { asset_id, all } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let targets = match asset_id {
                Some(id) if !all => vec![id],
                _ => audio_assets(&conn)?,
            };
            if targets.is_empty() {
                println!("Nothing to transcribe (no assets with audio).");
                return Ok(0);
            }
            for (i, aid) in targets.iter().enumerate() {
                match transcribe_asset(&conn, &settings, aid) {
                    Ok(n) => println!("{aid} ({}/{}): {n} utterances", i + 1, targets.len()),
                    Err(e) => println!("{aid}: {e}"),
                }
            }
            Ok(0)
        }

        Cmd::Script { objective, name, music } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let music = music.map(std::path::absolute).transpose()?;
            let vlm = VlmClient::new(settings.clone());
            let fp = |path: &str, ts: f64| fingerprint(&settings, path, ts);
            let (board, title) = match write_script(&conn, &vlm, &objective, &name, &fp, music.as_deref()) {
                Ok(done) => done,
                Err(e) => {
                    println!("{e}");
                    return Ok(1);
                }
            };
            println!("EDL {} \u{201c}{title}\u{201d}: {} items, {:.1}s of footage", board.id, board.items.len(), board.duration_s());
            for (i, item) in board.items.iter().enumerate() {
                println!(
                    "  {:2}. {} {:6.1}–{:6.1}s  {}",
                    i + 1,
                    item.asset_id.chars().skip(2).take(6).collect::<String>(),
                    item.source_start,
                    item.source_end,
                    chars(&item.note, 100)
                );
            }
            println!("check");
            print_findings(&lint(&conn, &settings, &board)?);
            Ok(0)
        }

        Cmd::Storyboard { objective, duration, style, name } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let board = match storyboard::select_clips(&conn, &objective, duration, &style, &name, true) {
                Ok(b) => b,
                Err(e) => {
                    println!("{e}");
                    return Ok(1);
                }
            };
            println!(
                "EDL {}: {} items, {:.1}s (target {duration:.1}s) — edit via the web UI or the edls table, then render.",
                board.id,
                board.items.len(),
                board.duration_s()
            );
            for (i, item) in board.items.iter().enumerate() {
                println!(
                    "  {:2}. seg {} {:.1}–{:.1}s [{}→{}]",
                    i + 1,
                    item.clip_id,
                    item.source_start,
                    item.source_end,
                    item.transition_in,
                    item.transition_out
                );
            }
            Ok(0)
        }

        Cmd::Agent { objective, duration, style, name, plan_only } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let vlm = VlmClient::new(settings.clone());
            let (board_id, origin) =
                match autovid_storyboard::agent::generate_with_fallback(&conn, &vlm, &objective, duration, &style, &name) {
                    Ok(done) => done,
                    Err(e) => {
                        println!("{e}");
                        return Ok(1);
                    }
                };
            let (document, version) = doc::load_document(&conn, &board_id, None)?;
            println!(
                "Storyboard {board_id} v{version} (via {origin}): {} scenes, {:.1}s (target {duration:.1}s)",
                document.scenes.len(),
                document.duration_s()
            );
            for scene in &document.scenes {
                let span = scene.shots.first().map_or_else(
                    || "no shots".to_string(),
                    |s| format!("seg {} {:.1}-{:.1}s", s.segment_id, s.source_start, s.source_end),
                );
                let role = if scene.narrative_role.is_empty() { "—" } else { &scene.narrative_role };
                println!(
                    "  {:>4} [{role}] {}: {span}{}{}",
                    scene.id,
                    scene.title,
                    if scene.stale { " [stale]" } else { "" },
                    if scene.locked { " [locked]" } else { "" }
                );
            }
            if !document.missing_footage.is_empty() {
                println!("Missing footage the story asked for:");
                for m in &document.missing_footage {
                    println!("  - {m}");
                }
            }
            if plan_only {
                return Ok(0);
            }
            let board = match doc::compile_to_edl(&conn, &board_id) {
                Ok(b) => b,
                Err(e) => {
                    println!("Compile failed: {e}");
                    return Ok(1);
                }
            };
            println!(
                "EDL {}: {} items, {:.1}s — render it or fine-tune in the web UI.",
                board.id,
                board.items.len(),
                board.duration_s()
            );
            Ok(0)
        }

        Cmd::Boards => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let boards = doc::list_boards(&conn)?;
            if boards.is_empty() {
                println!("No storyboards yet — run `autovid agent`.");
                return Ok(0);
            }
            let rows: Vec<Vec<String>> = boards
                .into_iter()
                .map(|(b, versions)| vec![b.id, b.name, b.objective, b.style, b.status, versions.to_string(), b.updated_at])
                .collect();
            table::print(
                "Storyboards",
                &[("id", false), ("name", false), ("objective", false), ("style", false), ("status", false), ("ver", true), ("updated", false)],
                &rows,
            );
            Ok(0)
        }

        Cmd::Edls => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let mut stmt =
                conn.prepare("SELECT id, name, objective, style, target_duration_s, updated_at FROM edls ORDER BY updated_at DESC")?;
            let rows: Vec<Vec<String>> = stmt
                .query_map([], |r| {
                    Ok(vec![r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, format!("{:.0}", r.get::<_, f64>(4)?), r.get(5)?])
                })?
                .collect::<rusqlite::Result<_>>()?;
            if rows.is_empty() {
                println!("No EDLs yet.");
                return Ok(0);
            }
            table::print(
                "EDLs",
                &[("id", false), ("name", false), ("objective", false), ("style", false), ("target (s)", true), ("updated", false)],
                &rows,
            );
            Ok(0)
        }

        Cmd::Render { edl_id } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let board = edl::load(&conn, &edl_id)?;
            match render_edl(&conn, &settings, &board) {
                Ok(out) => {
                    println!("Rendered: {} ({:.1}s)", out.display(), board.duration_s());
                    Ok(0)
                }
                Err(e) => {
                    println!("{e}");
                    Ok(1)
                }
            }
        }

        Cmd::Preview { edl_id } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let board = edl::load(&conn, &edl_id)?;
            match validate(&conn, &board).and_then(|()| run_engine(&settings, &board.id, &["preview".as_ref()])) {
                Ok(()) => Ok(0),
                Err(e) => {
                    println!("{e}");
                    Ok(1)
                }
            }
        }

        Cmd::Serve { host, port } => {
            let settings = settings_for(data_dir);
            if host != "127.0.0.1" && host != "localhost" {
                println!("The review UI listens on 127.0.0.1 only (got --host {host}).");
                return Ok(1);
            }
            autovid_web::serve(settings, port)?; // prints "Serving review UI on …" itself
            Ok(0)
        }

        Cmd::Bench { ground_truth, name } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let truth: BTreeMap<String, Vec<f64>> = serde_json::from_str(&std::fs::read_to_string(&ground_truth)?)?;
            let decisions = DecisionClient::new(settings.clone(), Some(&conn));
            run_benchmark(&conn, &settings, &VlmClient::new(settings.clone()), Some(&decisions), &truth, &name)?;
            let md = settings.data_dir.join("bench").join(&name).join("report.md");
            println!("{}", std::fs::read_to_string(&md)?);
            println!("Full report: {}", md.with_extension("json").display());
            Ok(0)
        }

        Cmd::Approve { segment_id, reject } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let status = if reject { "rejected" } else { "approved" };
            let n = conn.execute("UPDATE segments SET review_status = ?1 WHERE id = ?2", params![status, segment_id])?;
            if n == 0 {
                println!("Unknown segment {segment_id}");
                return Ok(1);
            }
            println!("Segment {segment_id} → {status}");
            Ok(0)
        }

        Cmd::Musicvideo { music, objective, mode, style, name, render: _, plan_only } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let analysis = autovid_music::analyze_music(&settings, &music)?;
            println!(
                "{:.0} BPM, {} beats, {} sections, {:.1}s",
                analysis.tempo_bpm,
                analysis.beats.len(),
                analysis.sections.len(),
                analysis.duration_s
            );
            let decisions = DecisionClient::new(settings.clone(), Some(&conn));
            let board = planner::plan_music_video(&conn, &settings, &analysis, &objective, &mode, &style, &name, Some(&decisions))?;
            if board.items.is_empty() {
                println!("Planner produced no items — is the catalog populated?");
                return Ok(1);
            }
            println!(
                "EDL {}: {} cuts over {:.1}s of music (mode {})",
                board.id,
                board.items.len(),
                board.duration_s(),
                board.mode.as_deref().unwrap_or("None")
            );
            for (i, item) in board.items.iter().enumerate() {
                println!(
                    "  {:2}. {:5.1}–{:5.1}s ← seg {} {:.1}–{:.1}s [{}]",
                    i + 1,
                    item.timeline_start.unwrap_or_default(),
                    item.timeline_end.unwrap_or_default(),
                    item.clip_id,
                    item.source_start,
                    item.source_end,
                    item.beat_ref.as_deref().filter(|b| !b.is_empty()).unwrap_or("—")
                );
            }
            if plan_only {
                return Ok(0);
            }
            println!("Rendered: {}", render_edl(&conn, &settings, &board)?.display());
            Ok(0)
        }

        Cmd::Grade { edl_ids } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let decisions = DecisionClient::new(settings.clone(), Some(&conn));
            let tmp = std::env::temp_dir().join(format!("autovid-grade-{}", std::process::id()));
            std::fs::create_dir_all(&tmp)?;
            let result = grade(&conn, &settings, &decisions, &edl_ids, &tmp);
            let _ = std::fs::remove_dir_all(&tmp);
            result.map(|()| 0)
        }

        Cmd::Music { edl_id, song, peak, at, variants, render: _, plan_only } => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let board = edl::load(&conn, &edl_id)?;
            let spoken = autovid_music::spoken_items(&conn, &board.items)?;
            let analysis = autovid_music::analyze_music(&settings, &song)?;
            let heroes: Vec<i64> = if at.is_empty() {
                match autovid_music::pick_heroes(&VlmClient::new(settings.clone()), &board.items, &spoken, variants) {
                    Ok(h) => h.into_iter().map(|h| h as i64).collect(),
                    Err(e) => {
                        println!("{e}");
                        return Ok(1);
                    }
                }
            } else {
                at.iter().map(|n| n - 1).collect()
            };
            if heroes.iter().any(|&h| h < 0 || h as usize >= board.items.len()) {
                println!("--at must be 1–{}", board.items.len());
                return Ok(1);
            }
            let song_path = std::path::absolute(&song)?.display().to_string();
            for (n, &hero) in heroes.iter().enumerate() {
                let hero = hero as usize;
                let mut variant = Edl {
                    id: Edl::default().id,
                    name: format!("{}-music{}", board.name, n + 1),
                    created_at: None,
                    music_path: Some(song_path.clone()),
                    ..board.clone()
                };
                (variant.music_start_s, variant.music_offset_s) =
                    autovid_music::place_song(&mut variant.items, &spoken, &analysis, peak, hero, MIN_SHOT_S);
                edl::save(&conn, &mut variant)?;
                let hero_at: f64 = variant.items[..hero].iter().map(edl::EdlItem::span).sum();
                println!(
                    "EDL {} {}: peak on shot {} at {} ({}); song from {} comes in at {}",
                    variant.id,
                    variant.name,
                    hero + 1,
                    mmss(hero_at),
                    chars(&variant.items[hero].note, 60),
                    mmss(variant.music_offset_s),
                    mmss(variant.music_start_s)
                );
                if !plan_only {
                    match render_edl(&conn, &settings, &variant) {
                        Ok(out) => println!("  Rendered: {}", out.display()),
                        Err(e) => {
                            println!("{e}");
                            return Ok(1);
                        }
                    }
                }
            }
            Ok(0)
        }

        Cmd::App { port, browser: _, make_launcher } => {
            let settings = settings_for(data_dir);
            if make_launcher {
                let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map_or_default(PathBuf::from);
                println!("Launcher: {}", write_launcher_script(&home.join("Desktop"))?.display());
                return Ok(0);
            }
            autovid_web::launch(settings, port, true)?;
            Ok(0)
        }

        Cmd::Status => {
            let settings = settings_for(data_dir);
            let conn = db::connect(&settings.db_path())?;
            let mut stmt = conn.prepare(
                "SELECT a.id, a.original_name, a.status, a.duration_s, a.has_audio,
                        (SELECT COUNT(*) FROM scenes s WHERE s.asset_id = a.id) AS scenes,
                        (SELECT COUNT(*) FROM frames f WHERE f.asset_id = a.id) AS frames,
                        (SELECT COUNT(*) FROM segments g WHERE g.asset_id = a.id) AS segments
                 FROM assets a ORDER BY a.created_at",
            )?;
            let rows: Vec<Vec<String>> = stmt
                .query_map([], |r| {
                    Ok(vec![
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        format!("{:.1}", r.get::<_, f64>(3)?),
                        if r.get::<_, i64>(4)? != 0 { "yes" } else { "no" }.into(),
                        r.get::<_, i64>(5)?.to_string(),
                        r.get::<_, i64>(6)?.to_string(),
                        r.get::<_, i64>(7)?.to_string(),
                    ])
                })?
                .collect::<rusqlite::Result<_>>()?;
            table::print(
                &format!("Catalog ({} assets)", rows.len()),
                &[
                    ("asset", false),
                    ("name", false),
                    ("status", false),
                    ("dur (s)", true),
                    ("audio", false),
                    ("scenes", true),
                    ("frames", true),
                    ("segments", true),
                ],
                &rows,
            );
            Ok(0)
        }
    }
}

/// `grade`: d1 picks each shot's look from its middle frame; one call per distinct shot.
fn grade(conn: &Connection, settings: &Settings, decisions: &DecisionClient, edl_ids: &[String], tmp: &Path) -> Result<()> {
    let mut looks: HashMap<(String, u64, u64), (String, i64)> = HashMap::new();
    for edl_id in edl_ids {
        let mut board = edl::load(conn, edl_id)?;
        for (n, item) in board.items.iter_mut().enumerate() {
            let n = n + 1;
            let key = (item.asset_id.clone(), item.source_start.to_bits(), item.source_end.to_bits());
            if !looks.contains_key(&key) {
                let src: String = conn.query_row("SELECT path FROM assets WHERE id = ?1", [&item.asset_id], |r| r.get(0))?;
                let mid = f64::midpoint(item.source_start, item.source_end);
                let (_, frame) = autovid_media::frames::frame_at(settings, Path::new(&src), mid, &tmp.join(format!("{n}.jpg")), Some(768))?;
                let b64 = autovid_media::media::b64_jpeg(&frame, autovid_media::media::DEFAULT_MAX_WIDTH, autovid_media::media::DEFAULT_QUALITY)?;
                let context = if item.note.is_empty() { "a vlog shot" } else { &item.note };
                let v = decisions.decide_look(&item.asset_id, context, &b64)?;
                looks.insert(key.clone(), (v.look, v.exposure_level));
            }
            let (look, exposure) = looks[&key].clone();
            item.look = Some(look.clone());
            item.exposure = exposure;
            let fix = match exposure {
                0 => " (brighten)",
                2 => " (darken)",
                _ => "",
            };
            println!("  {n:2}. {look:<8}{fix:<11} {}", chars(&item.note, 70));
        }
        edl::save(conn, &mut board)?;
        let mut counts: Vec<(String, usize)> = Vec::new();
        for look in board.items.iter().filter_map(|i| i.look.clone()) {
            match counts.iter_mut().find(|(k, _)| *k == look) {
                Some(c) => c.1 += 1,
                None => counts.push((look, 1)),
            }
        }
        let counts: Vec<String> = counts.iter().map(|(k, v)| format!("{k} {v}")).collect();
        println!("EDL {} graded: {}", board.id, counts.join(", "));
    }
    Ok(())
}

/// A double-clickable Windows launcher for non-technical use: starts `autovid app` from this
/// program's folder.
fn write_launcher_script(dir: &Path) -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let script = dir.join("AutoVid.bat");
    let folder = exe.parent().unwrap_or(Path::new("."));
    std::fs::write(
        &script,
        format!("@echo off\r\ncd /d \"{}\"\r\nstart \"\" \"{}\" app\r\n", folder.display(), exe.display()),
    )?;
    Ok(script)
}
