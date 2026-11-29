//! The `autovid` binary end to end (ports of `test_run.py` and the CLI test of `test_check.py`), on
//! temp catalogs with no model keys: heuristic decisions, no VLM, nothing reachable but localhost.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use autovid_core::config::Settings;
use autovid_core::edl::{self, Edl, EdlItem};
use rusqlite::{Connection, params};

fn tmp_dir() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("autovid-cli-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The binary with every key blanked (the env wins over any `.env`) and unreachable endpoints.
fn autovid(cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_autovid"));
    cmd.current_dir(cwd)
        .env("AUTOVID_DECISION_MODE", "heuristic")
        .env("AUTOVID_VLM_API_KEY", "")
        .env("AUTOVID_LIQUID_API_KEY", "")
        .env("AUTOVID_VLM_BASE_URL", "http://127.0.0.1:9")
        .env("AUTOVID_LIQUID_BASE_URL", "http://127.0.0.1:9")
        .env("AUTOVID_VLM_MAX_RETRIES", "0")
        .env("AUTOVID_WHISPERCPP_DIR", cwd.join("no-whisper"))
        .env("AUTOVID_DATA_DIR", cwd.join("default-catalog"))
        .args(args);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn code(out: &Output) -> i32 {
    out.status.code().unwrap()
}

fn connect(cat: &Path) -> Connection {
    autovid_core::db::connect(&cat.join("autovid.db")).unwrap()
}

fn seed_asset(conn: &Connection, id: &str, path: &str) {
    conn.execute(
        "INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s, fps, width, height, has_audio,
                             ffprobe_json) VALUES (?1, ?2, ?3, ?3, ?4, 60, 24, 1920, 1080, 1, '{}')",
        params![id, format!("s-{id}"), path, format!("{id}.mp4")],
    )
    .unwrap();
}

fn item(asset: &str, start: f64, end: f64) -> EdlItem {
    EdlItem { audio: "clip".into(), ..EdlItem::new(1, asset, start, end) }
}

/// A 2 s synthetic clip with a tone, like the Python tests' `make_video`.
fn make_video(path: &Path) {
    let ffmpeg = autovid_core::ffmpeg::ffmpeg_path(&Settings::default()).unwrap();
    let out = Command::new(ffmpeg)
        .args(["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=2:size=160x120:rate=12"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=2"])
        .args(["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest"])
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn check_exits_nonzero_on_a_defect() {
    let dir = tmp_dir();
    let cat = dir.join("cat");
    let conn = connect(&cat);
    seed_asset(&conn, "a0", "p");
    edl::save(&conn, &mut Edl { name: "bad".into(), items: vec![item("a0", 0.0, 5.0), item("a0", 2.0, 7.0)], ..Edl::default() }).unwrap();
    let out = autovid(&dir, &["check", "bad", "--data-dir", cat.to_str().unwrap()], &[]);
    let t = text(&out);
    assert_eq!(code(&out), 1, "{t}");
    assert!(t.contains("replay") && t.contains("FAIL"), "{t}");

    let none = autovid(&dir, &["check", "nope", "--data-dir", cat.to_str().unwrap()], &[]);
    assert_eq!(code(&none), 1);
    assert!(text(&none).contains("No EDL 'nope'."));
}

#[test]
fn run_does_every_stage_once_and_a_second_run_resumes_with_nothing_to_do() {
    let dir = tmp_dir();
    let folder = dir.join("My Footage");
    std::fs::create_dir_all(&folder).unwrap();
    make_video(&folder.join("clip.mp4"));
    let cat = dir.join("cat");
    let args = ["run", folder.to_str().unwrap(), "--data-dir", cat.to_str().unwrap()];

    let first = autovid(&dir, &args, &[]);
    let t = text(&first);
    assert_eq!(code(&first), 0, "{t}");
    assert!(t.contains("No AUTOVID_VLM_API_KEY set"), "{t}");
    assert!(t.contains("ingest: 1 added, 0 unchanged, 0 duplicates, 0 failed"), "{t}");
    assert!(t.contains("sample: 1 asset(s)") && t.contains("analyze: 1 asset(s)"), "{t}");
    // no whisper.cpp here: the asset's error is printed and the run goes on
    assert!(t.contains("transcribe: 1 asset(s)") && t.contains("whisper.cpp backend missing"), "{t}");
    assert!(t.contains("Add --objective"), "{t}");

    let second = text(&autovid(&dir, &args, &[]));
    assert!(second.contains("ingest: 0 added, 1 unchanged"), "{second}");
    assert!(second.contains("sample: 0 asset(s)") && second.contains("analyze: 0 asset(s)"), "{second}");

    let forced = text(&autovid(&dir, &[&args[..], &["--force"]].concat(), &[]));
    assert!(forced.contains("analyze: 1 asset(s)"), "{forced}"); // --force redoes it

    let status = text(&autovid(&dir, &["status", "--data-dir", cat.to_str().unwrap()], &[]));
    assert!(status.contains("Catalog (1 assets)") && status.contains("clip.mp4"), "{status}");
}

#[test]
fn run_stops_before_any_slow_stage_when_the_vlm_check_fails() {
    let dir = tmp_dir();
    let folder = dir.join("footage");
    std::fs::create_dir_all(&folder).unwrap();
    make_video(&folder.join("clip.mp4"));
    let cat = dir.join("cat");
    let out = autovid(&dir, &["run", folder.to_str().unwrap(), "--data-dir", cat.to_str().unwrap()], &[("AUTOVID_VLM_API_KEY", "k")]);
    let t = text(&out);
    assert_eq!(code(&out), 1, "{t}");
    assert!(t.contains("VLM check failed"), "{t}");
    let n: i64 = connect(&cat).query_row("SELECT COUNT(*) FROM assets", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 0); // nothing ingested
}

#[test]
fn run_defaults_the_catalog_to_a_folder_named_subdirectory() {
    let dir = tmp_dir();
    let folder = dir.join("My Footage");
    std::fs::create_dir_all(&folder).unwrap();
    let root = dir.join("root");
    let out = autovid(&dir, &["run", folder.to_str().unwrap()], &[("AUTOVID_DATA_DIR", root.to_str().unwrap())]);
    assert_eq!(code(&out), 0, "{}", text(&out));
    assert!(root.join("my-footage").join("autovid.db").exists());
}

#[test]
fn grade_picks_a_look_per_shot_and_saves_it() {
    let dir = tmp_dir();
    let video = dir.join("v.mp4");
    make_video(&video);
    let cat = dir.join("cat");
    let conn = connect(&cat);
    seed_asset(&conn, "a0", video.to_str().unwrap());
    let mut board = Edl { name: "g".into(), items: vec![item("a0", 0.0, 1.0), item("a0", 0.0, 1.0)], ..Edl::default() };
    edl::save(&conn, &mut board).unwrap();
    let out = autovid(&dir, &["grade", &board.id, "--data-dir", cat.to_str().unwrap()], &[]);
    let t = text(&out);
    assert_eq!(code(&out), 0, "{t}");
    assert!(t.contains(&format!("EDL {} graded: overcast 2", board.id)), "{t}"); // heuristic look
    let saved = edl::load(&conn, &board.id).unwrap();
    assert_eq!(saved.items[0].look.as_deref(), Some("overcast"));
    // one decision per distinct shot
    let calls: i64 = conn.query_row("SELECT COUNT(*) FROM decisions WHERE tool = 'decision_shot_look'", [], |r| r.get(0)).unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn music_at_saves_a_variation_and_leaves_the_original() {
    let dir = tmp_dir();
    let song = dir.join("song.wav");
    let ffmpeg = autovid_core::ffmpeg::ffmpeg_path(&Settings::default()).unwrap();
    let made = Command::new(ffmpeg).args(["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=40"]).arg(&song).output().unwrap();
    assert!(made.status.success());
    let cat = dir.join("cat");
    let conn = connect(&cat);
    seed_asset(&conn, "a0", "p");
    let mut board = Edl { name: "cut".into(), items: (0..6).map(|k| item("a0", f64::from(k) * 5.0, f64::from(k) * 5.0 + 5.0)).collect(), ..Edl::default() };
    edl::save(&conn, &mut board).unwrap();
    let args = ["music", &board.id, "song.wav", "--peak", "0:25", "--at", "4", "--plan-only", "--data-dir", cat.to_str().unwrap()];
    let out = autovid(&dir, &args, &[]);
    let t = text(&out);
    assert_eq!(code(&out), 0, "{t}");
    assert!(t.contains("cut-music1: peak on shot 4 at 0:15.0"), "{t}");
    let n: i64 = conn.query_row("SELECT COUNT(*) FROM edls", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 2);
    assert_eq!(edl::load(&conn, &board.id).unwrap(), board); // the original is untouched

    let bad = autovid(&dir, &["music", &board.id, "song.wav", "--peak", "25", "--at", "9", "--plan-only", "--data-dir", cat.to_str().unwrap()], &[]);
    assert_eq!(code(&bad), 1);
    assert!(text(&bad).contains("--at must be 1–6"));
}

#[test]
fn render_refuses_an_invalid_edl() {
    let dir = tmp_dir();
    let cat = dir.join("cat");
    let conn = connect(&cat);
    seed_asset(&conn, "a0", "missing.mp4");
    let mut board = Edl { items: vec![item("a0", 3.0, 1.0)], ..Edl::default() };
    edl::save(&conn, &mut board).unwrap();
    let out = autovid(&dir, &["render", &board.id, "--data-dir", cat.to_str().unwrap()], &[]);
    let t = text(&out);
    assert_eq!(code(&out), 1, "{t}");
    assert!(t.contains("EDL failed validation"), "{t}");
}

#[test]
fn small_commands_keep_their_messages_and_exit_codes() {
    let dir = tmp_dir();
    let cat = dir.join("cat");
    let d = cat.to_str().unwrap();
    let run = |args: &[&str]| {
        let out = autovid(&dir, &[args, &["--data-dir", d]].concat(), &[]);
        (code(&out), text(&out))
    };
    assert_eq!(run(&["edls"]), (0, "No EDLs yet.\n".into()));
    assert_eq!(run(&["boards"]).1, "No storyboards yet — run `autovid agent`.\n");
    assert_eq!(run(&["check"]), (1, "No EDLs yet.\n".into()));
    assert_eq!(run(&["search", "drone"]), (0, "No matches.\n".into()));
    assert_eq!(run(&["approve", "999"]), (1, "Unknown segment 999\n".into()));
    assert_eq!(run(&["rename"]), (1, "Provide a SEGMENT_ID or --undo RENAME_ID.\n".into()));
    assert_eq!(run(&["sample"]), (0, "Nothing to sample (no ingested assets).\n".into()));
    assert_eq!(run(&["storyboard", "x"]).0, 1); // no accepted segments
    assert_eq!(run(&["render", "nope"]).0, 1);
    std::fs::write(dir.join("song.mp3"), b"").unwrap();
    let (rc, out) = run(&["music", "e", "song.mp3", "--peak", "x:y"]);
    assert!(rc == 2 && out.contains("not a time"), "{out}"); // bad --peak is a usage error
    assert_eq!(run(&["ingest", "no-such-folder"]).0, 2);
}
