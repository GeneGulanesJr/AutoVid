//! EDL lint (port of the Python app's `tests/test_check.py`; the CLI test belongs to the CLI task).

use std::collections::HashMap;
use std::path::PathBuf;

use autovid_core::db;
use autovid_core::edl::{Edl, EdlItem};
use autovid_script::{Finding, check_edl};
use rusqlite::{Connection, params};

struct Fixture {
    dir: PathBuf,
    conn: Connection,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture() -> Fixture {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "autovid-check-test-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let conn = db::connect(&dir.join("c.db")).unwrap();
    for n in 0..2 {
        conn.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s, fps, width, height, has_audio, ffprobe_json)
             VALUES (?,?,?,?,?,60,24,1920,1080,1,'{}')",
            params![format!("a{n}"), format!("s{n}"), "p", "p", format!("c{n}.mp4")],
        )
        .unwrap();
    }
    Fixture { dir, conn }
}

fn item(asset: &str, start: f64, end: f64, note: &str) -> EdlItem {
    let mut i = EdlItem::new(1, asset, start, end);
    i.note = note.into();
    i.audio = "clip".into();
    i
}

fn board(items: Vec<EdlItem>) -> Edl {
    Edl { items, ..Edl::default() }
}

fn by_name(findings: Vec<Finding>) -> HashMap<&'static str, Finding> {
    findings.into_iter().map(|f| (f.name, f)).collect()
}

fn check(c: &Connection, items: Vec<EdlItem>, fp: &dyn Fn(&str, f64) -> Option<u64>) -> Vec<Finding> {
    check_edl(c, &board(items), fp).unwrap()
}

#[test]
fn clean_cut_passes() {
    let f = fixture();
    let found = by_name(check(&f.conn, vec![item("a0", 0.0, 5.0, ""), item("a0", 10.0, 15.0, ""), item("a1", 0.0, 5.0, "x: [food] pancakes")], &|_, _| Some(0)));
    assert_eq!((found["replay"].level, found["look-alikes"].level), ("ok", "ok"));
    assert!(found["food share"].detail.starts_with("1 food shots = 5.0s (33%"), "{}", found["food share"].detail);
    assert_eq!(found["length"].detail, "3 items, 15.0s");
    assert!(found.values().all(|x| x.level != "fail"));
}

#[test]
fn replayed_footage_fails() {
    let f = fixture();
    let found = by_name(check(&f.conn, vec![item("a0", 0.0, 5.0, ""), item("a0", 3.0, 8.0, "")], &|_, _| None)); // 2 s of a0 plays twice
    assert_eq!(found["replay"].level, "fail");
    assert_eq!(found["replay"].detail, "2.00s of footage plays twice");
}

#[test]
fn lookalike_food_shots_fail_and_a_speech_heavy_cut_warns() {
    let f = fixture();
    let items = vec![item("a0", 0.0, 30.0, ""), item("a1", 0.0, 4.0, "b: [food] rice"), item("a1", 20.0, 24.0, "b: [food] fish")];
    let found = by_name(check(&f.conn, items, &|_, _| Some(0))); // identical frames
    assert_eq!(found["look-alikes"].level, "fail");
    assert_eq!(found["look-alikes"].detail, "1 pairs of food shots look the same, items [2, 3]");
    assert_eq!(found["food share"].level, "warn"); // 8 of 38 s = 21%
}

#[test]
fn tiny_clips_empty_edl_and_unknown_asset() {
    let f = fixture();
    let found = by_name(check(&f.conn, vec![item("a0", 0.0, 5.0, ""), item("a1", 0.0, 0.2, "")], &|_, _| None));
    assert_eq!(found["tiny clips"].level, "warn");
    assert_eq!(found["tiny clips"].detail, "items [2] are under 0.5s");
    assert_eq!(check(&f.conn, vec![], &|_, _| None)[0].level, "fail");
    let unknown = check(&f.conn, vec![item("nope", 0.0, 5.0, "")], &|_, _| None);
    assert_eq!(unknown.last().unwrap(), &Finding { level: "fail", name: "sources", detail: "unknown assets: nope".into() });
}

#[test]
fn timelapse_overuse_warns_and_mixed_formats_are_noted() {
    let f = fixture();
    // Python monkeypatches classify; here the recording times make a0 a timelapse (next clip 1 h later)
    for (id, at) in [("a0", "01:00:00"), ("a1", "02:00:00")] {
        let tags = serde_json::json!({"format": {"tags": {"creation_time": format!("2026-10-06T{at}Z")}}});
        f.conn.execute("UPDATE assets SET ffprobe_json = ? WHERE id = ?", params![tags.to_string(), id]).unwrap();
    }
    let found = by_name(check(&f.conn, vec![item("a0", 0.0, 40.0, "")], &|_, _| None)); // 40 of 60 s of a timelapse
    assert_eq!(found["timelapse"].level, "warn");
    assert_eq!(found["timelapse"].detail, "a0 is a timelapse and 40s of its 60s is used");
    assert!(!found.contains_key("formats"));
    f.conn.execute("UPDATE assets SET has_audio = 0 WHERE id = 'a1'", []).unwrap();
    let found = by_name(check(&f.conn, vec![item("a0", 0.0, 5.0, ""), item("a1", 0.0, 5.0, "")], &|_, _| None));
    assert_eq!(found["formats"].level, "info");
}
