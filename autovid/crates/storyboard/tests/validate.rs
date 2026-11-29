//! EDL validation: item-level issues, errors block render, warnings don't (port of
//! `tests/test_validate.py`).

mod common;

use autovid_core::edl::{Edl, EdlItem};
use autovid_storyboard::validate::validate_edl;
use common::*;
use rusqlite::Connection;

fn conn() -> (Connection, std::path::PathBuf) {
    let dir = tmp_dir();
    let src = touch(&dir, "src.mp4");
    let c = connect(&dir);
    seed_asset(&c, "a1", 30.0, Some(&src));
    (c, dir)
}

fn item(clip_id: i64, start: f64, end: f64, asset: &str) -> EdlItem {
    EdlItem::new(clip_id, asset, start, end)
}

fn edl(items: Vec<EdlItem>, target: f64) -> Edl {
    Edl { items, target_duration_s: target, ..Edl::default() }
}

fn codes(v: &[autovid_storyboard::validate::ValidationIssue]) -> Vec<&str> {
    v.iter().map(|i| i.code.as_str()).collect()
}

#[test]
fn valid_board_passes() {
    let (c, _) = conn();
    seed_segment(&c, "a1", 1, 0.0, 10.0);
    let v = validate_edl(&c, &edl(vec![item(1, 0.0, 5.0, "a1")], 5.0)).unwrap();
    assert!(v.ok(), "{:?}", v.errors);
}

#[test]
fn empty_and_unknown_segment_are_errors() {
    let (c, _) = conn();
    let v = validate_edl(&c, &edl(vec![], 0.0)).unwrap();
    assert!(!v.ok() && v.errors[0].code == "empty");
    let v = validate_edl(&c, &edl(vec![item(99, 0.0, 5.0, "a1")], 0.0)).unwrap();
    assert!(codes(&v.errors).contains(&"missing_segment"));
    assert_eq!(v.errors[0].message, "item 1 references unknown segment 99");
}

#[test]
fn bad_range_and_beyond_asset_block() {
    let (c, dir) = conn();
    let short = touch(&dir, "short.mp4");
    seed_asset(&c, "a_short", 10.0, Some(&short));
    seed_segment(&c, "a_short", 1, 0.0, 10.0);
    let v = validate_edl(&c, &edl(vec![item(1, 5.0, 2.0, "a_short")], 0.0)).unwrap();
    assert!(codes(&v.errors).contains(&"bad_range"));
    let v = validate_edl(&c, &edl(vec![item(1, 0.0, 20.0, "a_short")], 0.0)).unwrap();
    assert!(codes(&v.errors).contains(&"beyond_asset"));
}

#[test]
fn beyond_segment_warns_but_renders() {
    // Items may cut outside the scene span (the source file is what gets cut) — provenance drift
    // is a warning, not a blocker.
    let (c, _) = conn();
    seed_segment(&c, "a1", 1, 10.0, 20.0);
    let v = validate_edl(&c, &edl(vec![item(1, 8.0, 12.0, "a1")], 0.0)).unwrap();
    assert!(v.ok());
    assert!(codes(&v.warnings).contains(&"beyond_segment"));
}

#[test]
fn timeline_overlap_errors_gap_warns() {
    let (c, _) = conn();
    seed_segment(&c, "a1", 1, 0.0, 10.0);
    seed_segment(&c, "a1", 2, 0.0, 10.0);
    let placed = |clip, ts, te| EdlItem { timeline_start: Some(ts), timeline_end: Some(te), ..item(clip, 0.0, 5.0, "a1") };
    let mut items = vec![placed(1, 0.0, 5.0), placed(2, 4.0, 9.0)]; // overlap
    let v = validate_edl(&c, &edl(items.clone(), 0.0)).unwrap();
    assert!(codes(&v.errors).contains(&"overlap"));

    items[1].timeline_start = Some(6.5);
    let v = validate_edl(&c, &edl(items, 0.0)).unwrap();
    assert!(v.ok());
    assert!(codes(&v.warnings).contains(&"gap"));
}

#[test]
fn mixed_resolution_and_fps_warn_because_the_renderer_conforms() {
    let (c, dir) = conn();
    let src = touch(&dir, "src2.mp4");
    seed_asset_with(&c, "a2", 30.0, 320, 240, 12.0, Some(&src));
    seed_segment(&c, "a1", 1, 0.0, 10.0);
    seed_segment(&c, "a2", 2, 0.0, 10.0);
    let board = edl(vec![item(1, 0.0, 5.0, "a1"), item(2, 0.0, 5.0, "a2")], 0.0);
    let v = validate_edl(&c, &board).unwrap();
    assert!(v.ok(), "mixed resolutions render fine: clips are conformed to the majority size");
    assert!(codes(&v.warnings).contains(&"mixed_resolution"));

    c.execute("UPDATE assets SET width=160, height=120, fps=30 WHERE id='a2'", []).unwrap();
    let v = validate_edl(&c, &board).unwrap();
    assert!(v.ok());
    assert!(codes(&v.warnings).contains(&"mixed_fps"));
}

#[test]
fn mixed_audio_warns() {
    // Audio and silent sources are joined by adding silence at render time — a warning.
    let (c, dir) = conn();
    let silent = touch(&dir, "silent.mp4");
    seed_asset(&c, "a_silent", 30.0, Some(&silent));
    c.execute("UPDATE assets SET has_audio = 1 WHERE id = 'a1'", []).unwrap();
    seed_segment(&c, "a1", 1, 0.0, 10.0);
    seed_segment(&c, "a_silent", 2, 0.0, 10.0);
    let board = edl(vec![item(1, 0.0, 5.0, "a1"), item(2, 0.0, 5.0, "a_silent")], 0.0);
    let v = validate_edl(&c, &board).unwrap();
    assert!(v.ok() && codes(&v.warnings).contains(&"mixed_audio"));

    c.execute("UPDATE assets SET has_audio = 1 WHERE id = 'a_silent'", []).unwrap();
    let v = validate_edl(&c, &board).unwrap();
    assert!(v.ok(), "{:?}", v.errors);
    assert!(!codes(&v.warnings).contains(&"mixed_audio"));
}

#[test]
fn target_overshoot_warns() {
    let (c, _) = conn();
    seed_segment(&c, "a1", 1, 0.0, 30.0);
    let v = validate_edl(&c, &edl(vec![item(1, 0.0, 15.0, "a1")], 10.0)).unwrap();
    assert!(v.ok());
    assert!(codes(&v.warnings).contains(&"over_target"));
    assert_eq!(v.warnings[0].message, "duration 15.0s exceeds the 10.0s target beyond the 1.2× tolerance");
}

#[test]
fn missing_source_blocks() {
    let (c, _) = conn();
    seed_asset(&c, "a_gone", 30.0, Some("C:/definitely/not/here.mp4"));
    seed_segment(&c, "a_gone", 1, 0.0, 10.0);
    let v = validate_edl(&c, &edl(vec![item(1, 0.0, 5.0, "a_gone")], 0.0)).unwrap();
    assert!(codes(&v.errors).contains(&"missing_source"));
}
