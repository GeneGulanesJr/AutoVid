//! Catalog selection (port of the selection tests in `tests/test_storyboard.py`). The Python
//! fixture runs ingest → sample → analyze → cut on a 3-scene clip; here the resulting catalog
//! rows are seeded directly: three accepted 3 s segments and their 3 s analysis windows.

mod common;

use autovid_core::edl;
use autovid_storyboard::storyboard::*;
use common::*;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

fn analysis() -> Value {
    json!({"description": "market scene", "activity": "walking", "objects": ["stalls"], "foods": [],
           "environment": "market", "camera_motion": "static", "highlight_score": 0.8, "uncertainty": 0.1,
           "continues_previous": false})
}

fn catalog() -> Connection {
    let dir = tmp_dir();
    let c = connect(&dir);
    c.execute(
        "INSERT INTO assets (id, sha256, path, original_path, original_name, status, duration_s, width, height, fps)
         VALUES ('a_ms', 'h', 'ms.mp4', 'ms.mp4', 'ms.mp4', 'organized', 9.0, 160, 120, 12)",
        [],
    )
    .unwrap();
    for (i, start) in [0.0, 3.0, 6.0].into_iter().enumerate() {
        seed_segment_with(&c, "a_ms", i as i64 + 1, start, start + 3.0, "market scene", &["walking", "stalls", "market"], 0.8);
        c.execute(
            "INSERT INTO analyses (asset_id, window_start, window_end, provider, model, response_json)
             VALUES ('a_ms', ?1, ?2, 'vlm', 'test', ?3)",
            params![start, start + 3.0, analysis().to_string()],
        )
        .unwrap();
    }
    c
}

fn duration(e: &edl::Edl) -> f64 {
    e.duration_s()
}

#[test]
fn selection_respects_target_duration() {
    let c = catalog();
    let board = select_clips(&c, "short teaser", 6.0, "cinematic", "teaser", true).unwrap();
    assert!(duration(&board) <= 6.0 * 1.2);
    assert!((1..=2).contains(&board.items.len()));
    assert_eq!(edl::load(&c, &board.id).unwrap().id, board.id); // persisted
}

#[test]
fn selection_uses_everything_when_pool_is_small() {
    let c = catalog();
    let board = select_clips(&c, "long recap", 120.0, DEFAULT_STYLE, "recap", true).unwrap();
    assert_eq!(board.items.len(), 3); // pool exhausted (3×3 s), within tolerance rules
}

#[test]
fn selection_shape_open_earliest_close_strongest() {
    let c = catalog();
    // Give each segment a distinct highlight; the last one becomes the closer.
    for (id, score) in [(1, 0.5), (2, 0.3), (3, 0.9)] {
        c.execute("UPDATE segments SET highlight_score = ?1 WHERE id = ?2", params![score, id]).unwrap();
    }
    let board = select_clips(&c, "shaped", 9.0, DEFAULT_STYLE, "shaped", true).unwrap();
    let min_start = board.items.iter().map(|i| i.source_start).fold(f64::INFINITY, f64::min);
    assert_eq!(board.items[0].source_start, min_start); // earliest source opens…
    assert_eq!(board.items.last().unwrap().clip_id, 3); // …and the strongest highlight closes
}

#[test]
fn selection_requires_accepted_segments() {
    let c = connect(&tmp_dir()); // empty catalog
    let err = select_clips(&c, "x", 10.0, DEFAULT_STYLE, "rough-cut", true).unwrap_err();
    assert!(err.to_string().contains("no accepted segments"));
}

#[test]
fn candidates_exclude_pending_review() {
    let c = catalog();
    c.execute("UPDATE segments SET review_status = 'pending' WHERE start_s = 0.0", []).unwrap();
    assert!(load_candidates(&c).unwrap().iter().all(|c| c.start_s > 0.0));
}

#[test]
fn human_approval_makes_flagged_segment_eligible() {
    // The fallback path: needs_evidence + human approval → storyboard-eligible.
    let c = catalog();
    c.execute("UPDATE segments SET verdict = 'needs_evidence', review_status = 'pending' WHERE start_s = 0.0", []).unwrap();
    assert!(load_candidates(&c).unwrap().iter().all(|c| c.start_s > 0.0));
    c.execute("UPDATE segments SET review_status = 'approved' WHERE start_s = 0.0", []).unwrap();
    let mut starts: Vec<f64> = load_candidates(&c).unwrap().iter().map(|c| c.start_s).collect();
    starts.sort_by(f64::total_cmp);
    assert_eq!(starts, [0.0, 3.0, 6.0]);
}

#[test]
fn budget_counts_trimmed_length_not_source_length() {
    // A long segment is trimmed to the style's max, so it must not eat the whole budget.
    let c = catalog();
    c.execute("UPDATE segments SET end_s = start_s + 100 WHERE start_s = (SELECT MIN(start_s) FROM segments)", []).unwrap();
    let board = select_clips(&c, "recap", 20.0, "social", "rough-cut", true).unwrap();
    assert_eq!(board.items.len(), 3); // 8 s (trimmed) + 3 s + 3 s still under the 20 s target
}

fn set_analyses(c: &Connection, edits: &[(&str, &[&str], f64)]) {
    let ids: Vec<i64> = c
        .prepare("SELECT id FROM analyses ORDER BY window_start")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    for (id, (desc, foods, score)) in ids.into_iter().zip(edits) {
        let mut body = analysis();
        body["description"] = json!(desc);
        body["foods"] = json!(foods);
        body["highlight_score"] = json!(score);
        c.execute("UPDATE analyses SET response_json = ?1 WHERE id = ?2", params![body.to_string(), id]).unwrap();
    }
}

#[test]
fn food_style_one_beat_per_dish_in_meal_order() {
    let c = catalog();
    set_analyses(&c, &[("market scene", &["pork dumplings"], 0.5), ("market scene", &["noodles"], 0.5), ("market scene", &["dumpling", "tea"], 0.9)]);
    let board = select_clips(&c, "food crawl", 30.0, "food", "rough-cut", true).unwrap();
    // "pork dumplings" folds into "dumpling"; its best window also shows tea, so they share one shot.
    let mut notes: Vec<String> = board.items.iter().map(|i| i.note.to_lowercase()).collect();
    notes.sort();
    assert_eq!(notes, ["dumpling + tea", "noodles"]);
    let starts: Vec<f64> = board.items.iter().map(|i| i.source_start).collect();
    assert!(starts.windows(2).all(|w| w[0] <= w[1]));
    assert!(board.items.iter().all(|i| i.audio == "clip"));
}

#[test]
fn food_style_ignores_dishes_printed_on_a_menu() {
    let c = catalog();
    set_analyses(&c, &[("menu board with dishes", &["pizza"], 0.8), ("eating", &["noodles"], 0.8), ("eating", &["tea"], 0.8)]);
    let board = select_clips(&c, "food crawl", 30.0, "food", "rough-cut", true).unwrap();
    let mut notes: Vec<&str> = board.items.iter().map(|i| i.note.as_str()).collect();
    notes.sort_unstable();
    assert_eq!(notes, ["noodles", "tea"]);
}
