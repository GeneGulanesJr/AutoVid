//! Storyboard document: versioned persistence, script-stale propagation, compile → EDL,
//! deterministic fallback (port of `tests/test_board.py`).

mod common;

use autovid_core::edl::{Edl, EdlItem};
use autovid_storyboard::doc::*;
use common::*;
use rusqlite::Connection;

fn conn() -> Connection {
    let dir = tmp_dir();
    let src = touch(&dir, "src.mp4");
    let c = connect(&dir);
    seed_asset(&c, "a1", 30.0, Some(&src));
    seed_segment(&c, "a1", 1, 0.0, 10.0);
    seed_segment(&c, "a1", 2, 10.0, 20.0);
    c
}

fn doc(beat2: Option<&str>) -> StoryboardDocument {
    StoryboardDocument {
        scenes: vec![
            StoryboardScene {
                id: "s1".into(),
                title: "Open".into(),
                narrative_role: "hook".into(),
                beat_id: Some("b1".into()),
                shots: vec![SceneShot::new(1, "a1", 0.0, 4.0)],
                est_duration_s: 4.0,
                ..Default::default()
            },
            StoryboardScene {
                id: "s2".into(),
                title: "Close".into(),
                narrative_role: "resolution".into(),
                beat_id: beat2.map(str::to_string),
                shots: vec![SceneShot { transition_out: "fade".into(), ..SceneShot::new(2, "a1", 10.0, 15.0) }],
                est_duration_s: 5.0,
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

fn script(board_id: &str) -> ScriptDocument {
    let beat = |id: &str, role: &str, narration: &str| ScriptBeat {
        id: id.into(),
        role: role.into(),
        narration: narration.into(),
        ..Default::default()
    };
    ScriptDocument {
        storyboard_id: board_id.into(),
        title: "Test".into(),
        synopsis: "A test.".into(),
        beats: vec![beat("b1", "hook", "hello"), beat("b2", "resolution", "bye")],
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn create(c: &Connection, name: &str, objective: &str, style: &str, target: f64, mut d: StoryboardDocument, mut s: ScriptDocument, origin: &str) -> String {
    create_board(c, name, objective, style, target, &mut d, &mut s, None, None, origin, None).unwrap()
}

#[test]
fn create_load_and_version_history() {
    let c = conn();
    let id = create(&c, "test", "obj", "cinematic", 9.0, doc(Some("b2")), script(""), "agent");
    let row = get_board(&c, &id).unwrap();
    assert!(row.status == "draft" && row.current_version == 1);

    let (mut d, v1) = load_document(&c, &id, None).unwrap();
    assert!(v1 == 1 && d.scenes.len() == 2);
    let s = load_script(&c, &id).unwrap().unwrap();
    assert_eq!(s.beats.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(), ["b1", "b2"]);

    d.scenes.reverse();
    assert_eq!(save_document(&c, &id, &mut d, "user_edit", Some("reorder")).unwrap(), 2);
    let ids = |d: &StoryboardDocument| d.scenes.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&load_document(&c, &id, None).unwrap().0), ["s2", "s1"]);
    // history intact: v1 still loads with the original order
    let (old, v) = load_document(&c, &id, Some(1)).unwrap();
    assert!(v == 1 && ids(&old) == ["s1", "s2"]);
    let versions: Vec<(i64, String)> = list_versions(&c, &id).unwrap().into_iter().map(|r| (r.version, r.origin)).collect();
    assert_eq!(versions, [(1, "agent".to_string()), (2, "user_edit".to_string())]);

    // restore = a new version with the old content
    assert_eq!(restore_version(&c, &id, 1).unwrap(), 3);
    assert_eq!(ids(&load_document(&c, &id, None).unwrap().0), ["s1", "s2"]);
    assert_eq!(list_boards(&c).unwrap()[0].1, 3);
    assert!(load_document(&c, &id, Some(9)).unwrap_err().to_string().contains("has no version 9"));
    set_status(&c, &id, "approved").unwrap();
    assert_eq!(get_board(&c, &id).unwrap().status, "approved");
    assert!(set_status(&c, &id, "done").is_err());
    assert!(get_board(&c, "nope").unwrap_err().to_string().contains("Unknown storyboard 'nope'"));
}

#[test]
fn script_edit_marks_dependent_scenes_stale() {
    let c = conn();
    let id = create(&c, "test", "", "", 0.0, doc(Some("b2")), script(""), "planner");
    let mut s = load_script(&c, &id).unwrap().unwrap();
    s.beats[0].narration = "changed narration".into();
    save_script(&c, &s, true).unwrap();

    let (d, _) = load_document(&c, &id, None).unwrap();
    assert!(d.scenes[0].stale); // illustrates the changed beat
    assert!(!d.scenes[1].stale); // untouched beat
    let versions = list_versions(&c, &id).unwrap();
    assert_eq!(versions.last().unwrap().origin, "script_edit");
    assert_eq!(versions.last().unwrap().note.as_deref(), Some("script changed for beats ['b1']"));
}

#[test]
fn compile_to_edl_and_recompile_keeps_id() {
    let c = conn();
    let id = create(&c, "my-cut", "obj", "cinematic", 9.0, doc(Some("b2")), script(""), "planner");
    let board = compile_to_edl(&c, &id).unwrap();
    assert_eq!(board.storyboard_id.as_deref(), Some(id.as_str()));
    assert_eq!(board.items.iter().map(|i| i.clip_id).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(board.items[0].timeline_start, Some(0.0));
    assert_eq!(board.items[1].timeline_start, Some(4.0));
    assert_eq!(board.items[1].timeline_end, Some(9.0));
    assert_eq!(board.items[1].transition_out, "fade"); // the scene's exit transition
    assert_eq!(board.items[1].note, "Close");

    let again = compile_to_edl(&c, &id).unwrap();
    assert_eq!(again.id, board.id); // re-compile updates, not duplicates
    let n: i64 = c.query_row("SELECT COUNT(*) FROM edls", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 1);
}

#[test]
fn compile_rejects_out_of_asset_ranges() {
    let c = conn();
    let d = StoryboardDocument {
        scenes: vec![StoryboardScene {
            id: "s1".into(),
            shots: vec![SceneShot::new(1, "a1", 0.0, 99.0)],
            est_duration_s: 99.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let id = create(&c, "bad", "", "", 0.0, d, ScriptDocument::default(), "planner");
    assert!(compile_to_edl(&c, &id).unwrap_err().to_string().contains("does not compile"));
}

#[test]
fn build_deterministic_wraps_planner_items() {
    let c = conn();
    let id = build_deterministic(&c, "recap", 8.0, "cinematic", "det", None, None).unwrap();
    assert_eq!(get_board(&c, &id).unwrap().name, "det");
    let (d, _) = load_document(&c, &id, None).unwrap();
    assert!(!d.scenes.is_empty(), "planner fallback should produce scenes from accepted segments");
    assert!(d.scenes.iter().all(|s| !s.shots.is_empty()), "every scene carries real footage");
    let s = load_script(&c, &id).unwrap().unwrap();
    assert_eq!(s.beats.len(), d.scenes.len());
    // compiling the fallback board yields the same footage the planner chose
    let board = compile_to_edl(&c, &id).unwrap();
    assert!((board.duration_s() - d.duration_s()).abs() <= 0.01);
}

#[test]
fn board_from_edl_maps_items() {
    let board = Edl {
        items: vec![EdlItem::new(7, "a1", 1.0, 3.5), EdlItem::new(8, "a1", 5.0, 9.0)],
        ..Edl::default()
    };
    let (d, s) = board_from_edl(&board, "n", "o", "s");
    assert_eq!(d.scenes.iter().map(|s| s.shots[0].segment_id).collect::<Vec<_>>(), [7, 8]);
    assert_eq!(d.scenes[0].est_duration_s, 2.5);
    assert_eq!(d.scenes[0].description, "Catalog segment 7 (1.0–3.5s).");
    assert_eq!(s.beats.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(), ["b1", "b2"]);
}

#[test]
fn compile_lets_lines_finish_and_floors_short_shots() {
    let c = conn();
    // a line runs past shot 1's 4 s tail; shot 2 is 1 s long and silent
    c.execute("INSERT INTO transcripts (asset_id, start_s, end_s, text) VALUES ('a1', 3.0, 5.5, 'hi')", []).unwrap();
    let d = StoryboardDocument {
        scenes: vec![StoryboardScene {
            id: "s1".into(),
            shots: vec![
                SceneShot::new(1, "a1", 0.0, 4.0),
                SceneShot::new(2, "a1", 10.0, 11.0),
                SceneShot::new(2, "a1", 11.5, 14.0),
            ],
            est_duration_s: 6.5,
            ..Default::default()
        }],
        ..Default::default()
    };
    let id = create(&c, "t", "", "", 0.0, d, ScriptDocument::default(), "planner");
    let items = compile_to_edl(&c, &id).unwrap().items;
    assert!((items[0].source_end - 5.8).abs() < 1e-9); // line end + pad
    assert!((items[1].source_end - 11.5).abs() < 1e-9); // floor wanted 12.0, stops at the next shot of the take
    assert_eq!(items[2].source_end, 14.0); // never shortened
}

#[test]
fn documents_read_python_json() {
    // shape written by the Python app's model_dump_json (missing fields default)
    let py = r#"{"version":3,"scenes":[{"id":"s1","title":"Fire","description":"","narrative_role":"hook",
        "beat_id":null,"shots":[{"segment_id":1,"asset_id":"","source_start":0,"source_end":4.0,"transition_out":"fade"}],
        "est_duration_s":4.0,"pacing":"","transition":"cut","alternates":[2],"open_issues":[],"confidence":0.9,
        "locked":true,"stale":false}],"missing_footage":["drone"],"notes":""}"#;
    let d: StoryboardDocument = serde_json::from_str(py).unwrap();
    assert!(d.scenes[0].locked && d.scenes[0].alternates == [2] && d.version == 3);
    let back: StoryboardDocument = serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();
    assert_eq!(back, d);
    let minimal: StoryboardScene = serde_json::from_str(r#"{"id":"s9"}"#).unwrap();
    assert_eq!((minimal.transition.as_str(), minimal.confidence), ("cut", 0.5));
}
