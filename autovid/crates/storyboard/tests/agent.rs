//! Storyboard Agent: hallucination gate, repair round, planner fallback, scoped regeneration with
//! locked-scene preservation (port of `tests/test_agent.py`). Every LLM call is a fake transport.

mod common;

use autovid_llm::{FakeTransport, VlmClient};
use autovid_storyboard::agent::*;
use autovid_storyboard::doc::{self, *};
use common::*;
use rusqlite::Connection;
use serde_json::{Value, json};

fn conn() -> (Connection, std::path::PathBuf) {
    let dir = tmp_dir();
    let src = touch(&dir, "src.mp4");
    let c = connect(&dir);
    seed_asset(&c, "a1", 30.0, Some(&src));
    seed_segment_with(&c, "a1", 1, 0.0, 10.0, "a campfire", &["campfire", "night"], 0.8);
    seed_segment_with(&c, "a1", 2, 10.0, 20.0, "a hike", &["hike", "day"], 0.8);
    (c, dir)
}

fn full_payload() -> Value {
    json!({
        "title": "Trip Recap",
        "synopsis": "Fire then trail.",
        "beats": [
            {"id": "b1", "role": "hook", "narration": "Night one.", "on_screen": "DAY 1", "dialogue": ""},
            {"id": "b2", "role": "resolution", "narration": "Then we walked.", "on_screen": "", "dialogue": ""},
        ],
        "scenes": [
            {"id": "s1", "title": "Fire", "description": "campfire close-up", "narrative_role": "hook", "beat_id": "b1",
             "shots": [{"segment_id": 1, "source_start": 0.0, "source_end": 4.0, "transition_out": "cut"}],
             "pacing": "slow", "transition": "cut", "open_issues": [], "confidence": 0.9},
            {"id": "s2", "title": "Trail", "description": "hiking ridge", "narrative_role": "resolution", "beat_id": "b2",
             "shots": [{"segment_id": 2, "source_start": 10.0, "source_end": 14.0, "transition_out": "fade"}],
             "pacing": "", "transition": "fade", "open_issues": [], "confidence": 0.8},
        ],
        "alternates": [{"scene_id": "s1", "segment_ids": [2]}],
        "missing_footage": ["a drone establishing shot"],
    })
}

fn bad_payload() -> Value {
    let mut bad = full_payload();
    bad["scenes"][0]["shots"][0]["segment_id"] = json!(999);
    bad
}

fn agent_with(dir: &std::path::Path, answers: &[Value]) -> (VlmClient, std::sync::Arc<FakeTransport>) {
    fake_vlm(dir, answers.iter().map(Value::to_string).collect())
}

#[test]
fn digest_lists_segments_in_filming_order() {
    let (c, _) = conn();
    seed_asset(&c, "a0", 30.0, None); // a0.mp4 sorts before a1.mp4
    seed_segment_with(&c, "a0", 3, 5.0, 9.0, "a test scene", &["test"], 0.1); // lowest score, filmed first
    let digest = build_digest(&c, 150).unwrap();
    assert_eq!(digest.segments.iter().map(|s| s.id).collect::<Vec<_>>(), [3, 1, 2]);
    assert_eq!(digest.segments[0].clip, "a0.mp4");
    assert!(digest.note.starts_with("All eligible segments shown. "));
    let top = build_digest(&c, 2).unwrap();
    assert!(top.note.starts_with("3 eligible segments total, showing the top 2 by score. "));
}

#[test]
fn validate_document_catches_hallucinations() {
    let (c, _) = conn();
    let (mut d, s) = parse_full(&full_payload().to_string(), "x").unwrap();
    assert_eq!(validate_document(&c, &d, &s).unwrap(), Vec::<String>::new());

    d.scenes[0].shots[0].segment_id = 999; // invented segment
    d.scenes[1].beat_id = Some("bX".into()); // invented beat
    let problems = validate_document(&c, &d, &s).unwrap();
    assert!(problems.iter().any(|p| p.contains("unknown segment 999")));
    assert!(problems.iter().any(|p| p.contains("unknown beat")));
}

#[test]
fn generate_persists_agent_storyboard() {
    let (c, dir) = conn();
    let (client, fake) = agent_with(&dir, &[full_payload()]);
    let id = StoryboardAgent::new(&client).generate(&c, "recap", 8.0, "cinematic", "sb", None, None).unwrap();
    let calls = prompts(&fake);
    assert_eq!(calls.len(), 1);
    assert!(calls[0].starts_with("Objective: recap\nTarget duration: 8 seconds\nStyle: cinematic\n\nCatalog digest:\n{\n \"segments\": [\n  {\n   \"id\": 1,"));
    assert_eq!(fake.seen()[0].json()["messages"][0]["content"], SYSTEM_PROMPT);
    let row = doc::get_board(&c, &id).unwrap();
    assert_eq!(row.name, "Trip Recap");
    assert_eq!(doc::list_versions(&c, &id).unwrap()[0].origin, "agent");
    let (d, _) = load_document(&c, &id, None).unwrap();
    assert_eq!(d.missing_footage, ["a drone establishing shot"]);
    assert_eq!(d.scenes[0].alternates, [2]);
    // compile works even though the agent left asset_id blank: the catalog resolves it
    let board = doc::compile_to_edl(&c, &id).unwrap();
    assert_eq!(board.items[0].asset_id, "a1");
    assert_eq!(load_script(&c, &id).unwrap().unwrap().title, "Trip Recap");
}

#[test]
fn invalid_draft_gets_one_repair_round() {
    let (c, dir) = conn();
    let (client, fake) = agent_with(&dir, &[bad_payload(), full_payload()]);
    let id = StoryboardAgent::new(&client).generate(&c, "recap", 8.0, "cinematic", "sb", None, None).unwrap();
    let calls = prompts(&fake);
    assert_eq!(calls.len(), 2, "the violations go back for exactly one repair round");
    assert!(calls[1].contains("999"));
    assert!(calls[1].starts_with("Your previous storyboard had these contract violations:\n[\n \"scene 's1' references unknown segment 999\"\n]"));
    assert_eq!(doc::get_board(&c, &id).unwrap().current_version, 1);
}

#[test]
fn persistently_invalid_draft_falls_back_to_planner() {
    let (c, dir) = conn();
    let (client, _) = agent_with(&dir, &[bad_payload(), bad_payload()]);
    let err = StoryboardAgent::new(&client).generate(&c, "recap", 8.0, "cinematic", "sb", None, None).unwrap_err();
    assert!(matches!(err, AgentError::Unavailable(_)), "{err}");

    // the documented fallback path produces a planner storyboard
    let (client, _) = agent_with(&dir, &[bad_payload(), bad_payload()]);
    let (id, origin) = generate_with_fallback(&c, &client, "recap", 8.0, "cinematic", "sb2").unwrap();
    assert_eq!(origin, "planner");
    assert_eq!(doc::list_versions(&c, &id).unwrap()[0].origin, "planner");
}

#[test]
fn generate_with_fallback_without_key_uses_planner() {
    let (c, dir) = conn();
    let client = VlmClient::with_transport(settings(&dir), Box::new(FakeTransport::new(|_| panic!("no call without a key"))));
    assert!(!client.configured());
    let (id, origin) = generate_with_fallback(&c, &client, "recap", 8.0, "cinematic", "sb3").unwrap();
    assert_eq!(origin, "planner");
    assert_ne!(load_document(&c, &id, None).unwrap().0.scenes.len(), 0);
}

#[test]
fn malformed_answer_is_unavailable_but_transport_failure_propagates() {
    let (c, dir) = conn();
    let (client, _) = agent_with(&dir, &[json!({"scenes": [{"shots": [{"source_start": 1}]}]})]);
    let (id, origin) = generate_with_fallback(&c, &client, "recap", 8.0, "cinematic", "sb4").unwrap();
    assert_eq!(origin, "planner", "a shot without segment_id is a parse failure → fallback");
    assert!(doc::get_board(&c, &id).is_ok());

    let down = VlmClient::with_transport(
        autovid_core::config::Settings { vlm_api_key: "k".into(), vlm_max_retries: 0, ..settings(&dir) },
        Box::new(FakeTransport::new(|_| Ok(autovid_llm::HttpResponse::new(401, "bad key")))),
    );
    assert!(generate_with_fallback(&c, &down, "recap", 8.0, "cinematic", "sb5").is_err());
}

#[test]
fn merge_locked_preserves_positions() {
    let scene = |id: &str, locked: bool| StoryboardScene { id: id.into(), locked, ..Default::default() };
    let old = StoryboardDocument { scenes: vec![scene("s1", true), scene("s2", false), scene("s3", true)], ..Default::default() };
    let new = StoryboardDocument { scenes: vec![scene("n1", false), scene("n2", false), scene("n3", false)], ..Default::default() };
    let merged = merge_locked(&old, new);
    assert_eq!(merged.scenes.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["s1", "n1", "s3", "n2", "n3"]);
}

#[test]
fn regenerate_single_scene() {
    let (c, dir) = conn();
    let mut d = StoryboardDocument {
        scenes: vec![StoryboardScene {
            id: "s1".into(),
            title: "Fire".into(),
            beat_id: Some("b1".into()),
            shots: vec![SceneShot::new(1, "a1", 0.0, 4.0)],
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut s = ScriptDocument {
        beats: vec![ScriptBeat { id: "b1".into(), role: "hook".into(), narration: "Night one.".into(), ..Default::default() }],
        ..Default::default()
    };
    let id = create_board(&c, "sb", "recap", "cinematic", 8.0, &mut d, &mut s, None, None, "planner", None).unwrap();
    let replacement = json!({
        "id": "s1", "title": "Fire wide", "description": "wider shot", "narrative_role": "hook", "beat_id": "b1",
        "shots": [{"segment_id": 2, "source_start": 10.0, "source_end": 13.0, "transition_out": "cut"}],
        "pacing": "", "transition": "cut", "open_issues": [], "confidence": 0.7,
    });
    let (client, fake) = agent_with(&dir, &[replacement]);
    assert_eq!(StoryboardAgent::new(&client).regenerate(&c, &id, Some("s1")).unwrap(), 2);
    assert!(prompts(&fake)[0].starts_with("Objective: recap\nStyle: cinematic\n\nRewrite ONLY this storyboard scene:\n{\n \"id\": \"s1\",\n \"title\": \"Fire\","));
    let (d, _) = load_document(&c, &id, None).unwrap();
    assert_eq!(d.scenes[0].title, "Fire wide");
    assert_eq!(d.scenes[0].shots[0].segment_id, 2);

    // a failing scene regeneration keeps the current scene and records why
    let (client, _) = agent_with(&dir, &[json!({"shots": []})]);
    let version = StoryboardAgent::new(&client).regenerate(&c, &id, Some("s1")).unwrap();
    let (d, _) = load_document(&c, &id, None).unwrap();
    assert_eq!(d.scenes[0].title, "Fire wide"); // unchanged
    assert!(d.scenes[0].open_issues.iter().any(|i| i.contains("regeneration failed")));
    assert_eq!(version, 3);
}

#[test]
fn regenerate_all_invalid_raises_board_untouched() {
    let (c, dir) = conn();
    let mut d = StoryboardDocument { scenes: vec![StoryboardScene { id: "s1".into(), ..Default::default() }], ..Default::default() };
    let id = create_board(&c, "sb", "", "", 0.0, &mut d, &mut ScriptDocument::default(), None, None, "planner", None).unwrap();
    let (client, _) = agent_with(&dir, &[bad_payload()]);
    let err = StoryboardAgent::new(&client).regenerate(&c, &id, None).unwrap_err();
    assert!(matches!(err, AgentError::Unavailable(_)));
    let (d, v) = load_document(&c, &id, None).unwrap();
    assert!(v == 1 && d.scenes[0].id == "s1");
}

#[test]
fn regenerate_all_keeps_locked_scenes() {
    let (c, dir) = conn();
    let mut d = StoryboardDocument {
        scenes: vec![StoryboardScene {
            id: "s1".into(),
            locked: true,
            title: "Locked open".into(),
            shots: vec![SceneShot::new(1, "a1", 0.0, 3.0)],
            ..Default::default()
        }],
        ..Default::default()
    };
    let id = create_board(&c, "sb", "recap", "cinematic", 8.0, &mut d, &mut ScriptDocument::default(), None, None, "planner", None).unwrap();
    let (client, _) = agent_with(&dir, &[full_payload()]);
    StoryboardAgent::new(&client).regenerate(&c, &id, None).unwrap();
    let (d, _) = load_document(&c, &id, None).unwrap();
    // the locked scene keeps its position and content; the fresh scenes fill in behind it with
    // collision-free ids
    assert_eq!(d.scenes.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["s1", "s2", "s3"]);
    assert_eq!(d.scenes.iter().map(|s| s.title.as_str()).collect::<Vec<_>>(), ["Locked open", "Fire", "Trail"]);
}
