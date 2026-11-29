//! Decision-client tests: tool translation, logging, fallbacks (no server needed).

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use autovid_core::config::Settings;
use autovid_core::db;
use autovid_llm::d1;
use autovid_llm::decisions::{D1Tools, DecisionResult, RegionStats};
use autovid_llm::{DecisionClient, DecisionError, FakeTransport, HttpResponse};
use rusqlite::Connection;
use serde_json::{Value, json};

fn conn() -> Connection {
    let conn = db::connect(Path::new(":memory:")).unwrap();
    // decisions.asset_id → assets(id) is FK-enforced; log a minimal asset.
    conn.execute(
        "INSERT INTO assets (id, sha256, path, original_path, original_name, size_bytes)
         VALUES ('a_test', 'deadbeef', 'C:/x.mp4', 'C:/x.mp4', 'x.mp4', 1)",
        [],
    )
    .unwrap();
    conn
}

fn mode(m: &str) -> Settings {
    Settings { decision_mode: m.into(), ..Settings::default() }
}

fn stats() -> RegionStats {
    RegionStats {
        asset_id: "a_test".into(),
        region_id: "r0".into(),
        start_s: 0.0,
        end_s: 10.0,
        scene_changes: 0,
        mean_motion: 0.02,
        max_motion: 0.05,
        current_interval_s: 2.0,
        vlm_uncertainty: None,
    }
}

fn region_tool_raw(action: &str, suggested: Option<f64>) -> Value {
    json!({
        "action": action, "suggested_interval_s": suggested, "has_content": 0.8, "ambiguity_level": 1,
        "ambiguity_text": "mostly clear", "confidence": 0.9, "details": {"answers": {}}, "model": "d1/test",
    })
}

fn down(_: &str, _: &Value) -> DecisionResult<Value> {
    Err(DecisionError::Unavailable("down".into()))
}

fn rows(conn: &Connection) -> Vec<(String, String, String, f64, String)> {
    let mut st = conn
        .prepare("SELECT tool, action, engine_version, confidence, payload_json FROM decisions ORDER BY id")
        .unwrap();
    st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn region_translates_tool_output_and_logs() {
    let conn = conn();
    let calls = RefCell::new(Vec::new());
    let fake = |name: &str, args: &Value| {
        calls.borrow_mut().push((name.to_string(), args.clone()));
        Ok(region_tool_raw("densify", Some(1.0)))
    };
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), fake);
    let out = client.decide_region(&stats()).unwrap();
    assert_eq!(out.action, "densify");
    assert_eq!(out.suggested_interval_s, Some(1.0));
    assert!((out.confidence - 0.9).abs() < 1e-9);
    assert_eq!(out.engine, "d1/test");
    let calls = calls.borrow();
    assert_eq!(calls[0].0, "decision_video_region");
    let summary = calls[0].1["summary"].as_str().unwrap();
    assert_eq!(
        summary,
        r#"{"asset_id":"a_test","region_id":"r0","start_s":0.0,"end_s":10.0,"scene_changes":0,"mean_motion":0.02,"max_motion":0.05,"current_interval_s":2.0,"vlm_uncertainty":null}"#
    );
    assert_eq!(calls[0].1["min_interval_s"], 0.5);

    let row = &rows(&conn)[0];
    assert_eq!((row.0.as_str(), row.1.as_str(), row.2.as_str()), ("decision_video_region", "densify", "d1/test"));
    assert!((row.3 - 0.9).abs() < 1e-9);
    assert!(row.4.starts_with("{\"action\": \"densify\""), "{}", row.4); // Python json.dumps spacing
}

#[test]
fn region_falls_back_to_heuristic_when_unreachable() {
    let conn = conn();
    let client = DecisionClient::with_tools(mode("auto"), Some(&conn), down);
    let out = client.decide_region(&RegionStats { mean_motion: 0.4, ..stats() }).unwrap();
    assert_eq!(out.action, "densify");
    assert_eq!(out.suggested_interval_s, Some(1.0));
    assert_eq!(out.engine, "heuristic");
    assert_eq!(out.confidence, 0.0);
    let row = &rows(&conn)[0];
    assert_eq!(row.2, "heuristic");
    assert!(row.4.starts_with(r#"{"stats": {"asset_id": "a_test", "region_id": "r0""#), "{}", row.4);
}

#[test]
fn region_d1_mode_requires_the_server() {
    let conn = conn();
    let client = DecisionClient::with_tools(mode("d1"), Some(&conn), down);
    assert_eq!(client.decide_region(&stats()).unwrap_err(), DecisionError::Unavailable("down".into()));
}

#[test]
fn region_heuristic_mode_never_calls_the_server() {
    let conn = conn();
    let boom = |_: &str, _: &Value| -> DecisionResult<Value> { panic!("server must not be called in heuristic mode") };
    let client = DecisionClient::with_tools(mode("heuristic"), Some(&conn), boom);
    let act = |s: RegionStats| client.decide_region(&s).unwrap().action;
    assert_eq!(act(RegionStats { mean_motion: 0.05, ..stats() }), "sufficient");
    assert_eq!(act(RegionStats { mean_motion: 0.12, ..stats() }), "inspect_more");
    assert_eq!(act(RegionStats { scene_changes: 2, ..stats() }), "densify");
    assert_eq!(act(RegionStats { vlm_uncertainty: Some(0.7), ..stats() }), "flag_review");
    let flagged = client.decide_region(&RegionStats { vlm_uncertainty: Some(0.7), ..stats() }).unwrap();
    assert_eq!(flagged.ambiguity_level, 3);
    assert_eq!(flagged.suggested_interval_s, None);
}

#[test]
fn boundary_translates_and_gates() {
    let conn = conn();
    let ok = |_: &str, _: &Value| {
        Ok(json!({"verdict": "boundary", "position_hint": "at", "cut_probability": 0.9,
                  "confidence": 0.85, "details": {}, "model": "d1/test"}))
    };
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), ok);
    let out = client.decide_boundary("a_test", "t=3.0", &["<a>".into()], &["<b>".into()]).unwrap();
    assert_eq!((out.verdict.as_str(), out.engine.as_str()), ("boundary", "d1/test"));

    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), down);
    let out = client.decide_boundary("a_test", "t=3.0", &["<a>".into()], &["<b>".into()]).unwrap();
    assert_eq!(out.verdict, "shift"); // never claims unseen cuts
    assert_eq!(out.confidence, 0.0);
    assert_eq!(rows(&conn).len(), 2);
}

#[test]
fn segment_fallback_needs_evidence() {
    let conn = conn();
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), down);
    let out = client.decide_segment("a_test", "a clip", &["<f>".into()], Some(6.0), 0.5).unwrap();
    assert_eq!(out.verdict, "needs_evidence");
    assert_eq!(out.engine, "heuristic");
}

#[test]
fn tool_shape_mismatch_is_a_protocol_error() {
    let conn = conn();
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), |_: &str, _: &Value| Ok(json!({"unexpected": 1})));
    // Protocol drift is loud: no silent heuristic fallback.
    match client.decide_region(&stats()).unwrap_err() {
        DecisionError::Protocol(m) => assert!(m.contains("unexpected region output"), "{m}"),
        e @ DecisionError::Unavailable(_) => panic!("{e}"),
    }
}

#[test]
fn other_fallbacks_and_their_log_rows() {
    let conn = conn();
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), down);
    let c = client.decide_continuity("a_test", "ctx", &[], true).unwrap();
    assert_eq!((c.relation.as_str(), c.change_level), ("different_scene", 2));
    let c = client.decide_continuity("a_test", "ctx", &[], false).unwrap();
    assert_eq!((c.relation.as_str(), c.change_level), ("same_scene", 0));
    let r = client.decide_sequence_review("plan").unwrap();
    assert_eq!((r.action.as_str(), r.concern.as_str()), ("approve", "none"));
    let m = client.decide_music_mood(r#"{"role": "climax"}"#, "AAAA", "energetic").unwrap();
    assert_eq!((m.mood.as_str(), m.engine.as_str(), m.energy_level), ("energetic", "heuristic", 1));
    let l = client.decide_look("a_test", "ctx", "F").unwrap();
    assert_eq!((l.look.as_str(), l.exposure_level), ("overcast", 1));

    let rows = rows(&conn);
    let tools: Vec<(&str, &str, &str)> = rows.iter().map(|r| (r.0.as_str(), r.1.as_str(), r.4.as_str())).collect();
    assert_eq!(tools, vec![
        ("decision_video_continuity", "different_scene", r#"{"near_cut": true, "reason": "fallback"}"#),
        ("decision_video_continuity", "same_scene", r#"{"near_cut": false, "reason": "fallback"}"#),
        ("decision_music_sequence", "approve", r#"{"reason": "fallback"}"#),
        ("decision_music_mood", "energetic", r#"{"fallback_mood": "energetic"}"#),
        ("decision_shot_look", "overcast", r#"{"reason": "fallback"}"#),
    ]);
    assert!(rows.iter().all(|r| r.2 == "heuristic"));
    let null_assets: i64 = conn
        .query_row("SELECT COUNT(*) FROM decisions WHERE asset_id IS NULL", [], |r| r.get(0))
        .unwrap();
    assert_eq!(null_assets, 2); // music decisions span assets
}

#[test]
fn mood_from_tool_takes_the_engine_from_the_reply() {
    let conn = conn();
    let canned = |_: &str, _: &Value| {
        Ok(json!({"mood": "calm", "energy_level": 0, "builds": 0.1, "confidence": 0.9,
                  "details": {"answers": {}, "model": "LiquidAI/d1-omni-600M"}}))
    };
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), canned);
    let m = client.decide_music_mood("ctx", "AAAA", "neutral").unwrap();
    assert_eq!((m.mood.as_str(), m.engine.as_str()), ("calm", "LiquidAI/d1-omni-600M"));
}

#[test]
fn payload_is_capped_and_logging_never_fails_a_decision() {
    let conn = conn();
    let big = |_: &str, _: &Value| {
        Ok(json!({"look": "lush", "exposure_level": 1, "confidence": 0.5, "details": {"blob": "x".repeat(10_000)}}))
    };
    let client = DecisionClient::with_tools(Settings::default(), Some(&conn), big);
    client.decide_look("a_test", "ctx", "F").unwrap();
    assert_eq!(rows(&conn)[0].4.len(), 4096);
    assert_eq!(rows(&conn)[0].2, "d1"); // no model anywhere

    // An unknown asset violates the FK: the row is skipped, the decision still returns.
    assert_eq!(client.decide_look("no_such_asset", "ctx", "F").unwrap().look, "lush");
    assert_eq!(rows(&conn).len(), 1);
}

#[test]
fn d1_backend_without_a_key_falls_back_in_auto_mode() {
    let http = Arc::new(FakeTransport::new(|_| panic!("no key: must not call")));
    let tools = D1Tools { settings: Settings::default(), http: Box::new(http.clone()) };
    let client = DecisionClient::with_tools(Settings::default(), None, tools);
    assert_eq!(client.decide_segment("a", "s", &[], None, 0.5).unwrap().engine, "heuristic");

    let tools = D1Tools { settings: Settings::default(), http: Box::new(http) };
    let client = DecisionClient::with_tools(mode("d1"), None, tools);
    let e = client.decide_segment("a", "s", &[], None, 0.5).unwrap_err();
    assert_eq!(e, DecisionError::Unavailable("decision_video_segment: no AUTOVID_LIQUID_API_KEY set".into()));
}

#[test]
fn d1_backend_end_to_end_over_a_fake_transport() {
    let conn = conn();
    let http = Arc::new(FakeTransport::new(|_| {
        Ok(HttpResponse::json(200, &json!({"model": "d1.2", "answers": {
            "action": {"type": "choice", "choice": "densify", "confidence": 0.7},
            "has_content": {"type": "noul", "noul": 0.6},
            "ambiguity": {"type": "score", "score": 2.2, "legend": {"0": "a", "1": "b", "2": "c", "3": "d"}},
        }})))
    }));
    let settings = Settings { liquid_api_key: "k".into(), ..Settings::default() };
    let tools = D1Tools { settings: settings.clone(), http: Box::new(http.clone()) };
    let client = DecisionClient::with_tools(settings, Some(&conn), tools);
    let out = client.decide_region(&stats()).unwrap();
    assert_eq!(out.action, "densify");
    assert_eq!(out.suggested_interval_s, Some(1.0));
    assert_eq!(out.ambiguity_level, 2);
    assert_eq!(out.engine, "d1.2");
    let body = http.seen()[0].json();
    assert_eq!(body["state"]["region"].as_str().unwrap(), autovid_llm::py_json_dumps(&stats(), true));
    assert_eq!(d1::TOOLS.len(), 7);
}
