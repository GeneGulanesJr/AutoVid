//! Music-driven planner: modes, beat snapping, dedupe, d1 review and mood (port of
//! `tests/test_planner.py`). Decisions go through closures — never the real d1 API.

mod common;

use std::cell::RefCell;
use std::process::Command;

use autovid_core::config::Settings;
use autovid_llm::decisions::DecisionError;
use autovid_llm::DecisionClient;
use autovid_music::{MusicAnalysis, MusicSection};
use autovid_storyboard::planner::plan_music_video;
use common::*;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

/// 30 s of 120 BPM music: quiet intro 0–15, energetic 15–30.
fn music(path: &str) -> MusicAnalysis {
    let beats: Vec<f64> = (0..60).map(|i| f64::from(i) * 0.5).collect();
    MusicAnalysis {
        path: path.into(),
        duration_s: 30.0,
        tempo_bpm: 120.0,
        downbeats: beats.iter().step_by(4).copied().collect(),
        beats,
        sections: vec![
            MusicSection { start: 0.0, end: 15.0, energy_mean: 0.1, energy_trend: 0 },
            MusicSection { start: 15.0, end: 30.0, energy_mean: 0.9, energy_trend: 1 },
        ],
        ..MusicAnalysis::default()
    }
}

/// Six accepted 5 s segments with distinct tags.
fn catalog() -> (Connection, Settings) {
    let dir = tmp_dir();
    let c = connect(&dir);
    for i in 0..6 {
        c.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name, size_bytes)
             VALUES (?1, ?2, ?3, ?3, ?4, 1)",
            params![format!("a_{i}"), format!("sha{i}"), format!("C:/v{i}.mp4"), format!("v{i}.mp4")],
        )
        .unwrap();
        c.execute(
            "INSERT INTO segments (asset_id, start_s, end_s, description, tags_json, highlight_score, verdict,
                                   decision_confidence, review_status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'accept', 0.9, 'auto')",
            params![format!("a_{i}"), f64::from(i) * 10.0, f64::from(i) * 10.0 + 5.0, format!("scene {i}"),
                    json!([format!("tag{i}")]).to_string(), 0.5 + f64::from(i) * 0.05],
        )
        .unwrap();
    }
    let s = settings(&dir);
    (c, s)
}

fn auto(s: &Settings) -> Settings {
    Settings { decision_mode: "auto".into(), ..s.clone() }
}

fn down(_: &str, _: &Value) -> Result<Value, DecisionError> {
    Err(DecisionError::Unavailable("server down".into()))
}

#[test]
fn plan_beat_mode_snaps_cuts_to_beats() {
    let (c, s) = catalog();
    let board = plan_music_video(&c, &s, &music("music.wav"), "demo", "beat", "fast_paced", "beat-cut", None).unwrap();
    assert!(board.music_path.as_deref() == Some("music.wav") && board.mode.as_deref() == Some("beat"));
    assert!(!board.items.is_empty(), "planner produced no items");
    let beats = music("music.wav").beats;
    for item in &board.items {
        let span = item.timeline_end.unwrap() - item.timeline_start.unwrap();
        assert!((span - item.span()).abs() < 1e-6); // no speed tricks
        assert!(span >= 1.0); // sane minimum
        assert_eq!(item.audio, "music");
        let ts = item.timeline_start.unwrap();
        if ts > 0.0 {
            let nearest = beats.iter().map(|b| (b - ts).abs()).fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.05); // snapped
        }
    }
    assert_eq!(autovid_core::edl::load(&c, &board.id).unwrap(), board); // persisted
}

#[test]
fn plan_never_reuses_clips_until_pool_exhausted() {
    let (c, s) = catalog();
    let board = plan_music_video(&c, &s, &music("music.wav"), "demo", "beat", "social", "social-cut", None).unwrap();
    let ids: Vec<i64> = board.items.iter().map(|i| i.clip_id).collect();
    let distinct: std::collections::HashSet<_> = ids.iter().collect();
    assert!(ids.len() == distinct.len() || ids.len() > 6); // distinct while pool lasts
}

#[test]
fn plan_cinematic_paces_by_section_role() {
    let (c, s) = catalog();
    let board = plan_music_video(&c, &s, &music("music.wav"), "demo", "cinematic", "cinematic", "cine", None).unwrap();
    // intro (0–15) at 16 beats/cut → one long slot; 5 s clips can't fill 15 s slots, so the
    // planner trims: every item's source span must be ≤ 5 s
    assert!(board.items.iter().all(|i| i.span() <= 5.0 + 0.01));
    assert_eq!(board.mode.as_deref(), Some("cinematic"));
}

#[test]
fn sequence_review_replace_clip_swaps() {
    let (c, s) = catalog();
    let tools = |name: &str, _: &Value| -> Result<Value, DecisionError> {
        match name {
            "decision_music_sequence" => Ok(json!({"action": "replace_clip", "concern": "none", "confidence": 0.9, "model": "test"})),
            _ => Err(DecisionError::Unavailable("down".into())),
        }
    };
    let decisions = DecisionClient::with_tools(auto(&s), Some(&c), tools);
    let board = plan_music_video(&c, &s, &music("music.wav"), "demo", "beat", "fast_paced", "swapped", Some(&decisions)).unwrap();
    let notes: Vec<&str> = board.items.iter().map(|i| i.note.as_str()).filter(|n| !n.is_empty()).collect();
    assert!(!notes.is_empty(), "replacement was not applied");
    assert!(notes.iter().all(|n| n.contains("decision layer")));
}

#[test]
fn sequence_review_fallback_approves() {
    let (c, s) = catalog();
    let decisions = DecisionClient::with_tools(auto(&s), Some(&c), down);
    let board = plan_music_video(&c, &s, &music("music.wav"), "demo", "beat", "cinematic", "fallback", Some(&decisions)).unwrap();
    assert_ne!(board.items.len(), 0);
    let (action, engine): (String, String) = c
        .query_row("SELECT action, engine_version FROM decisions WHERE tool = 'decision_music_sequence'", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert!(action == "approve" && engine == "heuristic");
}

#[test]
fn plan_requires_catalog() {
    let dir = tmp_dir();
    let c = connect(&dir);
    let err = plan_music_video(&c, &settings(&dir), &music("music.wav"), "x", "hybrid", "cinematic", "music-cut", None).unwrap_err();
    assert!(err.to_string().contains("no accepted segments"));
    let (c, s) = catalog();
    assert!(plan_music_video(&c, &s, &music("m.wav"), "x", "disco", "cinematic", "m", None).is_err());
}

#[test]
fn mood_enrichment_adjusts_pacing() {
    // d1 listens per section: calm halves cut density, driving doubles it.
    let (c, s) = catalog();
    let wav = s.data_dir.join("music.wav");
    let out = Command::new(autovid_core::ffmpeg::ffmpeg_path(&s).unwrap())
        .args(["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=30"])
        .arg(&wav)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let labels = RefCell::new(["calm", "driving"].into_iter());
    let tools = |name: &str, args: &Value| -> Result<Value, DecisionError> {
        if name == "decision_music_mood" {
            // the section audio traveled as base64 PCM16
            assert!(args["audio_pcm16_b64"].as_str().unwrap().len() > 1000);
            let label = labels.borrow_mut().next().unwrap();
            return Ok(json!({"mood": label, "energy_level": if label == "driving" { 3 } else { 1 }, "builds": 0.3,
                             "confidence": 0.85, "details": {"answers": {}}, "model": "LiquidAI/d1-omni-600M"}));
        }
        Ok(json!({"action": "approve", "concern": "none", "confidence": 0.8, "details": {"answers": {}},
                  "model": "LiquidAI/d1-omni-600M"}))
    };
    let decisions = DecisionClient::with_tools(auto(&s), Some(&c), tools);
    let board = plan_music_video(&c, &s, &music(&wav.to_string_lossy()), "mood", "beat", "cinematic", "mood-plan", Some(&decisions)).unwrap();
    let (intro, high): (Vec<_>, Vec<_>) = board.items.iter().partition(|i| i.timeline_start.unwrap_or(0.0) < 15.0);
    assert!(!intro.is_empty() && !high.is_empty());
    // calm intro: fewer, longer slots per second; driving half: denser cuts
    let avg = |v: &[&autovid_core::edl::EdlItem]| v.iter().map(|i| i.timeline_end.unwrap() - i.timeline_start.unwrap()).sum::<f64>() / v.len() as f64;
    assert!(avg(&intro) > avg(&high));

    let mut stmt = c.prepare("SELECT action, engine_version FROM decisions WHERE tool = 'decision_music_mood'").unwrap();
    let logged: Vec<(String, String)> = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().collect::<rusqlite::Result<_>>().unwrap();
    assert_eq!(logged.len(), 2);
    assert!(logged.iter().all(|(a, _)| a == "calm" || a == "driving"));
    assert!(logged.iter().all(|(_, e)| e.contains("d1-omni-600M")));
}

#[test]
fn mood_fallback_uses_energy_guess() {
    let (c, s) = catalog();
    let decisions = DecisionClient::with_tools(auto(&s), Some(&c), down);
    let pcm = "AAEAAQ".repeat(100);
    let mood = decisions.decide_music_mood(r#"{"role": "climax"}"#, &pcm, "energetic").unwrap();
    assert!(mood.mood == "energetic" && mood.engine == "heuristic");
    let (action, engine): (String, String) = c
        .query_row("SELECT action, engine_version FROM decisions WHERE tool = 'decision_music_mood'", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert!(action == "energetic" && engine == "heuristic");
}
