//! The hosted d1 decision tools: request shape and the code-side verdict rules (offline, fake transport).

use std::sync::Arc;

use autovid_core::config::Settings;
use autovid_llm::d1::{self, D1Error};
use autovid_llm::shapes::{MusicMoodOutput, Shape, ShotLookOutput, VideoBoundaryOutput, VideoRegionOutput, VideoSegmentOutput};
use autovid_llm::{FakeTransport, HttpResponse};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde_json::{Value, json};

fn client(answers: Value) -> Arc<FakeTransport> {
    Arc::new(FakeTransport::new(move |_| {
        Ok(HttpResponse::json(200, &json!({"model": "d1.2", "answers": answers.clone(), "usage": {}})))
    }))
}

fn s() -> Settings {
    Settings { liquid_api_key: "k".into(), decision_model: "d1:latest".into(), ..Settings::default() }
}

fn choice(label: &str) -> Value {
    json!({"type": "choice", "choice": label, "confidence": 0.8, "probabilities": {}})
}

fn score(level: f64, n: usize) -> Value {
    let legend: serde_json::Map<String, Value> = (0..n).map(|i| (i.to_string(), json!(format!("l{i}")))).collect();
    json!({"type": "score", "score": level, "legend": legend, "confidence": 0.7})
}

fn noul(p: f64) -> Value {
    json!({"type": "noul", "noul": p})
}

#[test]
fn region_densify_halves_interval_and_sends_model_and_key() {
    let http = client(json!({"action": choice("densify"), "has_content": noul(0.9), "ambiguity": score(1.0, 4)}));
    let out = d1::video_region(&s(), http.as_ref(), r#"{"x":1}"#, 4.0, 0.5, 30.0).unwrap();
    VideoRegionOutput::from_value(&out).unwrap();
    assert_eq!(out["action"], "densify");
    assert_eq!(out["suggested_interval_s"], 2.0);
    assert_eq!(out["ambiguity_text"], "l1");
    let req = &http.seen()[0];
    assert!(req.url.ends_with("/systemone"));
    assert_eq!(req.url, "https://api.liquid.ai/decisions/v1/systemone");
    assert_eq!(req.header("authorization"), Some("Bearer k"));
    let body = req.json();
    assert_eq!(body["model"], "d1:latest");
    assert_eq!(body["state"], json!({"region": r#"{"x":1}"#}));
    assert!(body.get("images").is_none() && body.get("audio").is_none());
    // Questions keep the Python order (labels are offered to the model in this order).
    let text = String::from_utf8(req.body.clone()).unwrap();
    let pos = |k: &str| text.find(k).unwrap();
    assert!(pos("\"sufficient\"") < pos("\"densify\"") && pos("\"densify\"") < pos("\"inspect_more\""));
    assert!(pos("\"action\"") < pos("\"has_content\"") && pos("\"has_content\"") < pos("\"ambiguity\""));
}

#[test]
fn region_interval_is_clamped_and_only_for_densify() {
    let http = client(json!({"action": choice("densify"), "has_content": noul(0.9), "ambiguity": score(1.0, 4)}));
    let out = d1::video_region(&s(), http.as_ref(), "{}", 0.6, 0.5, 30.0).unwrap();
    assert_eq!(out["suggested_interval_s"], 0.5);
    let http = client(json!({"action": choice("sufficient"), "has_content": noul(0.1), "ambiguity": score(0.0, 4)}));
    let out = d1::video_region(&s(), http.as_ref(), "{}", 4.0, 0.5, 30.0).unwrap();
    assert!(out["suggested_interval_s"].is_null());
}

#[test]
fn segment_contradiction_flags_review_and_frames_go_as_images() {
    let http = client(json!({"verdict": choice("reject"), "is_highlight": noul(0.9),
                             "self_contained": noul(0.5), "quality": score(2.0, 4)}));
    let out = d1::video_segment(&s(), http.as_ref(), "a clip", &["QUJD".into()], None, 0.5).unwrap();
    VideoSegmentOutput::from_value(&out).unwrap();
    assert_eq!(out["verdict"], "flag_review"); // "a highlight" yet "reject": a human decides
    assert_eq!(http.seen()[0].json()["images"], json!([{"content_type": "image/jpeg", "base64": "QUJD"}]));
}

#[test]
fn segment_verdict_tightening() {
    let run = |verdict: &str, highlight: f64, complete: f64, duration: Option<f64>| {
        let http = client(json!({"verdict": choice(verdict), "is_highlight": noul(highlight),
                                 "self_contained": noul(complete), "quality": score(2.0, 4)}));
        d1::video_segment(&s(), http.as_ref(), "c", &["F".into()], duration, 0.5).unwrap()["verdict"].clone()
    };
    assert_eq!(run("needs_evidence", 0.8, 0.6, Some(3.0)), "accept"); // confident complete highlight
    assert_eq!(run("needs_evidence", 0.8, 0.6, Some(0.2)), "needs_evidence"); // too short
    assert_eq!(run("accept", 0.5, 0.6, Some(0.2)), "needs_evidence");
    assert_eq!(run("accept", 0.2, 0.6, None), "flag_review"); // "accept" yet not a highlight
    assert_eq!(run("accept", 0.5, 0.6, None), "accept");
}

#[test]
fn boundary_verdicts_and_position() {
    let run = |scene: &str, cut: f64, pos: f64| {
        let http = client(json!({"different_scene": choice(scene), "is_cut": noul(cut), "cut_position": score(pos, 3)}));
        let out = d1::video_boundary(&s(), http.as_ref(), "t=3", &["A".into()], &["B".into()]).unwrap();
        VideoBoundaryOutput::from_value(&out).unwrap();
        assert_eq!(http.seen()[0].json()["images"].as_array().unwrap().len(), 2);
        (out["verdict"].as_str().unwrap().to_string(), out["position_hint"].as_str().unwrap().to_string())
    };
    assert_eq!(run("different_scene", 0.9, 1.0), ("boundary".into(), "at".into()));
    assert_eq!(run("same_scene", 0.1, 0.0), ("not_boundary".into(), "before".into()));
    assert_eq!(run("hard_to_tell", 0.9, 5.0), ("shift".into(), "after".into())); // clamped to the legend
    assert_eq!(run("same_scene", 0.9, 0.5).1, "before"); // round half to even, like Python
    assert_eq!(run("same_scene", 0.9, 1.5).1, "after");
}

#[test]
fn mood_sends_pcm_as_wav_audio() {
    let http = client(json!({"mood": choice("calm"), "energy": score(0.0, 4), "builds": noul(0.1)}));
    let pcm = B64.encode([0u8, 1].repeat(16000));
    let out = d1::music_mood(&s(), http.as_ref(), "intro", &pcm).unwrap();
    MusicMoodOutput::from_value(&out).unwrap();
    let audio = &http.seen()[0].json()["audio"][0];
    assert_eq!(audio["content_type"], "audio/wav");
    let wav = B64.decode(audio["base64"].as_str().unwrap()).unwrap();
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(wav.len(), 44 + 32000);
}

#[test]
fn mood_audio_is_capped_at_30_seconds_and_must_not_be_empty() {
    let http = client(json!({"mood": choice("calm"), "energy": score(0.0, 4), "builds": noul(0.1)}));
    let pcm = B64.encode(vec![0u8; 16000 * 2 * 31]);
    d1::music_mood(&s(), http.as_ref(), "x", &pcm).unwrap();
    let wav = B64.decode(http.seen()[0].json()["audio"][0]["base64"].as_str().unwrap()).unwrap();
    assert_eq!(wav.len(), 44 + 16000 * 2 * 30);
    assert_eq!(d1::music_mood(&s(), http.as_ref(), "x", "").unwrap_err().0, "audio decoded to zero samples");
}

#[test]
fn errors_become_d1error() {
    let none = FakeTransport::new(|_| panic!("must not be called"));
    let no_key = Settings { liquid_api_key: String::new(), ..Settings::default() };
    let e = d1::ask(&no_key, &none, &json!({}), &json!({}), &[], None).unwrap_err();
    assert!(e.0.contains("LIQUID_API_KEY"));

    let bad = FakeTransport::new(|_| Ok(HttpResponse::new(401, "nope")));
    let e = d1::ask(&s(), &bad, &json!({}), &json!({}), &[], None).unwrap_err();
    assert_eq!(e, D1Error("d1 HTTP 401: nope".into()));

    let down = FakeTransport::new(|_| Err("timed out".into()));
    assert_eq!(d1::ask(&s(), &down, &json!({}), &json!({}), &[], None).unwrap_err().0, "d1 request failed: timed out");

    let no_answers = FakeTransport::new(|_| Ok(HttpResponse::json(200, &json!({"model": "d1"}))));
    assert!(d1::ask(&s(), &no_answers, &json!({}), &json!({}), &[], None).unwrap_err().0.contains("no answers"));

    // A label outside the criteria never passes.
    let http = client(json!({"action": choice("dance"), "concern": choice("none")}));
    assert!(d1::music_sequence(&s(), http.as_ref(), "p").unwrap_err().0.contains("label"));

    let http = client(json!({"action": noul(0.5), "concern": choice("none")}));
    assert!(d1::music_sequence(&s(), http.as_ref(), "p").unwrap_err().0.contains("is not a choice"));

    let http = client(json!({"look": choice("lush"), "exposure": {"type": "score", "score": 1, "legend": {}}}));
    assert!(d1::shot_look(&s(), http.as_ref(), "c", "F").unwrap_err().0.contains("malformed score"));
}

#[test]
fn shot_look_sends_the_frame_and_reads_exposure() {
    let http = client(json!({"look": choice("lush"), "exposure": score(0.0, 3)}));
    let out = d1::shot_look(&s(), http.as_ref(), "drone over river", "QUJD").unwrap();
    ShotLookOutput::from_value(&out).unwrap();
    assert_eq!((out["look"].as_str(), out["exposure_level"].as_i64()), (Some("lush"), Some(0)));
    assert_eq!(http.seen()[0].json()["images"][0]["base64"], "QUJD");
}

#[test]
fn continuity_reads_relation_and_change() {
    let http = client(json!({"relation": choice("same_scene"), "shared_subjects": noul(0.8), "change_magnitude": score(1.2, 4)}));
    let out = d1::video_continuity(&s(), http.as_ref(), "ctx", &[]).unwrap();
    assert_eq!(out["relation"], "same_scene");
    assert_eq!(out["change_level"], 1);
    assert_eq!(out["change_text"], "l1");
    assert!(http.seen()[0].json().get("images").is_none());
}
