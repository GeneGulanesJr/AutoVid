//! VLM adapter tests: request shape, JSON robustness, retries (fake transport, never the real API).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use autovid_core::AskJson;
use autovid_core::config::Settings;
use autovid_llm::http::Request;
use autovid_llm::vlm::{Usage, extract_json, list_models};
use autovid_llm::{FakeTransport, HttpResponse, VlmClient};
use serde_json::{Value, json};

fn good_analysis() -> Value {
    json!({
        "description": "A person walks through a market.",
        "activity": "walking",
        "objects": ["stalls", "umbrellas"],
        "environment": "outdoor market",
        "camera_motion": "handheld",
        "highlight_score": 0.7,
        "uncertainty": 0.2,
        "continues_previous": false,
    })
}

fn completion(content: &str) -> HttpResponse {
    HttpResponse::json(200, &json!({
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 60},
    }))
}

fn test_settings() -> Settings {
    Settings {
        vlm_api_key: "test-key".into(),
        vlm_base_url: "https://vlm.test/api".into(),
        vlm_model: "vlm-test-1".into(),
        vlm_max_retries: 1,
        ..Settings::default()
    }
}

fn client(fake: &Arc<FakeTransport>) -> VlmClient {
    VlmClient::with_transport(test_settings(), Box::new(fake.clone()))
}

fn fake(f: impl Fn(&Request) -> Result<HttpResponse, String> + Send + Sync + 'static) -> Arc<FakeTransport> {
    Arc::new(FakeTransport::new(f))
}

fn frames() -> Vec<(f64, String)> {
    vec![(0.0, "AAAA".into()), (2.0, "BBBB".into())]
}

#[test]
fn describe_window_posts_images_and_parses_json() {
    let http = fake(|_| Ok(completion(&good_analysis().to_string())));
    let c = client(&http);
    let out = c.describe_window(&frames(), Some("prior scene"), "").unwrap();

    assert_eq!(out.description, "A person walks through a market.");
    assert_eq!(out.activity.as_deref(), Some("walking"));
    assert!((out.highlight_score - 0.7).abs() < 1e-9);
    assert_eq!(out.camera_motion.as_deref(), Some("handheld"));
    let req = &http.seen()[0];
    assert_eq!(req.url, "https://vlm.test/api/chat/completions");
    assert_eq!(req.header("authorization"), Some("Bearer test-key"));
    let body = req.json();
    assert_eq!(body["model"], "vlm-test-1");
    let content = body["messages"][1]["content"].as_array().unwrap();
    let images: Vec<&Value> = content.iter().filter(|p| p["type"] == "image_url").collect();
    let texts: Vec<&str> = content.iter().filter(|p| p["type"] == "text").map(|p| p["text"].as_str().unwrap()).collect();
    assert_eq!(images.len(), 2);
    assert!(images[0]["image_url"]["url"].as_str().unwrap().starts_with("data:image/jpeg;base64,AAAA"));
    assert!(texts.iter().any(|t| t.contains("t=2.00s")));
    assert!(texts.iter().any(|t| t.contains("prior scene")));
    assert_eq!(c.usage(), vec![Usage { prompt_tokens: 120, completion_tokens: 60 }]);
}

#[test]
fn describe_window_tolerates_markdown_fences() {
    let fenced = format!("Here you go:\n```json\n{}\n```", good_analysis());
    let http = fake(move |_| Ok(completion(&fenced)));
    assert_eq!(client(&http).describe_window(&frames(), None, "").unwrap().activity.as_deref(), Some("walking"));
}

#[test]
fn describe_window_retries_on_bad_json() {
    let n = Arc::new(AtomicUsize::new(0));
    let calls = n.clone();
    let http = fake(move |_| {
        let i = calls.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(completion(&if i > 1 { good_analysis().to_string() } else { "not json at all".into() }))
    });
    let out = client(&http).describe_window(&frames(), None, "").unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 2);
    assert_eq!(out.description, "A person walks through a market.");
}

#[test]
fn describe_window_fails_after_retries() {
    let http = fake(|_| Ok(completion("garbage")));
    let c = client(&http);
    assert!(c.describe_window(&frames(), None, "").is_err());
    assert_eq!(c.usage().len(), 2); // both attempts' usage recorded
}

#[test]
fn describe_window_requires_api_key() {
    let c = VlmClient::with_transport(Settings::default(), Box::new(FakeTransport::new(|_| panic!("no call"))));
    let e = c.describe_window(&frames(), None, "").unwrap_err();
    assert!(e.to_string().contains("API_KEY"));
}

#[test]
fn describe_window_reasks_on_maximal_uncertainty() {
    let n = Arc::new(AtomicUsize::new(0));
    let calls = n.clone();
    let http = fake(move |_| {
        calls.fetch_add(1, Ordering::SeqCst);
        let mut a = good_analysis();
        a["uncertainty"] = json!(1.0);
        Ok(completion(&a.to_string()))
    });
    // The last attempt's answer stands even if it is maximally unsure.
    assert!((client(&http).describe_window(&frames(), None, "").unwrap().uncertainty - 1.0).abs() < 1e-9);
    assert_eq!(n.load(Ordering::SeqCst), 2);
}

#[test]
fn list_models_sends_both_auth_styles_and_sorts() {
    let http = fake(|_| Ok(HttpResponse::json(200, &json!({"data": [{"id": "b-model"}, {"id": "a-model"}]}))));
    let ids = list_models("https://vlm.test/v1/", "k", http.as_ref()).unwrap();
    assert_eq!(ids, vec!["a-model", "b-model"]);
    let req = &http.seen()[0];
    assert_eq!(req.method, "GET");
    assert_eq!(req.url, "https://vlm.test/v1/models");
    assert_eq!(req.header("authorization"), Some("Bearer k"));
    assert_eq!(req.header("x-api-key"), Some("k"));
}

#[test]
fn list_models_errors_are_errors() {
    let http = fake(|_| Ok(HttpResponse::new(401, "")));
    assert!(list_models("https://vlm.test/v1", "k", http.as_ref()).is_err());
    assert!(list_models("https://vlm.test/v1", "", http.as_ref()).is_err());
}

#[test]
fn ping_ok_and_failure_carries_the_servers_reason() {
    let ok = fake(|_| Ok(completion("OK")));
    client(&ok).ping().unwrap();

    let bad = fake(|_| {
        Ok(HttpResponse::json(400, &json!({"error": {"message": "`temperature` is deprecated for this model."}})))
    });
    let e = client(&bad).ping().unwrap_err().to_string();
    assert!(e.contains("temperature") && e.contains("deprecated"), "{e}");
    assert!(e.contains("400 Bad Request"), "{e}");
}

#[test]
fn client_errors_are_not_retried_but_server_errors_are() {
    let respond = |status: u16| fake(move |_| Ok(HttpResponse::json(status, &json!({"error": {"message": "nope"}}))));
    let one = vec![(0.0, "AAAA".to_string())];

    let http = respond(400); // vlm_max_retries = 1
    let e = client(&http).describe_window(&one, None, "").unwrap_err();
    assert!(e.to_string().contains("nope"));
    assert_eq!(http.seen().len(), 1); // a 400 cannot succeed later

    let http = respond(503);
    assert!(client(&http).describe_window(&one, None, "").is_err());
    assert_eq!(http.seen().len(), 2); // transient: retried
}

#[test]
fn network_errors_are_retried() {
    let http = fake(|_| Err("connection refused".into()));
    let e = client(&http).complete_text("s", "u", None, None).unwrap_err().to_string();
    assert_eq!(http.seen().len(), 2);
    assert!(e.starts_with("text completion failed after retries: connection refused"), "{e}");
}

#[test]
fn ask_json_sends_text_only_questions_to_the_agent_model() {
    let http = fake(|_| Ok(completion(r#"{"ok": 1}"#)));
    let settings = Settings { vlm_api_key: "k".into(), vlm_model: "vision".into(), agent_model: "text".into(), ..Settings::default() };
    let c = VlmClient::with_transport(settings, Box::new(http.clone()));
    assert_eq!(c.ask_json("sys", "plain text").unwrap(), json!({"ok": 1}));
    c.ask_json_parts("sys", vec![json!({"type": "text", "text": "with images"})]).unwrap();
    AskJson::ask_json(&c, "sys", "via the trait").unwrap();
    let models: Vec<Value> = http.seen().iter().map(|r| r.json()["model"].clone()).collect();
    assert_eq!(models, vec![json!("text"), json!("vision"), json!("text")]);
    assert_eq!(http.seen()[0].json()["max_tokens"], 4096);
}

#[test]
fn ask_json_reasks_once_then_fails() {
    let http = fake(|_| Ok(completion("no json here")));
    let c = client(&http);
    let e = c.ask_json("sys", "q").unwrap_err().to_string();
    assert_eq!(e, "LLM answer was not JSON: no JSON object in answer");
    assert_eq!(http.seen().len(), 2);
}

#[test]
fn empty_answers_name_the_token_budget() {
    let http = fake(|_| {
        Ok(HttpResponse::json(200, &json!({"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})))
    });
    let e = client(&http).complete_text("s", "u", None, Some(0.2)).unwrap_err().to_string();
    assert!(e.contains("finish_reason=length") && e.contains("AUTOVID_VLM_MAX_TOKENS"), "{e}");
    assert_eq!(http.seen()[0].json()["temperature"], 0.2);
}

#[test]
fn extract_json_skips_inline_reasoning() {
    let answer = "<think>keys {title, beats}; pick {s1}</think>\n\n{\"title\": \"Us\", \"beats\": []}";
    assert_eq!(extract_json(answer).unwrap(), json!({"title": "Us", "beats": []}));
}

#[test]
fn extract_json_handles_braces_in_strings_and_trailing_prose() {
    assert_eq!(extract_json(r#"x {"a": "}"} "#).unwrap(), json!({"a": "}"}));
    assert_eq!(extract_json(r#"{"a": 1} and then {"b": 2}"#).unwrap(), json!({"a": 1}));
    assert_eq!(extract_json("").unwrap_err(), "empty answer");
    assert_eq!(extract_json("```").unwrap_err(), "no JSON object in answer");
    assert_eq!(extract_json("{\"a\": {").unwrap_err(), "unbalanced JSON in answer");
}
