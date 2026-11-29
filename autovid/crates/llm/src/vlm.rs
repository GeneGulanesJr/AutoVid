//! Cloud VLM adapter — the primary video-understanding model.
//!
//! Speaks the OpenAI-compatible chat-completions API (Z.ai GLM-V, `OpenAI`, any compatible
//! gateway) with image parts as data URIs. Window answers must be strict JSON matching
//! [`WindowAnalysis`]; malformed answers are retried up to `vlm_max_retries` and then surface
//! as an error ("VLMUnavailable": every error this module returns is one).

use std::sync::Mutex;
use std::time::Duration;

use autovid_core::config::Settings;
use autovid_core::{AskJson, Error, Result};
use serde::Serialize;
use serde_json::{Value, json};

use crate::http::{Transport, UreqTransport, head, status_error};

pub const CAMERA_MOTIONS: [&str; 7] = ["static", "pan", "tilt", "zoom", "handheld", "dolly", "other"];

const SYSTEM_PROMPT: &str = "You analyze sampled frames from one window of a raw video. \
Answer with STRICT JSON only (no markdown, no prose) with exactly these keys:
\"description\": one or two factual sentences about what happens in this window;
\"activity\": the main activity or null;
\"objects\": notable visible objects (list of short strings);
\"foods\": specific dishes or drinks that are the subject of these frames, named \
as a menu would (e.g. \"pork siomai\", \"iced milk tea\"); only real food or drink physically \
present, not pictures on menus, signs or posters, and not tableware; [] if none;
\"environment\": the setting/location type or null;
\"camera_motion\": one of static|pan|tilt|zoom|handheld|dolly|other or null;
\"highlight_score\": 0.0-1.0, how much a rough cut should want this window;
\"uncertainty\": 0.0-1.0, how unsure you are given only these sampled frames;
\"continues_previous\": whether this window appears to continue the scene \
described in the preceding context (true) or starts a new one (false).";

const NO_KEY: &str = "no AUTOVID_VLM_API_KEY configured";

/// One analyzed window of one asset — a row of the temporal map.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WindowAnalysis {
    pub description: String,
    pub activity: Option<String>,
    pub objects: Vec<String>,
    /// Dishes/drinks that are the subject of the shot (not tableware); empty if not food footage.
    pub foods: Vec<String>,
    pub environment: Option<String>,
    /// One of [`CAMERA_MOTIONS`].
    pub camera_motion: Option<String>,
    pub highlight_score: f64,
    pub uncertainty: f64,
    pub continues_previous: bool,
}

impl WindowAnalysis {
    /// Validate a model answer like the Python pydantic model (lax: numeric strings, "true").
    pub fn from_value(v: &Value) -> std::result::Result<Self, String> {
        let obj = v.as_object().ok_or("WindowAnalysis: input should be an object")?;
        let bad = |field: &str, why: &str| format!("validation error for WindowAnalysis: {field}: {why}");
        let opt_str = |field: &str| -> std::result::Result<Option<String>, String> {
            match obj.get(field) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => Ok(Some(s.clone())),
                Some(_) => Err(bad(field, "input should be a valid string")),
            }
        };
        let str_list = |field: &str| -> std::result::Result<Vec<String>, String> {
            match obj.get(field) {
                None => Ok(Vec::new()),
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|i| i.as_str().map(str::to_string).ok_or_else(|| bad(field, "items should be strings")))
                    .collect(),
                Some(_) => Err(bad(field, "input should be a valid list")),
            }
        };
        let unit = |field: &str, default: f64| -> std::result::Result<f64, String> {
            let x = match obj.get(field) {
                None => default,
                Some(v) => lax_f64(v).ok_or_else(|| bad(field, "input should be a valid number"))?,
            };
            if (0.0..=1.0).contains(&x) { Ok(x) } else { Err(bad(field, "should be between 0 and 1")) }
        };
        let description = match obj.get("description") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            Some(Value::String(_)) => return Err(bad("description", "should have at least 1 character")),
            None => return Err(bad("description", "field required")),
            Some(_) => return Err(bad("description", "input should be a valid string")),
        };
        let camera_motion = opt_str("camera_motion")?;
        if let Some(m) = &camera_motion
            && !CAMERA_MOTIONS.contains(&m.as_str())
        {
            return Err(bad("camera_motion", &format!("input should be one of {}", CAMERA_MOTIONS.join("|"))));
        }
        let continues_previous = match obj.get("continues_previous") {
            None => false,
            Some(v) => lax_bool(v).ok_or_else(|| bad("continues_previous", "input should be a valid boolean"))?,
        };
        Ok(Self {
            description,
            activity: opt_str("activity")?,
            objects: str_list("objects")?,
            foods: str_list("foods")?,
            environment: opt_str("environment")?,
            camera_motion,
            highlight_score: unit("highlight_score", 0.0)?,
            uncertainty: unit("uncertainty", 0.5)?,
            continues_previous,
        })
    }
}

fn lax_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn lax_bool(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => match n.as_f64() {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        },
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// First balanced JSON object in the answer, tolerating markdown fences and inline reasoning.
pub fn extract_json(text: &str) -> std::result::Result<Value, String> {
    if text.is_empty() {
        return Err("empty answer".into());
    }
    // re.sub(r"```(?:json)?", "", text)
    let mut unfenced = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("```") {
        unfenced.push_str(&rest[..i]);
        rest = &rest[i + 3..];
        rest = rest.strip_prefix("json").unwrap_or(rest);
    }
    unfenced.push_str(rest);
    // re.sub(r"<think>.*?</think>", "", text, flags=re.S): MiniMax-M3 inlines its reasoning.
    let mut text = String::with_capacity(unfenced.len());
    let mut rest = unfenced.as_str();
    while let Some(open) = rest.find("<think>") {
        let Some(close) = rest[open + 7..].find("</think>") else { break };
        text.push_str(&rest[..open]);
        rest = &rest[open + 7 + close + 8..];
    }
    text.push_str(rest);

    let start = text.find('{').ok_or("no JSON object in answer")?;
    // Prefer parsing everything from the first '{' — brace counting alone truncates objects
    // whose string values contain '}'. The balanced scan only handles trailing prose.
    if let Ok(v) = serde_json::from_str(&text[start..]) {
        return Ok(v);
    }
    let mut depth = 0i64;
    for (i, b) in text.bytes().enumerate().skip(start) {
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return serde_json::from_str(&text[start..=i]).map_err(|e| e.to_string());
            }
        }
    }
    Err("unbalanced JSON in answer".into())
}

/// Tokens of one call, as the API's `usage` reported them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Usage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
}

/// One failed attempt: an HTTP failure (backed off; `permanent` = a 4xx that cannot succeed)
/// or a bad answer (retried at once).
enum Failure {
    Http { detail: String, permanent: bool },
    Answer(String),
}

/// What an answer parser decided.
enum Parsed<T> {
    Done(T),
    /// Ask again without logging a failure (e.g. maximal uncertainty).
    Again(String),
}

/// Model ids from an OpenAI-style `GET {base_url}/models`.
///
/// Sends both auth styles so the same call works for Anthropic (x-api-key + anthropic-version)
/// and OpenAI-compatible providers (Bearer).
pub fn list_models(base_url: &str, api_key: &str, http: &dyn Transport) -> Result<Vec<String>> {
    if api_key.is_empty() {
        return Err(Error::new("no API key configured"));
    }
    let url = base_url.trim_end_matches('/').to_string() + "/models";
    let bearer = format!("Bearer {api_key}");
    let headers = [("Authorization", bearer.as_str()), ("x-api-key", api_key), ("anthropic-version", "2023-06-01")];
    let fail = |e: String| Error::new(format!("could not list models from {base_url}: {e}"));
    let resp = http.send("GET", &url, &headers, None, Duration::from_secs(15)).map_err(fail)?;
    if !(200..300).contains(&resp.status) {
        return Err(fail(status_error(resp.status, &url)));
    }
    let payload: Value = serde_json::from_str(&resp.body).map_err(|e| fail(e.to_string()))?;
    let mut ids = payload["data"]
        .as_array()
        .ok_or_else(|| fail("'data'".into()))?
        .iter()
        .map(|m| m["id"].as_str().map(str::to_string).ok_or_else(|| fail("'id'".into())))
        .collect::<Result<Vec<_>>>()?;
    ids.sort();
    Ok(ids)
}

/// Thin sync client; one HTTP call per window.
pub struct VlmClient {
    pub settings: Settings,
    http: Box<dyn Transport>,
    usage: Mutex<Vec<Usage>>,
}

impl VlmClient {
    /// A client over the real HTTP transport.
    pub fn new(settings: Settings) -> Self {
        Self::with_transport(settings, Box::new(UreqTransport::default()))
    }

    /// A client over any transport (tests pass a [`crate::FakeTransport`]).
    pub fn with_transport(settings: Settings, http: Box<dyn Transport>) -> Self {
        Self { settings, http, usage: Mutex::new(Vec::new()) }
    }

    pub fn configured(&self) -> bool {
        !self.settings.vlm_api_key.is_empty()
    }

    /// Token usage of every call so far (one entry per answered attempt).
    pub fn usage(&self) -> Vec<Usage> {
        self.usage.lock().unwrap().clone()
    }

    /// The usage so far, clearing it (Python: read `vlm.usage`, then `vlm.usage.clear()`).
    pub fn take_usage(&self) -> Vec<Usage> {
        std::mem::take(&mut *self.usage.lock().unwrap())
    }

    fn url(&self) -> String {
        self.settings.vlm_base_url.trim_end_matches('/').to_string() + "/chat/completions"
    }

    fn post(&self, body: &Value, timeout: Duration) -> std::result::Result<String, Failure> {
        let url = self.url();
        let bearer = format!("Bearer {}", self.settings.vlm_api_key);
        let headers = [("Authorization", bearer.as_str()), ("Content-Type", "application/json")];
        let bytes = serde_json::to_vec(body).expect("JSON body");
        match self.http.send("POST", &url, &headers, Some(&bytes), timeout) {
            Err(e) => Err(Failure::Http { detail: e, permanent: false }),
            Ok(r) if (200..300).contains(&r.status) => Ok(r.body),
            Ok(r) => Err(Failure::Http {
                // The server's own explanation: a bare "400 Bad Request" hid `temperature` once.
                detail: format!("{} — {}", status_error(r.status, &url), head(r.body.trim(), 300)),
                // A client error (bad key, parameter, model) cannot succeed on retry; 408/429 can.
                permanent: (400..500).contains(&r.status) && r.status != 408 && r.status != 429,
            }),
        }
    }

    /// POST one chat completion, retrying transient failures, and hand `choices[0]` to `parse`
    /// (with the attempt number). 429 / 5xx / network errors back off; bad answers retry at once.
    fn chat_with<T>(
        &self,
        body: &Value,
        what: &str,
        mut parse: impl FnMut(&Value, u32) -> std::result::Result<Parsed<T>, String>,
    ) -> Result<T> {
        let retries = self.settings.vlm_max_retries;
        let timeout = Duration::from_secs_f64(self.settings.vlm_timeout_s);
        let mut last_error = String::from("None");
        for attempt in 0..=retries {
            let outcome = self.post(body, timeout).and_then(|text| {
                let payload: Value = serde_json::from_str(&text).map_err(|e| Failure::Answer(e.to_string()))?;
                let usage = payload.get("usage").filter(|u| u.is_object());
                let tokens = |k: &str| usage.and_then(|u| u.get(k)).map_or(0, py_int);
                self.usage.lock().unwrap().push(Usage {
                    prompt_tokens: tokens("prompt_tokens"),
                    completion_tokens: tokens("completion_tokens"),
                });
                let choice = payload
                    .get("choices")
                    .ok_or_else(|| Failure::Answer("'choices'".into()))?
                    .get(0)
                    .ok_or_else(|| Failure::Answer("list index out of range".into()))?;
                parse(choice, attempt).map_err(Failure::Answer)
            });
            match outcome {
                Ok(Parsed::Done(t)) => return Ok(t),
                Ok(Parsed::Again(why)) => last_error = why,
                Err(Failure::Answer(e)) => {
                    eprintln!("warning: {what} attempt {} failed: {e}", attempt + 1);
                    last_error = e;
                }
                Err(Failure::Http { detail, permanent }) => {
                    eprintln!("warning: {what} attempt {} failed: {detail}", attempt + 1);
                    last_error = detail;
                    if permanent {
                        break;
                    }
                    if attempt < retries {
                        std::thread::sleep(Duration::from_secs_f64((2.0 * 2f64.powi(attempt as i32)).min(8.0)));
                    }
                }
            }
        }
        Err(Error::new(format!("{what} failed after retries: {last_error}")))
    }

    /// One chat completion's answer text (an empty answer is a retried failure).
    fn chat(&self, body: &Value, what: &str) -> Result<String> {
        self.chat_with(body, what, |choice, _| {
            let message = choice.get("message").ok_or("'message'")?;
            match message.get("content") {
                Some(Value::String(s)) if !s.is_empty() => Ok(Parsed::Done(s.clone())),
                // Reasoning models can spend the whole budget thinking and return no answer.
                _ => Err(format!(
                    "empty answer (finish_reason={}); raise AUTOVID_VLM_MAX_TOKENS if it is 'length'",
                    choice.get("finish_reason").map_or("None".into(), py_str)
                )),
            }
        })
    }

    /// One tiny call proving the key, base URL and model work; the error carries the reason.
    pub fn ping(&self) -> Result<()> {
        if !self.configured() {
            return Err(Error::new(NO_KEY));
        }
        let body = json!({"model": self.settings.vlm_model, "max_tokens": 16,
                          "messages": [{"role": "user", "content": "Reply with OK."}]});
        let timeout = Duration::from_secs_f64(self.settings.vlm_timeout_s.min(30.0));
        match self.post(&body, timeout) {
            Ok(_) => Ok(()),
            Err(Failure::Http { detail, .. } | Failure::Answer(detail)) => Err(Error::new(format!(
                "VLM check failed ({} @ {}): {detail}",
                self.settings.vlm_model, self.settings.vlm_base_url
            ))),
        }
    }

    /// Text-only completion (no images) — the Storyboard Agent's channel.
    ///
    /// Same endpoint, key, retry/backoff and usage accounting as [`Self::describe_window`]; the
    /// answer is raw text. `temperature` is only sent when given: newer models reject it.
    pub fn complete_text(&self, system: &str, user: &str, model: Option<&str>, temperature: Option<f64>) -> Result<String> {
        if !self.configured() {
            return Err(Error::new(NO_KEY));
        }
        let model = model.filter(|m| !m.is_empty()).unwrap_or(&self.settings.vlm_model);
        let mut body = json!({
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.settings.vlm_max_tokens,
        });
        if let Some(t) = temperature {
            body["temperature"] = json!(t);
        }
        self.chat(&body, "text completion")
    }

    /// Chat call that must answer with one JSON object (one re-ask for a malformed answer).
    /// Text-only questions go to `agent_model` when it is set.
    pub fn ask_json(&self, system: &str, user: &str) -> Result<Value> {
        self.ask_json_content(system, Value::String(user.to_string()))
    }

    /// [`Self::ask_json`] with content parts (`{"type":"text"…}`, `{"type":"image_url"…}`):
    /// image questions always go to the VLM model.
    pub fn ask_json_parts(&self, system: &str, parts: Vec<Value>) -> Result<Value> {
        self.ask_json_content(system, Value::Array(parts))
    }

    fn ask_json_content(&self, system: &str, user: Value) -> Result<Value> {
        if !self.configured() {
            return Err(Error::new(NO_KEY));
        }
        let text_only = user.is_string();
        let model = if text_only && !self.settings.agent_model.is_empty() {
            &self.settings.agent_model
        } else {
            &self.settings.vlm_model
        };
        let body = json!({
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.settings.vlm_max_tokens,
        });
        let mut last_error = String::new();
        for _ in 0..2 {
            match extract_json(&self.chat(&body, "LLM call")?) {
                Ok(v) => return Ok(v),
                Err(e) => last_error = e,
            }
        }
        Err(Error::new(format!("LLM answer was not JSON: {last_error}")))
    }

    /// Analyze one window: `frames` is `[(ts, b64_jpeg), …]` in order.
    pub fn describe_window(
        &self,
        frames: &[(f64, String)],
        previous_description: Option<&str>,
        window_hint: &str,
    ) -> Result<WindowAnalysis> {
        if !self.configured() {
            return Err(Error::new(NO_KEY));
        }
        let ts_line = frames
            .iter()
            .enumerate()
            .map(|(i, (ts, _))| format!("frame {} at t={ts:.2}s", i + 1))
            .collect::<Vec<_>>()
            .join(", ");
        let mut parts = vec![json!({"type": "text", "text": format!("Frames in this window, in order: {ts_line}.")})];
        for (_, b64) in frames {
            parts.push(json!({"type": "image_url", "image_url": {"url": data_uri(b64)}}));
        }
        if let Some(prev) = previous_description.filter(|p| !p.is_empty()) {
            parts.push(json!({"type": "text", "text": format!("Previous window (for continuity): {prev}")}));
        }
        if !window_hint.is_empty() {
            parts.push(json!({"type": "text", "text": window_hint}));
        }
        parts.push(json!({"type": "text", "text": "Return the JSON object now."}));
        let body = json!({
            "model": self.settings.vlm_model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": parts}],
            "max_tokens": self.settings.vlm_max_tokens,
        });
        let retries = self.settings.vlm_max_retries;
        self.chat_with(&body, "VLM call", |choice, attempt| {
            let content = choice.get("message").ok_or("'message'")?.get("content").ok_or("'content'")?;
            let text = match content {
                Value::Null => "",
                Value::String(s) => s,
                _ => return Err("expected string or bytes-like object".into()),
            };
            let analysis = WindowAnalysis::from_value(&extract_json(text)?)?;
            if analysis.uncertainty >= 0.99 && attempt < retries {
                // An answer that admits total uncertainty is worth one re-ask.
                return Ok(Parsed::Again("model returned maximal uncertainty".into()));
            }
            Ok(Parsed::Done(analysis))
        })
    }
}

impl AskJson for VlmClient {
    fn ask_json(&self, system: &str, prompt: &str) -> Result<Value> {
        VlmClient::ask_json(self, system, prompt)
    }
}

/// A base64 JPEG as an `image_url` data URI.
pub fn data_uri(b64: &str) -> String {
    format!("data:image/jpeg;base64,{b64}")
}

/// Python's `int(x or 0)` for a JSON value.
fn py_int(v: &Value) -> i64 {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(0),
        Value::String(s) => s.trim().parse().unwrap_or(0),
        Value::Bool(b) => i64::from(*b),
        _ => 0,
    }
}

/// Python's `str(x)` for a JSON value (strings unquoted, null as None).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}
