//! Ports of the Python `tests/test_web.py` and `tests/test_app.py` (CLI-only parts excluded): the
//! router called in-process over temp catalogs; every model call goes to a fake transport.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use autovid_core::config::{Settings, repo_root};
use autovid_core::db;
use autovid_core::edl::{Edl, EdlItem};
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_llm::decisions::DecisionError;
use autovid_llm::vlm::Usage;
use autovid_llm::{DecisionClient, FakeTransport, HttpResponse, WindowAnalysis};
use serde_json::{Value, json};

use crate::http::{Incoming, Reply, host_allowed, parse_range, percent_decode, split_url};
use crate::settings_store::{SETTING_GROUPS, current_settings_view, mask_secret, upsert_env_values};
use crate::{App, Conns};

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("autovid-web-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// No `.env`, no keys, no d1 calls.
fn hermetic(dir: &Path) -> Settings {
    Settings { data_dir: dir.join("catalog"), decision_mode: "heuristic".into(), ..Settings::default() }
}

fn offline() -> Arc<FakeTransport> {
    Arc::new(FakeTransport::new(|r| Err(format!("offline test, refused {}", r.url))))
}

/// A chat-completions answer whose message is `content`.
fn chat(content: &str) -> HttpResponse {
    HttpResponse::json(
        200,
        &json!({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
    )
}

/// The release engine of this workspace, when it has been built.
fn engine() -> Option<PathBuf> {
    Some(repo_root().join("target").join("release").join(format!("autovid-engine{}", std::env::consts::EXE_SUFFIX)))
        .filter(|p| p.is_file())
}

/// The router in-process; removes `dir` when dropped.
struct Client {
    app: Arc<App>,
    conns: Conns,
    dir: PathBuf,
}

impl Client {
    fn new(dir: &Path, settings: Settings) -> Self {
        Self::with(dir, settings, offline(), |_| {})
    }

    fn with(dir: &Path, settings: Settings, http: Arc<FakeTransport>, tweak: impl FnOnce(&mut App)) -> Self {
        let mut app = App::new(settings);
        app.env_path = dir.join(".env");
        app.http = http;
        if let Some(engine) = engine() {
            app.engine = engine;
        }
        tweak(&mut app);
        Self { app: Arc::new(app), conns: Conns::default(), dir: dir.to_path_buf() }
    }

    fn reply(&mut self, method: &str, url: &str, body: Option<Value>) -> Reply {
        let raw = body.map_or_else(String::new, |b| b.to_string());
        let rq = Incoming { method, url, host: Some("127.0.0.1"), content_type: Some("application/json"), body: raw.as_bytes() };
        self.app.handle(&mut self.conns, &rq)
    }

    fn call(&mut self, method: &str, url: &str, body: Option<Value>) -> (u16, Value) {
        match self.reply(method, url, body) {
            Reply::Json(status, v) => (status, v),
            Reply::Html(page) => (200, page.into()),
            Reply::File { path, .. } => (200, json!({"file": path})),
        }
    }

    fn ok(&mut self, method: &str, url: &str, body: Option<Value>) -> Value {
        let (status, v) = self.call(method, url, body);
        assert_eq!(status, 200, "{method} {url}: {v}");
        v
    }

    fn get(&mut self, url: &str) -> Value {
        self.ok("GET", url, None)
    }

    fn post(&mut self, url: &str, body: Value) -> Value {
        self.ok("POST", url, Some(body))
    }

    /// Poll a background job to completion.
    fn await_job(&mut self, job: &Value) -> Value {
        let deadline = Instant::now() + Duration::from_secs(300);
        let url = format!("/api/jobs/{}", job["id"].as_str().expect("a job view"));
        while Instant::now() < deadline {
            let j = self.get(&url);
            if j["state"] != "running" {
                return j;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        panic!("job {job} did not finish");
    }

    fn segment_ids(&mut self) -> Vec<i64> {
        self.get("/api/segments").as_array().unwrap().iter().map(|s| s["id"].as_i64().unwrap()).collect()
    }

    fn make_edl(&mut self, name: &str, items: Vec<EdlItem>) -> String {
        let board = Edl {
            name: name.into(),
            objective: "test".into(),
            style: "cinematic".into(),
            target_duration_s: 9.0,
            items,
            ..Edl::default()
        };
        self.post("/api/edls", serde_json::to_value(board).unwrap())["id"].as_str().unwrap().to_string()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.conns = Conns::default(); // close the catalog before removing it
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Concatenated distinct sources (160x120 at 12 fps) → hard cuts at `scene_s`, `2*scene_s`, …
fn make_multiscene_video(path: &Path, scene_s: f64, scenes: usize) -> PathBuf {
    let spec = format!("duration={scene_s}:size=160x120:rate=12");
    let sources = [format!("smptebars={spec}"), format!("testsrc2={spec}"), format!("color=red:{spec}")];
    let mut a: Vec<String> = ["-y", "-v", "error"].map(String::from).to_vec();
    for i in 0..scenes {
        a.extend(["-f".into(), "lavfi".into(), "-i".into(), sources[i % sources.len()].clone()]);
    }
    let inputs = (0..scenes).map(|i| format!("[{i}:v]")).collect::<Vec<_>>().concat();
    a.extend(["-filter_complex".into(), format!("{inputs}concat=n={scenes}:v=1[v]")]);
    a.extend(["-map", "[v]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"].map(String::from));
    a.push(path.to_string_lossy().into_owned());
    let out = Command::new(ffmpeg_path(&Settings::default()).unwrap()).args(&a).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    path.to_path_buf()
}

/// Every window: a market scene.
struct MarketVlm;

impl autovid_analyze::Vlm for MarketVlm {
    fn configured(&self) -> bool {
        false
    }

    fn describe_window(&self, _: &[(f64, String)], _: Option<&str>, _: &str) -> autovid_core::Result<WindowAnalysis> {
        Ok(WindowAnalysis {
            description: "market scene".into(),
            activity: Some("walking".into()),
            objects: vec!["stalls".into()],
            foods: Vec::new(),
            environment: Some("market".into()),
            camera_motion: Some("static".into()),
            highlight_score: 0.8,
            uncertainty: 0.1,
            continues_previous: false,
        })
    }

    fn take_usage(&self) -> Vec<Usage> {
        Vec::new()
    }
}

/// The Python `client` fixture: a cut 3 x 3 s clip (3 accepted segments with clips), the first
/// segment pending review. Returns the folder and its settings.
fn catalog() -> (PathBuf, Settings) {
    let dir = tmp_dir();
    let settings = hermetic(&dir);
    let conn = db::connect(&settings.db_path()).unwrap();
    let clip = make_multiscene_video(&dir.join("ms.mp4"), 3.0, 3);
    let (_, asset_id) = autovid_media::ingest::ingest_file(&conn, &settings, &clip).unwrap();
    autovid_media::sampling::sample_asset(&conn, &settings, &asset_id).unwrap();
    let coarse = Settings { coarse_window_s: 3.0, ..settings.clone() };
    let heuristic = DecisionClient::new(settings.clone(), Some(&conn));
    autovid_analyze::analyze_asset(&conn, &coarse, &asset_id, &MarketVlm, &heuristic).unwrap();
    let accepting = DecisionClient::with_tools(
        Settings { decision_mode: "auto".into(), ..settings.clone() },
        Some(&conn),
        |name: &str, _: &Value| match name {
            "decision_video_boundary" => {
                Ok(json!({"verdict": "boundary", "position_hint": "at", "cut_probability": 0.9, "confidence": 0.9}))
            }
            "decision_video_segment" => Ok(json!({"verdict": "accept", "is_highlight": 0.9, "self_contained": 0.9,
                                                  "quality_level": 2, "quality_text": "", "confidence": 0.9})),
            _ => Err(DecisionError::Unavailable(format!("{name} not faked"))),
        },
    );
    autovid_analyze::cut_asset(&conn, &coarse, &asset_id, &accepting).unwrap();
    conn.execute("UPDATE segments SET review_status = 'pending' WHERE start_s = 0.0", []).unwrap();
    (dir, settings)
}

fn client() -> Client {
    let (dir, settings) = catalog();
    Client::new(&dir, settings)
}

fn items(seg_ids: &[i64]) -> Vec<EdlItem> {
    seg_ids.iter().map(|&id| EdlItem::new(id, "a_x", 0.0, 3.0)).collect()
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}

// --- test_web.py -----------------------------------------------------------------------------------

#[test]
fn index_serves_html() {
    let dir = tmp_dir();
    let mut c = Client::new(&dir, hermetic(&dir));
    assert!(text(&c.get("/")).contains("AutoVid"));
}

#[test]
fn assets_segments_search_and_review() {
    let mut c = client();
    let rows = c.get("/api/assets");
    assert_eq!(rows.as_array().unwrap().len(), 1);
    assert_eq!(rows[0]["status"], "cut");
    assert_eq!(rows[0]["segments"], 3);
    assert_eq!(rows[0]["has_audio"], false);
    assert_eq!(rows[0]["duplicates"], json!([]));

    assert_eq!(c.get("/api/segments").as_array().unwrap().len(), 3);
    assert_eq!(c.get("/api/segments?q=MARKET").as_array().unwrap().len(), 3);
    assert_eq!(c.get("/api/segments?limit=2").as_array().unwrap().len(), 2);
    assert!(c.get("/api/segments")[0].get("original_name").is_some());

    let pending = c.get("/api/segments?status=pending");
    let seg_id = pending[0]["id"].as_i64().unwrap();
    let r = c.post(&format!("/api/segments/{seg_id}/review?status=approved"), Value::Null);
    assert_eq!(r["review_status"], "approved");
    assert_eq!(c.call("POST", &format!("/api/segments/{seg_id}/review?status=bogus"), None).0, 400);
    assert_eq!(c.call("POST", "/api/segments/424242/review?status=approved", None).0, 404);
}

#[test]
fn edl_create_get_put() {
    let mut c = client();
    let seg_ids = c.segment_ids();
    let edl_id = c.make_edl("web", items(&seg_ids));
    let mut fetched = c.get(&format!("/api/edls/{edl_id}"));
    let ids = |v: &Value| v["items"].as_array().unwrap().iter().map(|i| i["clip_id"].as_i64().unwrap()).collect::<Vec<_>>();
    assert_eq!(ids(&fetched), seg_ids);

    // reorder via PUT (what the UI's move buttons do, then save)
    fetched["items"].as_array_mut().unwrap().reverse();
    let updated = c.ok(
        "PUT",
        &format!("/api/edls/{edl_id}"),
        Some(json!({"name": "web", "objective": "test", "style": "cinematic", "items": fetched["items"]})),
    );
    assert_eq!(ids(&updated), seg_ids.iter().rev().copied().collect::<Vec<_>>());
    assert_eq!(c.get("/api/edls")[0]["id"], edl_id.as_str());
    assert_eq!(c.call("GET", "/api/edls/nope", None).0, 404);
}

#[test]
fn render_via_api() {
    if engine().is_none() {
        eprintln!("skipped: build autovid-engine (release) to run the render test");
        return;
    }
    let mut c = client();
    let seg_ids = c.segment_ids();
    let edl_id = c.make_edl("webrender", items(&seg_ids));
    let job = c.post(&format!("/api/edls/{edl_id}/render"), Value::Null);
    let job = c.await_job(&job);
    assert_eq!(job["state"], "done", "{job}");
    let out = &job["result"];
    let path = PathBuf::from(text(&out["path"]));
    assert!(path.exists());
    assert!(!path.with_file_name(".render-tmp").exists(), "the engine's chunk folder is removed");
    assert!((out["duration_s"].as_f64().unwrap() - 9.0).abs() < 1.5);

    match c.reply("GET", &format!("/renders/{edl_id}/webrender.mp4"), None) {
        Reply::File { path: served, .. } => assert_eq!(served, path.canonicalize().unwrap()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn clip_serving_and_render_paths_stay_inside_the_catalog() {
    let mut c = client();
    let segs = c.get("/api/segments");
    let seg = segs.as_array().unwrap().iter().find(|s| s["clip_path"].is_string()).unwrap();
    match c.reply("GET", &format!("/clips/{}", seg["id"]), None) {
        Reply::File { path, .. } => assert!(path.exists()),
        other => panic!("{other:?}"),
    }
    assert_eq!(c.call("GET", "/clips/424242", None).0, 404);
    assert_eq!(c.call("GET", "/renders/x/..%2F..%2Fautovid.db", None).0, 404);
    assert_eq!(c.call("GET", "/renders/x/missing.mp4", None).0, 404);
}

/// A catalog-valid agent answer over the fixture's three segments.
fn agent_payload(seg_ids: &[i64]) -> Value {
    let [a, b, c] = seg_ids else { panic!("three segments") };
    json!({
        "title": "Market Morning",
        "synopsis": "Three looks at the market.",
        "beats": [
            {"id": "b1", "role": "hook", "narration": "The market opens.", "on_screen": "6 AM", "dialogue": ""},
            {"id": "b2", "role": "development", "narration": "Stalls fill up.", "on_screen": "", "dialogue": ""},
        ],
        "scenes": [
            {"id": "s1", "title": "Open", "description": "market wide", "narrative_role": "hook", "beat_id": "b1",
             "shots": [{"segment_id": a, "source_start": 0.0, "source_end": 2.5, "transition_out": "cut"}],
             "pacing": "", "transition": "cut", "open_issues": [], "confidence": 0.9},
            {"id": "s2", "title": "Fill", "description": "crowds arrive", "narrative_role": "development", "beat_id": "b2",
             "shots": [{"segment_id": b, "source_start": 3.0, "source_end": 5.5, "transition_out": "fade"}],
             "pacing": "", "transition": "fade", "open_issues": [], "confidence": 0.8},
        ],
        "alternates": [{"scene_id": "s1", "segment_ids": [c]}],
        "missing_footage": ["an aerial of the square"],
    })
}

/// No VLM key → the documented planner fallback, then the whole edit cycle: PUT scenes, script
/// edit → stale, restore, compile → EDL, approve.
#[test]
fn storyboard_generate_fallback_and_full_flow() {
    let mut c = client();
    let job = c.post(
        "/api/storyboards/generate",
        json!({"objective": "market recap", "target_duration_s": 6.0, "style": "cinematic", "name": "sb-fallback"}),
    );
    let job = c.await_job(&job);
    assert_eq!(job["state"], "done", "{job}");
    assert_eq!(job["result"]["origin"], "planner");
    let sb_id = text(&job["result"]["storyboard_id"]).to_string();
    assert_eq!(c.get("/api/storyboards")[0]["versions"], 1);

    let board = c.get(&format!("/api/storyboards/{sb_id}"));
    assert_eq!(board["status"], "draft");
    assert!(board["script"].is_object());
    let scenes = board["document"]["scenes"].as_array().unwrap().clone();
    assert!(!scenes.is_empty() && scenes.iter().all(|s| !s["shots"].as_array().unwrap().is_empty()));

    // full-document PUT reorders and bumps a user_edit version
    let reordered: Vec<Value> = scenes.into_iter().rev().collect();
    let r = c.ok("PUT", &format!("/api/storyboards/{sb_id}"), Some(json!({"scenes": reordered})));
    assert_eq!(r["version"], 2);

    // editing a script beat marks its scene stale (deliberate propagation)
    let first_beat = reordered[0]["beat_id"].clone();
    let beats: Vec<Value> = board["script"]["beats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let mut b = b.clone();
            if b["id"] == first_beat {
                b["narration"] = format!("{} (edited)", text(&b["narration"])).into();
            }
            b
        })
        .collect();
    let r = c.ok("PUT", &format!("/api/storyboards/{sb_id}/script"), Some(json!({"beats": beats})));
    assert!(r["stale_scenes"].as_array().unwrap().contains(&reordered[0]["id"]), "{r}");

    // restore v1 (history: v1 planner, v2 user_edit, v3 script_edit → v4)
    let r = c.post(&format!("/api/storyboards/{sb_id}/restore"), json!({"version": 1}));
    assert_eq!((r["restored_from"].as_i64(), r["version"].as_i64()), (Some(1), Some(4)));

    // compile → EDL linked to the storyboard
    let compiled = c.post(&format!("/api/storyboards/{sb_id}/compile"), Value::Null);
    let edl = c.get(&format!("/api/edls/{}", text(&compiled["edl_id"])));
    assert_eq!(edl["storyboard_id"], sb_id.as_str());
    assert!(!edl["items"].as_array().unwrap().is_empty(), "compiled EDL carries the scenes as items");

    // approve toggles status
    assert_eq!(c.post(&format!("/api/storyboards/{sb_id}/approve?approve=true"), Value::Null)["status"], "approved");
    assert_eq!(c.post(&format!("/api/storyboards/{sb_id}/approve?approve=false"), Value::Null)["status"], "draft");
}

#[test]
fn storyboard_generate_via_agent() {
    let (dir, settings) = catalog();
    let seg_ids = Client::new(&tmp_dir(), settings.clone()).segment_ids();
    let answer = agent_payload(&seg_ids).to_string();
    let fake = Arc::new(FakeTransport::new(move |_| Ok(chat(&answer))));
    let keyed = Settings { vlm_api_key: "test-key".into(), ..settings };
    let mut c = Client::with(&dir, keyed, fake.clone(), |_| {});
    let job = c.post(
        "/api/storyboards/generate",
        json!({"objective": "market recap", "target_duration_s": 5.0, "style": "cinematic", "name": "sb-agent"}),
    );
    let job = c.await_job(&job);
    assert_eq!(job["state"], "done", "{job}");
    assert_eq!(job["result"]["origin"], "agent");
    assert_eq!(fake.seen().len(), 1);
    let board = c.get(&format!("/api/storyboards/{}", text(&job["result"]["storyboard_id"])));
    assert_eq!(board["name"], "Market Morning");
    assert_eq!(board["document"]["missing_footage"], json!(["an aerial of the square"]));

    // hallucinated segment ids are rejected at the PUT gate too
    let mut bad = board["document"]["scenes"].clone();
    bad[0]["shots"][0]["segment_id"] = 424_242.into();
    let (status, r) = c.call("PUT", &format!("/api/storyboards/{}", text(&board["id"])), Some(json!({"scenes": bad})));
    assert_eq!(status, 400);
    assert!(text(&r["detail"]).contains("unknown segment"), "{r}");
}

#[test]
fn storyboard_regenerate_requires_key() {
    let mut c = client();
    let job = c.post("/api/storyboards/generate", json!({"objective": "recap", "target_duration_s": 6.0}));
    let job = c.await_job(&job);
    let sb_id = text(&job["result"]["storyboard_id"]).to_string();
    let scene_id = c.get(&format!("/api/storyboards/{sb_id}"))["document"]["scenes"][0]["id"].clone();
    let (status, _) = c.call("POST", &format!("/api/storyboards/{sb_id}/regenerate"), Some(json!({"scene_id": scene_id})));
    assert_eq!(status, 409, "regeneration needs the agent; the fixture has no key");
}

#[test]
fn edl_validate_and_render_blocked_by_validation() {
    let mut c = client();
    let edl_id = c.make_edl("broken", items(&[9999]));
    let v = c.get(&format!("/api/edls/{edl_id}/validate"));
    assert_eq!(v["ok"], false);
    assert!(v["errors"].as_array().unwrap().iter().any(|e| e["code"] == "missing_segment"));

    let (status, r) = c.call("POST", &format!("/api/edls/{edl_id}/render"), None);
    assert_eq!(status, 400);
    assert!(text(&r["detail"]).contains("unknown segment"), "{r}");
    assert!(c.get("/api/jobs").as_array().unwrap().is_empty(), "no job starts for an invalid EDL");
}

#[test]
fn vlm_test_endpoint_reports_the_servers_reason() {
    let dir = tmp_dir();
    let accepting = Arc::new(FakeTransport::new(|_| Ok(chat("OK"))));
    let mut c = Client::with(&dir, hermetic(&dir), accepting, |_| {});
    let ok = c.post("/api/vlm/test", json!({"api_key": "k", "model": "m"}));
    assert_eq!(ok, json!({"ok": true, "model": "m"}));

    let refusing = Arc::new(FakeTransport::new(|_| {
        Ok(HttpResponse::json(400, &json!({"error": {"message": "`temperature` is deprecated for this model."}})))
    }));
    let mut c = Client::with(&tmp_dir(), hermetic(&dir), refusing, |_| {});
    let (status, bad) = c.call("POST", "/api/vlm/test", Some(json!({"api_key": "k"})));
    assert_eq!(status, 502);
    assert!(text(&bad["detail"]).contains("temperature"), "{bad}");
    // no key at all: the reason is the missing key
    let (status, bad) = c.call("POST", "/api/vlm/test", Some(json!({})));
    assert_eq!(status, 502);
    assert!(text(&bad["detail"]).contains("AUTOVID_VLM_API_KEY"), "{bad}");
}

#[test]
fn models_endpoint_lists_ids_or_reports_502() {
    let dir = tmp_dir();
    let models = Arc::new(FakeTransport::new(|_| Ok(HttpResponse::json(200, &json!({"data": [{"id": "b"}, {"id": "a"}]})))));
    let mut c = Client::with(&dir, hermetic(&dir), models.clone(), |_| {});
    let listed = c.post("/api/models", json!({"api_key": "k", "base_url": "https://x.test/v1"}));
    assert_eq!(listed, json!({"models": ["a", "b"]}));
    assert_eq!(models.seen()[0].url, "https://x.test/v1/models");
    assert_eq!(c.call("POST", "/api/models", Some(json!({}))).0, 502, "no key configured");
}

#[test]
fn script_endpoint_needs_transcripts_then_returns_story_and_findings() {
    let (dir, settings) = catalog();
    let (status, r) = Client::new(&tmp_dir(), settings.clone()).call("POST", "/api/script", Some(json!({"objective": "a day out"})));
    assert_eq!(status, 409);
    assert!(text(&r["detail"]).contains("transcribe"), "{r}");

    let conn = db::connect(&settings.db_path()).unwrap();
    let aid: String = conn.query_row("SELECT id FROM assets", [], |r| r.get(0)).unwrap();
    conn.execute("INSERT INTO transcripts (asset_id, start_s, end_s, text) VALUES (?1, 1, 3, 'Tara na!')", [&aid]).unwrap();
    let line = conn.last_insert_rowid();
    drop(conn);
    let answer = json!({"title": "Day out", "beats": [{"label": "intro", "order": [format!("L{line}")]}]}).to_string();
    let keyed = Settings { vlm_api_key: "test-key".into(), ..settings };
    let mut c = Client::with(&dir, keyed, Arc::new(FakeTransport::new(move |_| Ok(chat(&answer)))), |_| {});
    let body = c.post("/api/script", json!({"objective": "a day out", "name": "t"}));
    assert_eq!(body["title"], "Day out");
    assert_eq!(body["items"], 1);
    let names: Vec<&str> = body["findings"].as_array().unwrap().iter().map(|f| text(&f["name"])).collect();
    assert!(names.contains(&"length") && names.contains(&"replay"), "{names:?}");
}

#[test]
fn transcribe_stage_runs_for_assets_with_audio() {
    let (dir, settings) = catalog();
    db::connect(&settings.db_path()).unwrap().execute("UPDATE assets SET has_audio = 1", []).unwrap();
    let mut c = Client::with(&dir, settings, offline(), |app| app.transcribe = |_, _, _| Ok(3));
    let job = c.post("/api/pipeline/transcribe", json!({}));
    let view = c.await_job(&job);
    assert_eq!(view["state"], "done", "{view}");
    assert!(view["log"].as_array().unwrap().iter().any(|l| text(l).contains("3 utterances")), "{view}");
}

#[test]
fn settings_page_offers_the_whisper_and_window_options() {
    let dir = tmp_dir();
    let mut c = Client::new(&dir, hermetic(&dir));
    let view = c.get("/api/settings");
    let keys = |group: &str| -> Vec<String> {
        let g = view["groups"].as_array().unwrap().iter().find(|g| g["group"] == group).unwrap();
        g["fields"].as_array().unwrap().iter().map(|f| text(&f["key"]).to_string()).collect()
    };
    let speech = keys("Speech-to-text (transcribe + story)");
    assert!(speech.contains(&"AUTOVID_WHISPERCPP_DIR".to_string()));
    assert!(!speech.contains(&"AUTOVID_WHISPER_BACKEND".to_string()), "faster-whisper is gone");
    assert!(keys("Pipeline").contains(&"AUTOVID_FINE_WINDOW_S".to_string()));
    assert!(keys("Decision layer (Liquid d1 API)").contains(&"AUTOVID_DECISION_MODE".to_string()));
}

// --- test_app.py -----------------------------------------------------------------------------------

#[test]
fn mask_secret_shows_set_or_unset_only() {
    assert_eq!(mask_secret(""), "");
    assert_eq!(mask_secret("short"), "••••");
    assert_eq!(mask_secret("abcdefghijklmnop"), "••••");
}

fn values(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
}

#[test]
fn upsert_preserves_comments_and_updates_values() {
    let env = tmp_dir().join(".env");
    std::fs::write(&env, "\u{feff}# my comments stay\nAUTOVID_VLM_API_KEY=old\nAUTOVID_VLM_MODEL=glm-4.6v\n").unwrap();
    upsert_env_values(&values(&[("AUTOVID_VLM_API_KEY", "new"), ("AUTOVID_VLM_MODEL", "gpt-4o")]), &env).unwrap();
    let written = std::fs::read_to_string(&env).unwrap();
    assert_eq!(written.lines().collect::<Vec<_>>(), ["# my comments stay", "AUTOVID_VLM_API_KEY=new", "AUTOVID_VLM_MODEL=gpt-4o"]);
}

#[test]
fn upsert_creates_file_appending_new_keys() {
    let env = tmp_dir().join(".env");
    upsert_env_values(&values(&[("AUTOVID_VLM_API_KEY", "k")]), &env).unwrap();
    assert!(std::fs::read_to_string(&env).unwrap().lines().any(|l| l == "AUTOVID_VLM_API_KEY=k"));
    // a missing .env starts from the example beside it
    let env2 = tmp_dir().join(".env");
    std::fs::write(env2.with_file_name(".env.example"), "# example\nAUTOVID_VLM_MODEL=x\n").unwrap();
    upsert_env_values(&values(&[("AUTOVID_VLM_MODEL", "y")]), &env2).unwrap();
    assert_eq!(std::fs::read_to_string(&env2).unwrap(), "# example\nAUTOVID_VLM_MODEL=y\n");
}

#[test]
fn current_settings_view_masks_secrets() {
    let settings = Settings { vlm_api_key: "supersecretkey123".into(), ..Settings::default() };
    let view = current_settings_view(&settings, Path::new(".env"));
    let fields: Vec<&Value> = view["groups"].as_array().unwrap().iter().flat_map(|g| g["fields"].as_array().unwrap()).collect();
    let field = |key: &str| *fields.iter().find(|f| f["key"] == key).unwrap();
    assert_eq!(field("AUTOVID_VLM_API_KEY")["value"], "••••");
    assert_eq!(field("AUTOVID_VLM_API_KEY")["set"], true);
    assert!(!view.to_string().contains("supersecretkey123"));
    let editable: Vec<&str> = SETTING_GROUPS.iter().flat_map(|(_, f)| f.iter().map(|f| f.key)).collect();
    assert_eq!(fields.iter().map(|f| text(&f["key"])).collect::<Vec<_>>(), editable);
    assert_eq!(field("AUTOVID_COARSE_WINDOW_S")["value"], "60.0", "floats read like Python's str()");
    assert!(field("AUTOVID_VLM_BASE_URL").get("help").is_none());
}

#[test]
fn setup_checks_report() {
    let dir = tmp_dir();
    let mut c = Client::new(&dir, hermetic(&dir));
    let report = c.get("/api/setup");
    let check = |name: &str| report["checks"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap()["ok"].clone();
    assert_eq!(check("ffmpeg"), true); // vendored build found
    assert_eq!(check("VLM key"), false); // hermetic settings: no key
    assert_eq!(check("Liquid d1 key"), false); // no key → heuristics, not a blocker
    assert_eq!(check("Catalog"), false); // setup never creates the catalog
}

#[test]
fn settings_roundtrip_updates_env() {
    let dir = tmp_dir();
    let settings = hermetic(&dir);
    let mut c = Client::new(&dir, settings.clone());
    let field = |view: &Value, key: &str| -> Value {
        let mut fields = view["groups"].as_array().unwrap().iter().flat_map(|g| g["fields"].as_array().unwrap());
        fields.find(|f| f["key"] == key).unwrap()["value"].clone()
    };
    assert_eq!(field(&c.get("/api/settings"), "AUTOVID_VLM_MODEL"), settings.vlm_model.as_str());

    let r = c.ok("PUT", "/api/settings", Some(json!({"values": {"AUTOVID_VLM_MODEL": "gpt-4o"}})));
    assert_eq!(r["saved"], json!(["AUTOVID_VLM_MODEL"]));
    assert_eq!(field(&c.get("/api/settings"), "AUTOVID_VLM_MODEL"), "gpt-4o"); // restart-free
    assert!(std::fs::read_to_string(dir.join(".env")).unwrap().lines().any(|l| l == "AUTOVID_VLM_MODEL=gpt-4o"));
    assert_eq!(c.app.settings().data_dir, settings.data_dir, "the catalog survives a reload");

    let (status, bad) = c.call("PUT", "/api/settings", Some(json!({"values": {"AUTOVID_DATA_DIR": "x"}})));
    assert_eq!(status, 400); // paths stay out of the UI
    assert_eq!(bad["detail"], "not editable: ['AUTOVID_DATA_DIR']");
    let smuggle = json!({"values": {"AUTOVID_VLM_MODEL": "m\nAUTOVID_DATA_DIR=x"}});
    assert_eq!(c.call("PUT", "/api/settings", Some(smuggle)).0, 400);
}

#[test]
fn pipeline_ingest_job_runs_to_done() {
    let dir = tmp_dir();
    let settings = hermetic(&dir);
    let folder = dir.join("footage");
    std::fs::create_dir_all(&folder).unwrap();
    make_multiscene_video(&folder.join("clip.mp4"), 1.0, 2);
    let mut c = Client::new(&dir, settings.clone());
    let job = c.post("/api/pipeline/ingest", json!({"folder": folder, "recursive": true}));
    assert_eq!(job["stage"], "ingest");
    let detail = c.await_job(&job);
    assert_eq!(detail["state"], "done", "{detail}");
    assert_eq!(detail["total"], 1);
    let n: i64 = db::connect(&settings.db_path()).unwrap().query_row("SELECT COUNT(*) FROM assets", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 1);

    // a second ingest of the same folder re-runs cleanly (files unchanged)
    let again = c.post("/api/pipeline/ingest", json!({"folder": folder, "recursive": true}));
    assert_eq!(c.await_job(&again)["state"], "done");
    assert_eq!(c.call("POST", "/api/pipeline/ingest", Some(json!({"folder": dir.join("nope")}))).0, 400);
}

#[test]
fn stage_endpoint_rejects_unknown_stage_and_empty_queues() {
    let dir = tmp_dir();
    let mut c = Client::new(&dir, hermetic(&dir));
    assert_eq!(c.call("POST", "/api/pipeline/wat", Some(json!({}))).0, 400);
    assert_eq!(c.call("POST", "/api/pipeline/cut", Some(json!({}))).0, 409, "no analyzed assets");
    assert_eq!(c.call("GET", "/api/jobs/nope", None).0, 404);
}

#[test]
fn one_job_at_a_time_and_panics_end_the_job() {
    let dir = tmp_dir();
    let c = Client::new(&dir, hermetic(&dir));
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let first = c.app.jobs.start("slow", move |_| {
        let _ = rx.recv_timeout(Duration::from_secs(10));
        Ok(())
    });
    assert!(first.is_ok());
    assert_eq!(c.app.jobs.start("next", |_| Ok(())).err().map(|e| e.0), Some(409));
    tx.send(()).unwrap();
    // a panicking job ends in "error", not stuck "running" (which would block every later job)
    let deadline = Instant::now() + Duration::from_secs(10);
    let panicking = loop {
        if let Ok(v) = c.app.jobs.start("boom", |_| panic!("boom")) {
            break v;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    };
    let id = text(&panicking["id"]).to_string();
    while c.app.jobs.get(&id).unwrap()["state"] == "running" {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(c.app.jobs.get(&id).unwrap()["error"], "boom");
}

#[test]
fn launcher_runs_the_real_entry_point() {
    let dir = tmp_dir();
    let script = crate::write_launcher_script(&dir).unwrap();
    let bat = std::fs::read_to_string(&script).unwrap();
    assert!(bat.contains("cd /d"), "{bat}");
    assert!(bat.trim_end().ends_with("\" app"), "{bat}");
    let _ = std::fs::remove_dir_all(dir);
}

// --- the HTTP guard and plumbing -------------------------------------------------------------------

#[test]
fn only_localhost_hosts_and_json_posts_pass() {
    for ok in ["127.0.0.1", "127.0.0.1:8766", "localhost:8766", "LOCALHOST", "[::1]:8766", "::1"] {
        assert!(host_allowed(ok), "{ok}");
    }
    for bad in ["", "evil.test", "evil.test:8766", "127.0.0.1.evil.test", "[::2]:1"] {
        assert!(!host_allowed(bad), "{bad}");
    }
    let dir = tmp_dir();
    let mut c = Client::new(&dir, hermetic(&dir));
    let rq = Incoming { method: "GET", url: "/api/setup", host: Some("evil.test:8766"), content_type: None, body: b"" };
    assert!(matches!(c.app.handle(&mut c.conns, &rq), Reply::Json(403, _)));
    // a cross-site form post cannot be JSON without a preflight
    let rq = Incoming { method: "PUT", url: "/api/settings", host: Some("127.0.0.1"), content_type: Some("text/plain"), body: b"{}" };
    assert!(matches!(c.app.handle(&mut c.conns, &rq), Reply::Json(415, _)));
}

#[test]
fn urls_and_ranges_decode() {
    assert_eq!(percent_decode("a%20b+c%2", true), "a b c%2");
    assert_eq!(percent_decode("a+b%C3%A9%+1", false), "a+bé%+1");
    let (path, query) = split_url("/renders/e1/my%20cut.mp4?q=sun+set&limit=5");
    assert_eq!(path, ["renders", "e1", "my cut.mp4"]);
    assert_eq!((query["q"].as_str(), query["limit"].as_str()), ("sun set", "5"));
    assert_eq!(parse_range("bytes=0-", 10), Some((0, 9)));
    assert_eq!(parse_range("bytes=2-4", 10), Some((2, 4)));
    assert_eq!(parse_range("bytes=-3", 10), Some((7, 9)));
    assert_eq!(parse_range("bytes=5-100", 10), Some((5, 9)));
    assert_eq!(parse_range("bytes=10-", 10), None);
    assert_eq!(parse_range("items=0-1", 10), None);
}
