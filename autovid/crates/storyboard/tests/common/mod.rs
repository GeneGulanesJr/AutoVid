//! Shared fixtures (the Python tests' `conftest.py` seeds).
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use autovid_core::config::Settings;
use autovid_llm::{FakeTransport, HttpResponse, VlmClient};
use rusqlite::{Connection, params};

pub fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("autovid-storyboard-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Hermetic settings: no `.env`, no keys, the catalog under `dir`.
pub fn settings(dir: &Path) -> Settings {
    Settings { data_dir: dir.join("catalog"), ..Settings::default() }
}

pub fn connect(dir: &Path) -> Connection {
    autovid_core::db::connect(&settings(dir).db_path()).unwrap()
}

/// A catalog asset row without running the pipeline (FK target for tests).
pub fn seed_asset_with(conn: &Connection, id: &str, duration: f64, width: i64, height: i64, fps: f64, path: Option<&str>) {
    let path = path.map_or_else(|| format!("{id}.mp4"), str::to_string);
    conn.execute(
        "INSERT INTO assets (id, sha256, path, original_path, original_name,
                             status, duration_s, width, height, fps)
         VALUES (?1, ?2, ?3, ?3, ?4, 'organized', ?5, ?6, ?7, ?8)
         ON CONFLICT(id) DO NOTHING",
        params![id, format!("hash-{id}"), path, format!("{id}.mp4"), duration, width, height, fps],
    )
    .unwrap();
}

pub fn seed_asset(conn: &Connection, id: &str, duration: f64, path: Option<&str>) {
    seed_asset_with(conn, id, duration, 160, 120, 12.0, path);
}

/// An accepted segment — storyboard-eligible by the same rule as the pipeline.
#[allow(clippy::too_many_arguments)]
pub fn seed_segment_with(conn: &Connection, asset: &str, id: i64, start: f64, end: f64, description: &str, tags: &[&str], highlight: f64) {
    conn.execute(
        "INSERT INTO segments (id, asset_id, start_s, end_s, description, tags_json,
                               highlight_score, decision_confidence, verdict, review_status)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0.9, 'accept', 'auto')
         ON CONFLICT(id) DO NOTHING",
        params![id, asset, start, end, description, serde_json::to_string(tags).unwrap(), highlight],
    )
    .unwrap();
}

pub fn seed_segment(conn: &Connection, asset: &str, id: i64, start: f64, end: f64) {
    seed_segment_with(conn, asset, id, start, end, "a test scene", &["test"], 0.8);
}

/// A source file that exists (the validator only checks existence).
pub fn touch(dir: &Path, name: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, b"\x00").unwrap();
    p.to_string_lossy().into_owned()
}

/// A VLM client whose chat completions answer `answers` in order; the fake records prompts.
pub fn fake_vlm(dir: &Path, answers: Vec<String>) -> (VlmClient, Arc<FakeTransport>) {
    let queue = Mutex::new(answers.into_iter());
    let fake = Arc::new(FakeTransport::new(move |_| {
        let answer = queue.lock().unwrap().next().expect("fake VLM ran out of canned answers");
        Ok(HttpResponse::json(200, &serde_json::json!({"choices": [{"message": {"content": answer}}]})))
    }));
    let s = Settings { vlm_api_key: "test-key".into(), vlm_max_retries: 0, ..settings(dir) };
    (VlmClient::with_transport(s, Box::new(fake.clone())), fake)
}

/// The user prompt of every request the fake saw.
pub fn prompts(fake: &FakeTransport) -> Vec<String> {
    fake.seen().iter().map(|r| r.json()["messages"][1]["content"].as_str().unwrap_or_default().to_string()).collect()
}
