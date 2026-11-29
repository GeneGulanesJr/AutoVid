//! Test fixtures: tiny real videos from the bundled ffmpeg, a fake VLM, faked decision tools.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use autovid_core::config::Settings;
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::{Result, db};
use autovid_llm::decisions::DecisionError;
use autovid_llm::vlm::Usage;
use autovid_llm::{DecisionClient, WindowAnalysis};
use rusqlite::Connection;
use serde_json::Value;

use crate::analyze::Vlm;

pub fn tmp_dir() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("autovid-analyze-{}-{nanos}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Concatenated distinct sources (160x120 at 12 fps) → hard cuts at `scene_s`, `2*scene_s`, …
pub fn make_multiscene_video(path: &Path, scene_s: f64, scenes: usize) -> PathBuf {
    let spec = format!("duration={scene_s}:size=160x120:rate=12");
    let sources = [format!("smptebars={spec}"), format!("testsrc2={spec}"), format!("color=red:{spec}"), format!("gradients={spec}")];
    let mut a: Vec<String> = ["-y", "-v", "error"].map(String::from).to_vec();
    for i in 0..scenes {
        a.extend(["-f".into(), "lavfi".into(), "-i".into(), sources[i % sources.len()].clone()]);
    }
    let inputs: String = (0..scenes).map(|i| format!("[{i}:v]")).collect::<Vec<_>>().concat();
    a.extend(["-filter_complex".into(), format!("{inputs}concat=n={scenes}:v=1[v]")]);
    a.extend(["-map", "[v]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"].map(String::from));
    a.push(path.to_string_lossy().into_owned());
    let out = Command::new(ffmpeg_path(&Settings::default()).unwrap()).args(&a).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    path.to_path_buf()
}

/// A sampled `scenes` x 3 s clip (cuts at 3 s, 6 s, …) in a fresh catalog; `coarse` has 3 s windows.
pub struct Sampled {
    pub dir: PathBuf,
    pub conn: Connection,
    pub settings: Settings,
    pub coarse: Settings,
    pub asset_id: String,
}

impl Sampled {
    pub fn new(scenes: usize) -> Self {
        Self::named("ms.mp4", scenes)
    }

    pub fn named(file: &str, scenes: usize) -> Self {
        let dir = tmp_dir();
        // Hermetic: no .env, no keys (Default never reads the environment).
        let settings = Settings { data_dir: dir.join("catalog"), ..Settings::default() };
        let conn = db::connect(&settings.db_path()).unwrap();
        let clip = make_multiscene_video(&dir.join(file), 3.0, scenes);
        let (_, asset_id) = autovid_media::ingest::ingest_file(&conn, &settings, &clip).unwrap();
        autovid_media::sampling::sample_asset(&conn, &settings, &asset_id).unwrap();
        let coarse = Settings { coarse_window_s: 3.0, ..settings.clone() };
        Self { dir, conn, settings, coarse, asset_id }
    }
}

impl Drop for Sampled {
    fn drop(&mut self) {
        drop(std::mem::replace(&mut self.conn, Connection::open_in_memory().unwrap()));
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub fn heuristic(conn: &Connection) -> DecisionClient<'_> {
    DecisionClient::new(Settings { decision_mode: "heuristic".into(), ..Settings::default() }, Some(conn))
}

/// `auto` mode over faked tools: `Some(output)` answers, `None` falls back to the heuristic
/// (like a Python test that monkeypatches only some `decide_*` methods).
pub fn with_tools<'a>(conn: &'a Connection, f: impl Fn(&str, &Value) -> Option<Value> + 'a) -> DecisionClient<'a> {
    let settings = Settings { decision_mode: "auto".into(), ..Settings::default() };
    DecisionClient::with_tools(settings, Some(conn), move |name: &str, args: &Value| {
        f(name, args).ok_or_else(|| DecisionError::Unavailable(format!("{name} not faked")))
    })
}

type Describe = Box<dyn Fn(usize, usize, Option<&str>) -> Result<WindowAnalysis>>;

/// A VLM answering with `f(call number from 1, frame count, previous description)`.
pub struct FakeVlm {
    f: Describe,
    pub configured: bool,
    /// (frame count, previous description) per call.
    pub seen: RefCell<Vec<(usize, Option<String>)>>,
}

impl FakeVlm {
    pub fn new(f: impl Fn(usize, usize, Option<&str>) -> Result<WindowAnalysis> + 'static) -> Self {
        Self { f: Box::new(f), configured: false, seen: RefCell::default() }
    }
}

impl Vlm for FakeVlm {
    fn configured(&self) -> bool {
        self.configured
    }

    fn describe_window(&self, frames: &[(f64, String)], previous_description: Option<&str>, _window_hint: &str) -> Result<WindowAnalysis> {
        self.seen.borrow_mut().push((frames.len(), previous_description.map(str::to_string)));
        (self.f)(self.seen.borrow().len(), frames.len(), previous_description)
    }

    fn take_usage(&self) -> Vec<Usage> {
        Vec::new()
    }
}

/// The Python tests' `_analysis()` base: a static synthetic test pattern.
pub fn analysis(description: &str, highlight_score: f64, uncertainty: f64) -> WindowAnalysis {
    WindowAnalysis {
        description: description.into(),
        activity: Some("none".into()),
        objects: vec!["bars".into()],
        foods: Vec::new(),
        environment: Some("synthetic".into()),
        camera_motion: Some("static".into()),
        highlight_score,
        uncertainty,
        continues_previous: false,
    }
}

pub fn query<T>(conn: &Connection, sql: &str, f: impl FnMut(&rusqlite::Row) -> rusqlite::Result<T>) -> Vec<T> {
    let mut stmt = conn.prepare(sql).unwrap();
    stmt.query_map([], f).unwrap().collect::<rusqlite::Result<_>>().unwrap()
}

pub fn status(conn: &Connection, asset_id: &str) -> String {
    conn.query_row("SELECT status FROM assets WHERE id = ?1", [asset_id], |r| r.get(0)).unwrap()
}
