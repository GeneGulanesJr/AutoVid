//! Every route of the Python `web.py`, same paths, bodies and answers.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use autovid_analyze::organize::MAX_SLUG_WORDS;
use autovid_core::config::Settings;
use autovid_core::edl::{self, Edl, EdlItem};
use autovid_core::{Error, db};
use autovid_llm::DecisionClient;
use autovid_storyboard::doc::{self, ScriptBeat, ScriptDocument, StoryboardScene};
use autovid_storyboard::{agent, validate::validate_edl};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::http::{Incoming, Reply, host_allowed, split_url};
use crate::jobs::JobHandle;
use crate::settings_store::{self, current_settings_view, is_editable, upsert_env_values};
use crate::{App, Conns, HttpError};

const INDEX: &str = include_str!("../static/index.html");
pub(crate) const REVIEW_STATUSES: [&str; 4] = ["auto", "approved", "rejected", "pending"];
const STAGES: [&str; 5] = ["sample", "transcribe", "analyze", "cut", "organize"];

type Answer = Result<Reply, HttpError>;

#[expect(clippy::unnecessary_wraps, reason = "handlers end in `ok(…)` like their `Err` arms")]
fn ok(v: Value) -> Answer {
    Ok(Reply::Json(200, v))
}

fn not_found(e: Error) -> HttpError {
    HttpError(404, e.to_string())
}

/// A request body; a missing or malformed one is `FastAPI`'s 422.
fn body<T: DeserializeOwned>(raw: &[u8]) -> Result<T, HttpError> {
    let raw = if raw.iter().all(u8::is_ascii_whitespace) { b"null".as_slice() } else { raw };
    serde_json::from_slice(raw).map_err(|e| HttpError(422, format!("invalid request body: {e}")))
}

fn int(raw: &str, what: &str) -> Result<i64, HttpError> {
    raw.parse().map_err(|_| HttpError(422, format!("{what} must be an integer, got {raw:?}")))
}

/// `FastAPI`'s bool query parsing.
fn boolean(raw: &str) -> Result<bool, HttpError> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "y" | "t" => Ok(true),
        "0" | "false" | "off" | "no" | "n" | "f" => Ok(false),
        _ => Err(HttpError(422, format!("not a boolean: {raw:?}"))),
    }
}

/// Python's list repr of strings: `['a', 'b']`.
fn py_list<'a>(items: impl IntoIterator<Item = &'a String>) -> String {
    format!("[{}]", items.into_iter().map(|s| format!("'{s}'")).collect::<Vec<_>>().join(", "))
}

/// Rows as objects keyed by column name, like `dict(sqlite3.Row)`.
fn rows_json(c: &Connection, sql: &str, args: impl rusqlite::Params) -> Result<Value, HttpError> {
    let mut stmt = c.prepare(sql)?;
    let names: Vec<String> = stmt.column_names().into_iter().map(String::from).collect();
    let rows = stmt
        .query_map(args, |r| {
            let mut row = Map::new();
            for (i, name) in names.iter().enumerate() {
                let v = match r.get_ref(i)? {
                    ValueRef::Null => Value::Null,
                    ValueRef::Integer(n) => n.into(),
                    ValueRef::Real(x) => x.into(),
                    ValueRef::Text(t) | ValueRef::Blob(t) => String::from_utf8_lossy(t).into(),
                };
                row.insert(name.clone(), v);
            }
            Ok(Value::Object(row))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(Value::Array(rows))
}

fn status_for(stage: &str) -> &'static str {
    match stage {
        "sample" => "ingested",
        "analyze" => "sampled",
        "cut" => "analyzed",
        _ => "cut", // organize
    }
}

// --- request bodies (pydantic models of web.py) -------------------------------------------------

fn yes() -> bool {
    true
}
fn s(v: &str) -> String {
    v.into()
}

#[derive(Deserialize)]
struct EdlUpdate {
    name: Option<String>,
    objective: Option<String>,
    style: Option<String>,
    items: Vec<EdlItem>,
}

#[derive(Deserialize)]
struct SettingsUpdate {
    values: BTreeMap<String, String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ModelsRequest {
    base_url: String,
    api_key: String,
    /// Used by `/api/vlm/test` only.
    model: String,
}

#[derive(Deserialize)]
struct ScriptParams {
    objective: String,
    #[serde(default = "script_cut")]
    name: String,
    #[serde(default)]
    render: bool,
}
fn script_cut() -> String {
    s("script-cut")
}

#[derive(Deserialize)]
struct IngestParams {
    folder: String,
    #[serde(default = "yes")]
    recursive: bool,
}

#[derive(Deserialize)]
struct StageParams {
    #[serde(default)]
    asset_id: Option<String>,
}

#[derive(Deserialize)]
struct MusicPlanParams {
    music_path: String,
    #[serde(default)]
    objective: String,
    #[serde(default = "hybrid")]
    mode: String,
    #[serde(default = "cinematic")]
    style: String,
    #[serde(default = "music_cut")]
    name: String,
    #[serde(default = "yes")]
    render: bool,
}
fn hybrid() -> String {
    s("hybrid")
}
fn cinematic() -> String {
    s("cinematic")
}
fn music_cut() -> String {
    s("music-cut")
}

#[derive(Deserialize)]
struct StoryboardGenerateParams {
    objective: String,
    #[serde(default = "thirty")]
    target_duration_s: f64,
    #[serde(default = "cinematic")]
    style: String,
    #[serde(default = "storyboard")]
    name: String,
}
fn thirty() -> f64 {
    30.0
}
fn storyboard() -> String {
    s("storyboard")
}

/// Full-document replace of the current storyboard's scenes.
#[derive(Deserialize)]
struct StoryboardUpdate {
    scenes: Vec<StoryboardScene>,
    notes: Option<String>,
    missing_footage: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct ScriptUpdate {
    title: Option<String>,
    synopsis: Option<String>,
    beats: Vec<ScriptBeat>,
}

#[derive(Deserialize, Default)]
struct RegenerateParams {
    /// None = regenerate the whole board.
    #[serde(default)]
    scene_id: Option<String>,
}

#[derive(Deserialize)]
struct RestoreParams {
    version: i64,
}

// --- routing ---------------------------------------------------------------------------------------

impl App {
    pub(crate) fn handle(self: &Arc<Self>, conns: &mut Conns, rq: &Incoming) -> Reply {
        if !host_allowed(rq.host.unwrap_or("")) {
            return Reply::Json(403, json!({"detail": "localhost only"}));
        }
        if rq.method != "GET" && !rq.content_type.is_some_and(|t| t.trim_start().starts_with("application/json")) {
            return Reply::Json(415, json!({"detail": "send JSON (Content-Type: application/json)"}));
        }
        let (path, query) = split_url(rq.url);
        let path: Vec<&str> = path.iter().map(String::as_str).collect();
        self.route(conns, rq.method, &path, &query, rq.body).unwrap_or_else(|HttpError(status, detail)| {
            Reply::Json(status, json!({"detail": detail}))
        })
    }

    fn route(self: &Arc<Self>, conns: &mut Conns, method: &str, path: &[&str], q: &HashMap<String, String>, raw: &[u8]) -> Answer {
        let s = self.settings();
        match (method, path) {
            ("GET", []) => Ok(Reply::Html(INDEX)),

            // -- catalog
            ("GET", ["api", "assets"]) => assets(conns.get(&s)?),
            ("GET", ["api", "segments"]) => segments(conns.get(&s)?, q),
            ("POST", ["api", "segments", id, "review"]) => review(conns.get(&s)?, int(id, "segment_id")?, q),
            ("GET", ["clips", id]) => clip(conns.get(&s)?, int(id, "segment_id")?),

            // -- EDL
            ("GET", ["api", "edls"]) => ok(rows_json(
                conns.get(&s)?,
                "SELECT id, name, objective, style, target_duration_s, updated_at FROM edls ORDER BY updated_at DESC",
                [],
            )?),
            ("POST", ["api", "edls"]) => {
                let mut board: Edl = body(raw)?;
                edl::save(conns.get(&s)?, &mut board)?;
                ok(serde_json::to_value(&board)?)
            }
            ("GET", ["api", "edls", id]) => ok(serde_json::to_value(edl::load(conns.get(&s)?, id).map_err(not_found)?)?),
            ("PUT", ["api", "edls", id]) => put_edl(conns.get(&s)?, id, body(raw)?),
            ("POST", ["api", "edls", id, "render"]) => self.start_render(conns.get(&s)?, id),
            ("GET", ["api", "edls", id, "validate"]) => {
                let c = conns.get(&s)?;
                let board = edl::load(c, id).map_err(not_found)?;
                let v = validate_edl(c, &board)?;
                let mut out = serde_json::to_value(&v)?;
                out["ok"] = v.ok().into();
                ok(out)
            }
            ("GET", ["renders", edl_id, name]) => rendered(&s, edl_id, name),

            // -- storyboards: Script · Storyboard · EDL
            ("GET", ["api", "storyboards"]) => {
                let boards = doc::list_boards(conns.get(&s)?)?;
                let rows: Vec<Value> = boards
                    .into_iter()
                    .map(|(board, versions)| {
                        let mut row = serde_json::to_value(board)?;
                        row["versions"] = versions.into();
                        Ok(row)
                    })
                    .collect::<serde_json::Result<_>>()?;
                ok(Value::Array(rows))
            }
            ("POST", ["api", "storyboards", "generate"]) => self.start_storyboard_generate(body(raw)?),
            ("GET", ["api", "storyboards", id]) => storyboard_get(conns.get(&s)?, id),
            ("PUT", ["api", "storyboards", id]) => storyboard_put(conns.get(&s)?, id, body(raw)?),
            ("PUT", ["api", "storyboards", id, "script"]) => script_put(conns.get(&s)?, id, body(raw)?),
            ("POST", ["api", "storyboards", id, "regenerate"]) => {
                let params: Option<RegenerateParams> = body(raw)?;
                self.start_regenerate(conns.get(&s)?, &s, id, params.unwrap_or_default())
            }
            ("POST", ["api", "storyboards", id, "compile"]) => compile(conns.get(&s)?, id),
            ("POST", ["api", "storyboards", id, "approve"]) => {
                let approve = q.get("approve").map_or(Ok(true), |v| boolean(v))?;
                let status = if approve { "approved" } else { "draft" };
                doc::set_status(conns.get(&s)?, id, status).map_err(not_found)?;
                ok(json!({"storyboard_id": id, "status": status}))
            }
            ("POST", ["api", "storyboards", id, "restore"]) => {
                let params: RestoreParams = body(raw)?;
                let version = doc::restore_version(conns.get(&s)?, id, params.version).map_err(not_found)?;
                ok(json!({"storyboard_id": id, "version": version, "restored_from": params.version}))
            }

            // -- settings (edits .env in place)
            ("GET", ["api", "settings"]) => ok(current_settings_view(&s, &self.env_path)),
            ("PUT", ["api", "settings"]) => self.put_settings(&s, body(raw)?),
            ("POST", ["api", "models"]) => {
                let req: ModelsRequest = body::<Option<_>>(raw)?.unwrap_or_default();
                // Form values win over saved ones so the list works before saving.
                let base_url = if req.base_url.is_empty() { &s.vlm_base_url } else { &req.base_url };
                let api_key = if req.api_key.is_empty() { &s.vlm_api_key } else { &req.api_key };
                let models = autovid_llm::vlm::list_models(base_url, api_key, self.http.as_ref())
                    .map_err(|e| HttpError(502, e.to_string()))?;
                ok(json!({"models": models}))
            }
            ("POST", ["api", "vlm", "test"]) => {
                // One real call with the form's (or saved) key / base URL / model: shows the server's own reason.
                let req: ModelsRequest = body::<Option<_>>(raw)?.unwrap_or_default();
                let mut s = s;
                for (field, value) in [(&mut s.vlm_base_url, req.base_url), (&mut s.vlm_api_key, req.api_key), (&mut s.vlm_model, req.model)] {
                    if !value.is_empty() {
                        *field = value;
                    }
                }
                self.vlm(s.clone()).ping().map_err(|e| HttpError(502, e.to_string()))?;
                ok(json!({"ok": true, "model": s.vlm_model}))
            }
            ("POST", ["api", "script"]) => self.write_story(conns.get(&s)?, &s, body(raw)?),

            // -- first-run setup checks
            ("GET", ["api", "setup"]) => ok(setup_checks(&s)),

            // -- background pipeline jobs
            ("GET", ["api", "jobs"]) => ok(Value::Array(self.jobs.list())),
            ("GET", ["api", "jobs", id]) => ok(self.jobs.get(id)?),
            ("POST", ["api", "pipeline", "ingest"]) => self.start_ingest(body(raw)?),
            ("POST", ["api", "pipeline", stage]) => {
                if !STAGES.contains(stage) {
                    return Err(HttpError(400, "stage must be sample | transcribe | analyze | cut | organize".into()));
                }
                let params: StageParams = body(raw)?;
                if !matches!(*stage, "sample" | "transcribe") && params.asset_id.is_none() {
                    let n: i64 = conns.get(&s)?.query_row(
                        "SELECT COUNT(*) FROM assets WHERE status = ?1",
                        [status_for(stage)],
                        |r| r.get(0),
                    )?;
                    if n == 0 {
                        return Err(HttpError(409, format!("no assets ready for {stage}")));
                    }
                }
                self.start_stage(stage, params.asset_id)
            }

            // -- music
            ("POST", ["api", "music", "plan"]) => self.start_music_plan(body(raw)?),

            _ => Err(HttpError(404, "Not Found".into())),
        }
    }

    /// Render `board` with `autovid-engine` to `<data dir>/renders/<id>/<slug of the name>.mp4`
    /// (the Python render's path; the page links renders by that file name).
    pub(crate) fn render(&self, c: &Connection, s: &Settings, board: &Edl) -> autovid_core::Result<PathBuf> {
        let validation = validate_edl(c, board)?;
        if !validation.ok() {
            return Err(Error::new(issues(&validation.errors)));
        }
        let name = format!("{}.mp4", autovid_analyze::slugify(&board.name, MAX_SLUG_WORDS));
        let out = s.data_dir.join("renders").join(&board.id).join(name);
        std::fs::create_dir_all(out.parent().expect("has a parent"))?;
        let run = Command::new(&self.engine)
            .env("PATH", engine_path_env())
            .arg("--edl")
            .arg(&board.id)
            .arg("--data-dir")
            .arg(&s.data_dir)
            .arg("render")
            .arg("-o")
            .arg(&out)
            .output()
            .map_err(|e| Error::new(format!("could not run {}: {e}", self.engine.display())))?;
        if !run.status.success() {
            let stderr = String::from_utf8_lossy(&run.stderr);
            let tail: String = stderr.trim().chars().rev().take(600).collect::<Vec<_>>().into_iter().rev().collect();
            return Err(Error::new(format!("autovid-engine render failed ({}): {tail}", run.status)));
        }
        // the engine leaves its chunk folder beside the output
        let _ = std::fs::remove_dir_all(out.with_file_name(".render-tmp"));
        Ok(out)
    }

    fn start_render(self: &Arc<Self>, c: &Connection, edl_id: &str) -> Answer {
        let board = edl::load(c, edl_id).map_err(not_found)?;
        let validation = validate_edl(c, &board)?;
        if !validation.ok() {
            return Err(HttpError(400, issues(&validation.errors)));
        }
        // Renders take minutes — run as a job so the request returns at once and the browser
        // polls progress. Also keeps the one-job-at-a-time guard: a render must not interleave
        // with a pipeline stage writing the same tables.
        let (app, edl_id) = (self.clone(), edl_id.to_string());
        ok(self.jobs.start("render", move |job| {
            let s = app.settings();
            let c = db::connect(&s.db_path())?;
            let board = edl::load(&c, &edl_id)?;
            job.with(|j| j.current.clone_from(&board.name));
            let out = app.render(&c, &s, &board)?;
            job.with(|j| {
                j.result = json!({"edl_id": edl_id, "path": out.display().to_string(), "duration_s": board.duration_s()});
                j.log.push(format!("rendered {}", file_name(&out)));
            });
            Ok(())
        })?)
    }

    fn start_storyboard_generate(self: &Arc<Self>, p: StoryboardGenerateParams) -> Answer {
        // The agent is one or more LLM round trips (~30s each) — a job. Falls back to the
        // deterministic planner (recorded in the result origin) when no key is set or the draft
        // fails the catalog gate twice.
        let app = self.clone();
        ok(self.jobs.start("storyboard-generate", move |job| {
            let s = app.settings();
            let c = db::connect(&s.db_path())?;
            job.with(|j| j.current = "planning storyboard".into());
            let vlm = app.vlm(s);
            let (board_id, origin) =
                agent::generate_with_fallback(&c, &vlm, &p.objective, p.target_duration_s, &p.style, &p.name)?;
            let row = doc::get_board(&c, &board_id)?;
            let (document, version) = doc::load_document(&c, &board_id, None)?;
            let duration = document.duration_s();
            job.with(|j| {
                j.result = json!({
                    "storyboard_id": board_id, "origin": origin, "version": version,
                    "name": row.name, "scenes": document.scenes.len(),
                    "duration_s": (duration * 100.0).round() / 100.0,
                    "missing_footage": document.missing_footage,
                });
                j.log.push(format!("storyboard {board_id} via {origin}: {} scenes, {duration:.1}s", document.scenes.len()));
            });
            Ok(())
        })?)
    }

    fn start_regenerate(self: &Arc<Self>, c: &Connection, s: &Settings, storyboard_id: &str, p: RegenerateParams) -> Answer {
        doc::get_board(c, storyboard_id).map_err(not_found)?;
        if s.vlm_api_key.is_empty() {
            return Err(HttpError(
                409,
                "no VLM key configured — regeneration needs the agent; edit scenes manually or re-run generate (planner fallback)"
                    .into(),
            ));
        }
        let (app, storyboard_id) = (self.clone(), storyboard_id.to_string());
        ok(self.jobs.start("storyboard-regenerate", move |job| {
            let s = app.settings();
            let c = db::connect(&s.db_path())?;
            let vlm = app.vlm(s);
            let what = p.scene_id.clone().unwrap_or_else(|| "whole storyboard".into());
            job.with(|j| j.current = format!("regenerating {what}"));
            let version = agent::StoryboardAgent::new(&vlm).regenerate(&c, &storyboard_id, p.scene_id.as_deref())?;
            job.with(|j| {
                j.result = json!({"storyboard_id": storyboard_id, "version": version});
                j.log.push(format!("regenerated {} → v{version}", p.scene_id.as_deref().unwrap_or("all")));
            });
            Ok(())
        })?)
    }

    fn put_settings(&self, current: &Settings, update: SettingsUpdate) -> Answer {
        let unknown: Vec<&String> = update.values.keys().filter(|k| !is_editable(k)).collect();
        if !unknown.is_empty() {
            return Err(HttpError(400, format!("not editable: {}", py_list(unknown))));
        }
        // one value per line: a newline would smuggle in keys the page may not edit
        if let Some((k, _)) = update.values.iter().find(|(_, v)| v.contains(['\n', '\r'])) {
            return Err(HttpError(400, format!("{k}: value must be one line")));
        }
        upsert_env_values(&update.values, &self.env_path)?;
        *self.settings.write().unwrap_or_else(std::sync::PoisonError::into_inner) =
            settings_store::reload(&self.env_path, current);
        ok(json!({"saved": update.values.keys().collect::<Vec<_>>(), "restart_free": true}))
    }

    /// Order the spoken lines and food shots into a story (needs transcripts) and lint the result.
    fn write_story(&self, c: &Connection, s: &Settings, p: ScriptParams) -> Answer {
        let vlm = self.vlm(s.clone());
        let fingerprint = |path: &str, ts: f64| autovid_script::fingerprint(s, path, ts);
        let (board, title) = autovid_script::write_script(c, &vlm, &p.objective, &p.name, &fingerprint, None)
            .map_err(|e| HttpError(409, e.to_string()))?;
        let findings: Vec<Value> = autovid_script::check_edl(c, &board, &fingerprint)?
            .into_iter()
            .map(|f| json!({"level": f.level, "name": f.name, "detail": f.detail}))
            .collect();
        let mut out = json!({"edl_id": board.id, "title": title, "items": board.items.len(),
                             "duration_s": board.duration_s(), "findings": findings});
        if p.render {
            match self.render(c, s, &board) {
                Ok(path) => out["render_path"] = path.display().to_string().into(),
                Err(e) => out["render_error"] = e.to_string().into(),
            }
        }
        ok(out)
    }

    fn start_ingest(self: &Arc<Self>, p: IngestParams) -> Answer {
        let folder = PathBuf::from(&p.folder);
        if !folder.is_dir() {
            return Err(HttpError(400, format!("not a folder: {}", p.folder)));
        }
        let app = self.clone();
        ok(self.jobs.start("ingest", move |job| {
            let s = app.settings();
            let c = db::connect(&s.db_path())?;
            let mut progress = |path: &str, i: usize, n: usize| {
                job.with(|j| {
                    j.done = i;
                    j.total = n;
                    j.current = file_name(Path::new(path));
                });
            };
            let report = autovid_media::ingest::ingest_folder(&c, &s, &folder, p.recursive, Some(&mut progress))?;
            job.log(format!(
                "added {}, duplicates {}, unchanged {}, failed {}",
                report.added.len(),
                report.duplicates.len(),
                report.skipped.len(),
                report.failed.len()
            ));
            Ok(())
        })?)
    }

    fn start_stage(self: &Arc<Self>, stage: &str, asset_id: Option<String>) -> Answer {
        let (app, stage_name) = (self.clone(), stage.to_string());
        ok(self.jobs.start(stage, move |job| app.run_stage(job, &stage_name, asset_id))?)
    }

    fn run_stage(&self, job: &JobHandle, stage: &str, asset_id: Option<String>) -> autovid_core::Result<()> {
        let s = self.settings();
        let c = db::connect(&s.db_path())?;
        let vlm = self.vlm(s.clone());
        let decisions = DecisionClient::new(s.clone(), Some(&c));
        let targets: Vec<String> = match asset_id {
            Some(id) => vec![id],
            // not status-driven: every asset with audio not yet transcribed
            None if stage == "transcribe" => {
                let mut stmt = c.prepare("SELECT id FROM assets WHERE has_audio = 1 ORDER BY original_name")?;
                let ids = stmt.query_map([], |r| r.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
                let mut todo = Vec::new();
                for id in ids {
                    if !db::job_done(&c, &id, "transcribe")? {
                        todo.push(id);
                    }
                }
                todo
            }
            None => autovid_media::sampling::pending_assets(&c, status_for(stage))?.into_iter().map(|a| a.id).collect(),
        };
        job.with(|j| j.total = targets.len());
        if stage == "analyze" && vlm.configured() {
            vlm.ping()?; // a bad key / model / parameter stops the job here, with the server's reason
        }
        for aid in &targets {
            job.with(|j| j.current.clone_from(aid));
            match stage {
                "sample" => {
                    autovid_media::sampling::sample_asset(&c, &s, aid)?;
                }
                "analyze" => {
                    autovid_analyze::analyze_asset(&c, &s, aid, &vlm, &decisions)?;
                }
                "cut" => {
                    autovid_analyze::cut_asset(&c, &s, aid, &decisions)?;
                }
                "transcribe" => {
                    let n = (self.transcribe)(&c, &s, aid)?;
                    job.log(format!("{aid}: {n} utterances"));
                }
                _ => {
                    autovid_analyze::organize_asset(&c, &s, aid)?;
                }
            }
            job.with(|j| {
                j.done += 1;
                j.log.push(format!("{aid}: done"));
            });
        }
        Ok(())
    }

    fn start_music_plan(self: &Arc<Self>, p: MusicPlanParams) -> Answer {
        let music_file = PathBuf::from(&p.music_path);
        if !music_file.exists() {
            return Err(HttpError(400, format!("music file not found: {}", p.music_path)));
        }
        // Music analysis + per-section mood calls + render take minutes — job, not request.
        let app = self.clone();
        ok(self.jobs.start("music-plan", move |job| {
            let s = app.settings();
            let c = db::connect(&s.db_path())?;
            job.with(|j| j.current = "analyzing music".into());
            let analysis = autovid_music::analyze_music(&s, &music_file)?;
            let board = {
                let decisions = DecisionClient::new(s.clone(), Some(&c));
                autovid_storyboard::planner::plan_music_video(
                    &c,
                    &s,
                    &analysis,
                    &p.objective,
                    &p.mode,
                    &p.style,
                    &p.name,
                    Some(&decisions),
                )?
            };
            let mut out = json!({"edl_id": board.id, "items": board.items.len(),
                                 "duration_s": board.duration_s(), "tempo_bpm": analysis.tempo_bpm});
            job.log(format!("planned {} cuts @ {:.0} BPM", board.items.len(), analysis.tempo_bpm));
            if p.render {
                job.with(|j| j.current = "rendering".into());
                match app.render(&c, &s, &board) {
                    Ok(path) => out["render_path"] = path.display().to_string().into(),
                    Err(e) => out["render_error"] = e.to_string().into(),
                }
            }
            job.with(|j| j.result = out);
            Ok(())
        })?)
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

fn issues(errors: &[autovid_storyboard::validate::ValidationIssue]) -> String {
    errors.iter().map(|e| e.message.as_str()).collect::<Vec<_>>().join("; ")
}

// --- catalog ---------------------------------------------------------------------------------------

fn assets(c: &Connection) -> Answer {
    let mut stmt = c.prepare(
        "SELECT a.id, a.original_name, a.status, a.duration_s, a.has_audio,
                a.poster_path, a.dup_paths_json,
                (SELECT COUNT(*) FROM segments g WHERE g.asset_id = a.id) AS segments,
                (SELECT COUNT(*) FROM decisions d WHERE d.asset_id = a.id) AS decisions
         FROM assets a ORDER BY a.created_at",
    )?;
    let rows = stmt
        .query_map([], |r| {
            let dups: Option<String> = r.get(6)?;
            let duplicates: Value = serde_json::from_str(dups.as_deref().filter(|d| !d.is_empty()).unwrap_or("[]"))
                .unwrap_or_else(|_| json!([]));
            Ok(json!({
                "id": r.get::<_, String>(0)?, "name": r.get::<_, String>(1)?, "status": r.get::<_, String>(2)?,
                "duration_s": r.get::<_, f64>(3)?, "has_audio": r.get::<_, i64>(4)? != 0,
                "poster": r.get::<_, Option<String>>(5)?, "segments": r.get::<_, i64>(7)?,
                "decisions": r.get::<_, i64>(8)?, "duplicates": duplicates,
            }))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    ok(Value::Array(rows))
}

fn segments(c: &Connection, q: &HashMap<String, String>) -> Answer {
    let mut sql = String::from("SELECT s.*, a.original_name FROM segments s JOIN assets a ON a.id = s.asset_id WHERE 1=1");
    let mut args: Vec<rusqlite::types::Value> = Vec::new();
    let given = |k: &str| q.get(k).filter(|v| !v.is_empty());
    if let Some(asset_id) = given("asset_id") {
        sql += " AND s.asset_id = ?";
        args.push(asset_id.clone().into());
    }
    if let Some(text) = given("q") {
        let pattern = format!("%{}%", text.to_lowercase());
        sql += " AND (lower(s.description) LIKE ? OR lower(s.tags_json) LIKE ?)";
        args.extend([pattern.clone().into(), pattern.into()]);
    }
    if let Some(status) = given("status") {
        sql += " AND s.review_status = ?";
        args.push(status.clone().into());
    }
    sql += " ORDER BY s.highlight_score DESC LIMIT ?";
    let limit = q.get("limit").map_or(Ok(1000), |v| int(v, "limit"))?;
    args.push(limit.max(1).into());
    ok(rows_json(c, &sql, params_from_iter(args))?)
}

fn review(c: &Connection, segment_id: i64, q: &HashMap<String, String>) -> Answer {
    let status = q.get("status").ok_or_else(|| HttpError(422, "missing query parameter: status".into()))?;
    if !REVIEW_STATUSES.contains(&status.as_str()) {
        return Err(HttpError(400, "status must be one of ('auto', 'approved', 'rejected', 'pending')".into()));
    }
    let n = c.execute("UPDATE segments SET review_status = ?1 WHERE id = ?2", params![status, segment_id])?;
    if n == 0 {
        return Err(HttpError(404, format!("unknown segment {segment_id}")));
    }
    ok(json!({"segment_id": segment_id, "review_status": status}))
}

fn clip(c: &Connection, segment_id: i64) -> Answer {
    let row: Option<Option<String>> =
        c.query_row("SELECT clip_path FROM segments WHERE id = ?1", [segment_id], |r| r.get(0)).optional()?;
    let Some(path) = row.flatten().filter(|p| !p.is_empty()) else {
        return Err(HttpError(404, format!("segment {segment_id} has no clip")));
    };
    let path = PathBuf::from(path);
    if !path.exists() {
        return Err(HttpError(404, format!("clip file missing: {}", file_name(&path))));
    }
    Ok(Reply::File { name: file_name(&path), path })
}

// --- EDL -------------------------------------------------------------------------------------------

fn put_edl(c: &Connection, edl_id: &str, update: EdlUpdate) -> Answer {
    let mut board = edl::load(c, edl_id).map_err(not_found)?;
    if let Some(name) = update.name {
        board.name = name;
    }
    if let Some(objective) = update.objective {
        board.objective = objective;
    }
    if let Some(style) = update.style {
        board.style = style;
    }
    board.items = update.items;
    edl::save(c, &mut board)?;
    ok(serde_json::to_value(&board)?)
}

fn rendered(s: &Settings, edl_id: &str, name: &str) -> Answer {
    let root = s.data_dir.join("renders");
    match (root.join(edl_id).join(name).canonicalize(), root.canonicalize()) {
        (Ok(path), Ok(root)) if path.starts_with(&root) && path.is_file() => Ok(Reply::File { path, name: name.into() }),
        _ => Err(HttpError(404, "render not found".into())),
    }
}

// --- storyboards -----------------------------------------------------------------------------------

fn storyboard_get(c: &Connection, id: &str) -> Answer {
    let row = doc::get_board(c, id).map_err(not_found)?;
    let (document, version) = doc::load_document(c, id, None)?;
    let mut out = serde_json::to_value(row)?;
    out["current_version"] = version.into();
    out["document"] = serde_json::to_value(document)?;
    out["script"] = serde_json::to_value(doc::load_script(c, id)?)?;
    out["versions"] = serde_json::to_value(doc::list_versions(c, id)?)?;
    ok(out)
}

fn script_or_new(c: &Connection, id: &str) -> autovid_core::Result<ScriptDocument> {
    Ok(doc::load_script(c, id)?.unwrap_or_else(|| ScriptDocument { storyboard_id: id.into(), ..ScriptDocument::default() }))
}

fn storyboard_put(c: &Connection, id: &str, update: StoryboardUpdate) -> Answer {
    let (mut document, _) = doc::load_document(c, id, None).map_err(not_found)?;
    document.scenes = update.scenes;
    if let Some(notes) = update.notes {
        document.notes = notes;
    }
    if let Some(missing) = update.missing_footage {
        document.missing_footage = missing;
    }
    let problems = agent::validate_document(c, &document, &script_or_new(c, id)?)?;
    if !problems.is_empty() {
        return Err(HttpError(400, problems.join("; ")));
    }
    let version = doc::save_document(c, id, &mut document, "user_edit", None)?;
    ok(json!({"storyboard_id": id, "version": version}))
}

fn script_put(c: &Connection, id: &str, update: ScriptUpdate) -> Answer {
    doc::get_board(c, id).map_err(not_found)?;
    let mut script = script_or_new(c, id)?;
    if let Some(title) = update.title {
        script.title = title;
    }
    if let Some(synopsis) = update.synopsis {
        script.synopsis = synopsis;
    }
    script.beats = update.beats;
    doc::save_script(c, &script, true)?; // marks dependent scenes stale + bumps version
    let (document, version) = doc::load_document(c, id, None)?;
    let stale: Vec<&str> = document.scenes.iter().filter(|s| s.stale).map(|s| s.id.as_str()).collect();
    ok(json!({"storyboard_id": id, "version": version, "stale_scenes": stale}))
}

fn compile(c: &Connection, id: &str) -> Answer {
    doc::get_board(c, id).map_err(not_found)?;
    let board = doc::compile_to_edl(c, id).map_err(|e| HttpError(400, e.to_string()))?;
    let validation = validate_edl(c, &board)?;
    ok(json!({"edl_id": board.id, "duration_s": board.duration_s(), "items": board.items.len(),
              "warnings": validation.warnings}))
}

// --- setup -----------------------------------------------------------------------------------------

fn setup_checks(s: &Settings) -> Value {
    let mut checks = vec![match autovid_core::ffmpeg::ffmpeg_path(s) {
        Ok(_) => json!({"name": "ffmpeg", "ok": true, "detail": "found"}),
        Err(e) => json!({"name": "ffmpeg", "ok": false, "detail": e.to_string().chars().take(160).collect::<String>()}),
    }];
    let liquid = !s.liquid_api_key.is_empty();
    checks.push(json!({"name": "Liquid d1 key", "ok": liquid, "detail": if liquid {
        format!("configured ({})", s.decision_model) } else { "not set — heuristic decisions stay active".into() }}));
    let vlm = !s.vlm_api_key.is_empty();
    checks.push(json!({"name": "VLM key", "ok": vlm,
                       "detail": if vlm { "configured" } else { "not set — windows will need manual review" }}));
    checks.push(json!({"name": "Catalog", "ok": s.db_path().exists(), "detail": s.db_path().display().to_string()}));
    // the d1 key is optional: heuristics stand in
    let all_ok = checks.iter().filter(|c| c["name"] != "Liquid d1 key").all(|c| c["ok"] == true);
    json!({"checks": checks, "ok": all_ok})
}

/// `PATH` for the engine: the `FFmpeg` 9.0 DLLs it links against first (outside `dev-env.cmd` the
/// engine otherwise exits 0xc0000135), as the CLI does.
fn engine_path_env() -> std::ffi::OsString {
    let dlls = autovid_core::config::repo_root().join(".deps").join("ffmpeg-9.0").join("bin");
    let rest = std::env::var_os("PATH").unwrap_or_default();
    std::env::join_paths(std::iter::once(dlls).chain(std::env::split_paths(&rest))).unwrap_or(rest)
}
