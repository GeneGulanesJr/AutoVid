//! In-process background jobs, polled by the browser. One job at a time — the pipeline is
//! inherently sequential per catalog, and stages write the same tables.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde_json::{Value, json};

use crate::HttpError;

/// Long-lived desktop process: don't grow the history forever.
pub const MAX_JOBS: usize = 50;

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One background pipeline run.
pub struct Job {
    pub id: String,
    pub stage: String,
    /// running | done | error
    pub state: &'static str,
    pub done: usize,
    pub total: usize,
    pub current: String,
    pub log: Vec<String>,
    pub error: Option<String>,
    /// Endpoint-specific payload (an object), set when done.
    pub result: Value,
    started: u64,
}

impl Job {
    pub fn view(&self) -> Value {
        json!({
            "id": self.id, "stage": self.stage, "state": self.state,
            "done": self.done, "total": self.total, "current": self.current,
            "log": self.log[self.log.len().saturating_sub(8)..], "error": self.error, "result": self.result,
        })
    }
}

/// The running job as its target sees it.
#[derive(Clone)]
pub struct JobHandle(Arc<Mutex<Job>>);

impl JobHandle {
    pub fn with<T>(&self, f: impl FnOnce(&mut Job) -> T) -> T {
        f(&mut lock(&self.0))
    }

    pub fn log(&self, line: impl Into<String>) {
        self.with(|j| j.log.push(line.into()));
    }
}

#[derive(Default)]
pub struct JobRunner {
    jobs: Mutex<HashMap<String, JobHandle>>,
    seq: AtomicU64,
}

fn new_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

impl JobRunner {
    pub fn start(
        &self,
        stage: &str,
        target: impl FnOnce(&JobHandle) -> autovid_core::Result<()> + Send + 'static,
    ) -> Result<Value, HttpError> {
        let job = JobHandle(Arc::new(Mutex::new(Job {
            id: new_id(),
            stage: stage.into(),
            state: "running",
            done: 0,
            total: 0,
            current: String::new(),
            log: Vec::new(),
            error: None,
            result: json!({}),
            started: self.seq.fetch_add(1, Ordering::Relaxed),
        })));
        {
            let mut jobs = lock(&self.jobs);
            if let Some(running) = jobs.values().find(|j| j.with(|j| j.state == "running")) {
                let (id, stage) = running.with(|j| (j.id.clone(), j.stage.clone()));
                return Err(HttpError(409, format!("job {id} ({stage}) is still running — wait for it first")));
            }
            let id = job.with(|j| j.id.clone());
            jobs.insert(id, job.clone());
            if jobs.len() > MAX_JOBS {
                let mut by_age: Vec<(u64, String, bool)> =
                    jobs.values().map(|j| j.with(|j| (j.started, j.id.clone(), j.state == "running"))).collect();
                by_age.sort();
                let excess = jobs.len() - MAX_JOBS;
                for (_, id, running) in by_age.into_iter().take(excess) {
                    if !running {
                        jobs.remove(&id);
                    }
                }
            }
        }
        let view = job.with(|j| j.view());
        let handle = job.clone();
        std::thread::spawn(move || {
            // A panic must not leave the job "running": that would block every later job.
            let outcome = catch_unwind(AssertUnwindSafe(|| target(&handle)));
            handle.with(|j| match outcome {
                Ok(Ok(())) => j.state = "done",
                Ok(Err(e)) => {
                    eprintln!("job {} failed: {e}", j.id);
                    j.state = "error";
                    j.error = Some(e.to_string());
                }
                Err(panic) => {
                    let msg = panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_else(|| "job panicked".into());
                    j.state = "error";
                    j.error = Some(msg);
                }
            });
        });
        Ok(view)
    }

    pub fn get(&self, job_id: &str) -> Result<Value, HttpError> {
        lock(&self.jobs)
            .get(job_id)
            .map(|j| j.with(|j| j.view()))
            .ok_or_else(|| HttpError(404, format!("unknown job {job_id}")))
    }

    /// Newest first.
    pub fn list(&self) -> Vec<Value> {
        let mut jobs: Vec<(u64, Value)> = lock(&self.jobs).values().map(|j| j.with(|j| (j.started, j.view()))).collect();
        jobs.sort_by_key(|j| std::cmp::Reverse(j.0));
        jobs.into_iter().map(|(_, v)| v).collect()
    }
}
