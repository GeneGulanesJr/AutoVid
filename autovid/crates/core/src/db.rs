//! The SQLite catalog: assets, frames, scenes, analyses, segments, decisions, EDLs, storyboards,
//! jobs, transcripts. `schema.sql` is the Python app's schema verbatim (version 5), so catalogs
//! made by either open in the other unchanged.

use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};

use crate::Result;

pub const SCHEMA_VERSION: i64 = 5;
const SCHEMA: &str = include_str!("schema.sql");

/// Open (creating if needed) the catalog DB with the same pragmas as the Python app.
pub fn connect(db_path: &Path) -> Result<Connection> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(db_path)?;
    // WAL + NORMAL: commits skip the per-transaction fsync; WAL stays consistent after a crash.
    conn.execute_batch(
        "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000; PRAGMA synchronous=NORMAL;",
    )?;
    init(&conn)?;
    Ok(conn)
}

fn init(conn: &Connection) -> Result<()> {
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if version >= SCHEMA_VERSION {
        return Ok(());
    }
    conn.execute_batch(SCHEMA)?;
    if version < 4 {
        // v3 → v4: edls.storyboard_id is new; ALTER has no IF NOT EXISTS.
        let has: bool = conn
            .prepare("SELECT 1 FROM pragma_table_info('edls') WHERE name = 'storyboard_id'")?
            .exists([])?;
        if !has {
            conn.execute("ALTER TABLE edls ADD COLUMN storyboard_id TEXT", [])?;
        }
    }
    conn.execute_batch(&format!("PRAGMA user_version = {SCHEMA_VERSION}"))?;
    Ok(())
}

// Job ledger — resumability: an (asset, stage) pair marked done is never redone.

pub fn job_done(conn: &Connection, asset_id: &str, stage: &str) -> Result<bool> {
    let status: Option<String> = conn
        .query_row("SELECT status FROM jobs WHERE asset_id = ?1 AND stage = ?2", params![asset_id, stage], |r| {
            r.get(0)
        })
        .optional()?;
    Ok(status.as_deref() == Some("done"))
}

/// Reset any previous attempt and mark the stage running (idempotent).
pub fn job_start(conn: &Connection, asset_id: &str, stage: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO jobs (asset_id, stage, status) VALUES (?1, ?2, 'running')
         ON CONFLICT(asset_id, stage) DO UPDATE SET
             status = 'running', detail = NULL, started_at = datetime('now'), finished_at = NULL",
        params![asset_id, stage],
    )?;
    Ok(())
}

pub fn job_finish(conn: &Connection, asset_id: &str, stage: &str, error: Option<&str>) -> Result<()> {
    conn.execute(
        "UPDATE jobs SET status = ?1, detail = ?2, finished_at = datetime('now') WHERE asset_id = ?3 AND stage = ?4",
        params![if error.is_some() { "error" } else { "done" }, error, asset_id, stage],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_schema_and_tracks_jobs() {
        let dir = std::env::temp_dir().join(format!("autovid-core-{}", uuid::Uuid::new_v4()));
        let conn = connect(&dir.join("autovid.db")).unwrap();
        conn.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name) VALUES ('a1','s','p','p','n')",
            [],
        )
        .unwrap();
        assert!(!job_done(&conn, "a1", "sample").unwrap());
        job_start(&conn, "a1", "sample").unwrap();
        job_finish(&conn, "a1", "sample", None).unwrap();
        assert!(job_done(&conn, "a1", "sample").unwrap());
        job_start(&conn, "a1", "sample").unwrap(); // a rerun resets it
        assert!(!job_done(&conn, "a1", "sample").unwrap());
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}
