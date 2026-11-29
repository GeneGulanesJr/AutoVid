//! Folder ingestion: discovery, dedupe, metadata, thumbnails.
//!
//! Originals are never modified — every derived artifact lives under the catalog data dir keyed by
//! the asset id (`a_` + first 16 hex of the content sha256). Re-running ingest skips unchanged files
//! (same path + size) and never re-hashes known content; identical content found at a second path
//! is recorded as a duplicate on the original asset row.

use std::io::Read;
use std::path::{Path, PathBuf};

use autovid_core::config::Settings;
use autovid_core::{Error, Result, db};
use rusqlite::{Connection, OptionalExtension, Row, params};
use sha2::{Digest, Sha256};

use autovid_core::edl::round3;
use crate::frames::{PeriodicFrames, extract_periodic_frames};
use crate::probe::probe;

/// Lower-case, without the dot.
pub const SUPPORTED_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "webm", "m4v", "mpg", "mpeg", "ts", "wmv", "flv", "3gp"];

/// One `assets` row.
#[derive(Debug, Clone, PartialEq)]
pub struct Asset {
    pub id: String,
    pub sha256: String,
    pub path: String,
    pub original_path: String,
    pub original_name: String,
    pub status: String,
    pub duration_s: f64,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub fps: f64,
    pub has_audio: bool,
    pub size_bytes: i64,
    pub poster_path: Option<String>,
    pub dup_paths_json: String,
    pub ffprobe_json: String,
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

impl Asset {
    pub(crate) fn from_row(r: &Row) -> rusqlite::Result<Self> {
        Ok(Self {
            id: r.get("id")?,
            sha256: r.get("sha256")?,
            path: r.get("path")?,
            original_path: r.get("original_path")?,
            original_name: r.get("original_name")?,
            status: r.get("status")?,
            duration_s: r.get("duration_s")?,
            width: r.get("width")?,
            height: r.get("height")?,
            fps: r.get("fps")?,
            has_audio: r.get::<_, i64>("has_audio")? != 0,
            size_bytes: r.get("size_bytes")?,
            poster_path: r.get("poster_path")?,
            dup_paths_json: r.get("dup_paths_json")?,
            ffprobe_json: r.get("ffprobe_json")?,
            error: r.get("error")?,
            created_at: r.get("created_at")?,
            updated_at: r.get("updated_at")?,
        })
    }
}

pub fn asset_id_for(sha256: &str) -> String {
    format!("a_{}", &sha256[..16])
}

pub fn sha256_of(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// Sort key of Python's `sorted(paths)`: per component, case-insensitive on Windows.
fn path_key(p: &Path) -> Vec<String> {
    p.components()
        .map(|c| {
            let s = c.as_os_str().to_string_lossy();
            if cfg!(windows) { s.to_lowercase() } else { s.into_owned() }
        })
        .collect()
}

/// Video files only, sorted for deterministic ingest order.
pub fn scan_folder(folder: &Path, recursive: bool) -> Result<Vec<PathBuf>> {
    if !folder.is_dir() {
        return Err(Error::new(format!("Not a folder: {}", folder.display())));
    }
    let mut found = Vec::new();
    let mut dirs = vec![folder.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if recursive && entry.file_type()?.is_dir() {
                dirs.push(path.clone());
            }
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase());
            if path.is_file() && ext.is_some_and(|e| SUPPORTED_EXTENSIONS.contains(&e.as_str())) {
                found.push(path);
            }
        }
    }
    found.sort_by_cached_key(|p| path_key(p));
    Ok(found)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct IngestReport {
    pub added: Vec<String>,
    pub duplicates: Vec<String>,
    pub skipped: Vec<String>,
    pub failed: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestAction {
    Added,
    Duplicate,
    Skipped,
}

pub fn get_asset(conn: &Connection, asset_id: &str) -> Result<Option<Asset>> {
    Ok(conn.query_row("SELECT * FROM assets WHERE id = ?1", [asset_id], Asset::from_row).optional()?)
}

/// Contact-sheet thumbnails at `thumb_interval_s`; returns the frame count.
pub fn ensure_thumbs(conn: &Connection, settings: &Settings, asset_id: &str, source: &Path) -> Result<usize> {
    let asset = get_asset(conn, asset_id)?.ok_or_else(|| Error::new(format!("Unknown asset {asset_id}")))?;
    if asset.duration_s <= 0.0 {
        return Ok(0);
    }
    let thumbs_dir = settings.assets_dir().join(asset_id).join("thumbs");
    let extract = |keyframes_only| {
        let opts = PeriodicFrames { width: Some(settings.thumb_width), keyframes_only, ..PeriodicFrames::every(settings.thumb_interval_s) };
        extract_periodic_frames(settings, source, &thumbs_dir, &opts)
    };
    let mut thumbs = extract(true)?; // contact sheets need no exact frame
    if (thumbs.len() as f64) < (asset.duration_s / settings.thumb_interval_s).floor() {
        // Keyframes sparser than the thumb interval (long-GOP footage): decode every frame instead.
        for (_, path) in &thumbs {
            let _ = std::fs::remove_file(path);
        }
        thumbs = extract(false)?;
    }
    let tx = conn.unchecked_transaction()?;
    tx.execute("DELETE FROM frames WHERE asset_id = ?1 AND kind = 'thumb'", [asset_id])?;
    {
        let mut insert = tx.prepare("INSERT INTO frames (asset_id, ts, kind, path) VALUES (?1, ?2, 'thumb', ?3)")?;
        for (ts, path) in &thumbs {
            insert.execute(params![asset_id, round3(*ts), path.to_string_lossy()])?;
        }
    }
    if let Some((_, first)) = thumbs.first() {
        tx.execute("UPDATE assets SET poster_path = ?1 WHERE id = ?2", params![first.to_string_lossy(), asset_id])?;
    }
    tx.commit()?;
    Ok(thumbs.len())
}

/// Absolute path with symlinks resolved, without Windows' `\\?\` prefix (the form Python's
/// `Path.resolve()` gives), so catalog paths match the ones the Python app stored.
pub fn resolve(path: &Path) -> Result<PathBuf> {
    let full = std::fs::canonicalize(path)?;
    let s = full.to_string_lossy();
    Ok(if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        full
    })
}

/// Ingest one file; returns what happened and the asset id.
pub fn ingest_file(conn: &Connection, settings: &Settings, path: &Path) -> Result<(IngestAction, String)> {
    let path = resolve(path)?;
    let path_s = path.to_string_lossy().into_owned();
    let size = std::fs::metadata(&path)?.len() as i64;

    let existing: Option<(String, i64)> = conn
        .query_row("SELECT id, size_bytes FROM assets WHERE path = ?1", [&path_s], |r| Ok((r.get(0)?, r.get(1)?)))
        .optional()?;
    if let Some((id, known_size)) = existing
        && known_size == size
    {
        return Ok((IngestAction::Skipped, id));
    }

    let sha = sha256_of(&path)?;
    let asset_id = asset_id_for(&sha);

    if let Some(dupe) = get_asset(conn, &asset_id)? {
        let mut dupes: Vec<serde_json::Value> = serde_json::from_str(&dupe.dup_paths_json)?;
        dupes.push(path_s.into());
        conn.execute(
            "UPDATE assets SET dup_paths_json = ?1, updated_at = datetime('now') WHERE id = ?2",
            params![serde_json::to_string(&dupes)?, asset_id],
        )?;
        return Ok((IngestAction::Duplicate, asset_id));
    }

    let info = probe(settings, &path)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    conn.execute(
        "INSERT INTO assets (id, sha256, path, original_path, original_name,
                             duration_s, width, height, fps, has_audio,
                             size_bytes, ffprobe_json, status)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, 'ingested')",
        params![
            asset_id,
            sha,
            path_s,
            path_s,
            name,
            info.duration_s,
            info.width,
            info.height,
            info.fps,
            i64::from(info.has_audio),
            info.size_bytes,
            serde_json::to_string(&info.raw)?
        ],
    )?;
    Ok((IngestAction::Added, asset_id))
}

/// Called with (path, n, total) before each file.
pub type Progress<'a> = &'a mut dyn FnMut(&str, usize, usize);

/// Ingest every supported video under `folder` (idempotent, resumable).
pub fn ingest_folder(
    conn: &Connection,
    settings: &Settings,
    folder: &Path,
    recursive: bool,
    mut progress: Option<Progress>,
) -> Result<IngestReport> {
    let mut report = IngestReport::default();
    let files = scan_folder(folder, recursive)?;
    let total = files.len();
    for (i, path) in files.iter().enumerate() {
        let shown = path.to_string_lossy().into_owned();
        if let Some(p) = progress.as_mut() {
            p(&shown, i + 1, total);
        }
        // one bad file must not stop the batch
        let (action, asset_id) = match ingest_file(conn, settings, path) {
            Ok(done) => done,
            Err(e) => {
                eprintln!("Ingest failed for {shown}: {e}");
                report.failed.push(format!("{shown}: {e}"));
                continue;
            }
        };
        match action {
            IngestAction::Added => report.added.push(shown.clone()),
            IngestAction::Duplicate => report.duplicates.push(shown),
            IngestAction::Skipped => report.skipped.push(shown),
        }
        if action != IngestAction::Added {
            continue;
        }
        db::job_start(conn, &asset_id, "thumbs")?;
        match ensure_thumbs(conn, settings, &asset_id, path) {
            Ok(_) => db::job_finish(conn, &asset_id, "thumbs", None)?,
            Err(e) => {
                db::job_finish(conn, &asset_id, "thumbs", Some(&e.to_string()))?;
                eprintln!("Thumbnail generation failed for {}: {e}", path.display());
                conn.execute("UPDATE assets SET status = 'error', error = ?1 WHERE id = ?2", params![format!("thumbs: {e}"), asset_id])?;
            }
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{make_video, settings, tmp_dir};

    /// Three clips + a duplicate-to-be + a non-video file.
    fn video_folder(dir: &Path) -> PathBuf {
        let folder = dir.join("footage");
        std::fs::create_dir_all(folder.join("sub")).unwrap();
        make_video(&folder.join("clip_a.mp4"), 4, false);
        make_video(&folder.join("clip_b.mp4"), 6, true);
        make_video(&folder.join("sub").join("clip_c.mov"), 3, false);
        std::fs::write(folder.join("notes.txt"), "not a video").unwrap();
        folder
    }

    fn names(paths: &[PathBuf]) -> Vec<String> {
        paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
    }

    fn count(conn: &Connection, sql: &str) -> i64 {
        conn.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    #[test]
    fn scan_finds_only_videos() {
        let dir = tmp_dir();
        let folder = video_folder(&dir);
        assert_eq!(names(&scan_folder(&folder, true).unwrap()), ["clip_a.mp4", "clip_b.mp4", "clip_c.mov"]);
        assert_eq!(names(&scan_folder(&folder, false).unwrap()), ["clip_a.mp4", "clip_b.mp4"]);
        assert!(scan_folder(&dir.join("nope"), true).unwrap_err().0.starts_with("Not a folder"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sorts_like_python_paths() {
        let mut v = vec![PathBuf::from("a/b.mp4"), PathBuf::from("a/A.mp4"), PathBuf::from("a-b/x.mp4"), PathBuf::from("a/sub/c.mp4")];
        v.sort_by_cached_key(|p| path_key(p));
        // per component: "a" < "a-b"; and within "a", case-insensitive on Windows
        if cfg!(windows) {
            assert_eq!(v, [PathBuf::from("a/A.mp4"), PathBuf::from("a/b.mp4"), PathBuf::from("a/sub/c.mp4"), PathBuf::from("a-b/x.mp4")]);
        }
    }

    #[test]
    fn ingest_populates_catalog_thumbnails_and_jobs() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let folder = video_folder(&dir);
        let conn = db::connect(&s.db_path()).unwrap();
        let mut seen = Vec::new();
        let mut progress = |p: &str, n: usize, total: usize| seen.push((p.to_string(), n, total));
        let report = ingest_folder(&conn, &s, &folder, true, Some(&mut progress)).unwrap();
        assert_eq!((report.added.len(), report.failed.len()), (3, 0));
        assert_eq!(seen.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>(), [(1, 3), (2, 3), (3, 3)]);

        let rows: Vec<Asset> = conn
            .prepare("SELECT * FROM assets ORDER BY duration_s")
            .unwrap()
            .query_map([], Asset::from_row)
            .unwrap()
            .map(std::result::Result::unwrap)
            .collect();
        assert_eq!(rows.len(), 3);
        for row in &rows {
            assert_eq!(row.id, asset_id_for(&row.sha256));
            assert_eq!(row.sha256, sha256_of(Path::new(&row.path)).unwrap());
            assert!(row.duration_s > 0.0);
            assert_eq!((row.width, row.height, row.fps), (Some(160), Some(120), 12.0));
            let probe: serde_json::Value = serde_json::from_str(&row.ffprobe_json).unwrap();
            assert!(probe["format"]["format_name"].as_str().is_some_and(|f| !f.is_empty()));
            assert!(Path::new(&row.path).is_absolute() && !row.path.starts_with(r"\\?\") && Path::new(&row.path).exists());
            assert_eq!(row.status, "ingested");
        }
        let b = rows.iter().find(|r| r.original_name == "clip_b.mp4").unwrap();
        assert!(b.has_audio);

        // 6-second clip at the default 30 s thumb interval → 1 thumb at t=0
        let thumbs: Vec<(f64, String)> = conn
            .prepare("SELECT ts, path FROM frames WHERE asset_id = ?1 AND kind = 'thumb' ORDER BY ts")
            .unwrap()
            .query_map([&b.id], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(std::result::Result::unwrap)
            .collect();
        assert_eq!(thumbs.len(), 1);
        assert_eq!(thumbs[0].0, 0.0);
        assert!(Path::new(&thumbs[0].1).exists());
        assert_eq!(get_asset(&conn, &b.id).unwrap().unwrap().poster_path.as_deref(), Some(thumbs[0].1.as_str()));
        let tight = Settings { thumb_interval_s: 2.0, ..s.clone() };
        assert_eq!(ensure_thumbs(&conn, &tight, &b.id, Path::new(&b.path)).unwrap(), 3); // t = 0, 2, 4
        assert_eq!(count(&conn, &format!("SELECT COUNT(*) FROM frames WHERE asset_id = '{}' AND kind = 'thumb'", b.id)), 3);

        // job ledger
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM jobs WHERE stage = 'thumbs' AND status = 'done'"), 3);
        assert!(db::job_done(&conn, &b.id, "thumbs").unwrap());
        assert!(!db::job_done(&conn, &b.id, "nonexistent-stage").unwrap());

        // idempotent: a second run skips every file
        let again = ingest_folder(&conn, &s, &folder, true, None).unwrap();
        assert_eq!((again.added.len(), again.skipped.len()), (0, 3));
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM assets"), 3);

        // duplicates by content
        let copy = dir.join("same_content_elsewhere.mp4");
        std::fs::copy(folder.join("clip_a.mp4"), &copy).unwrap();
        let report = ingest_folder(&conn, &s, &dir, false, None).unwrap();
        assert_eq!(report.duplicates.len(), 1);
        let a = conn.query_row("SELECT * FROM assets WHERE original_name = 'clip_a.mp4'", [], Asset::from_row).unwrap();
        let dupes: Vec<String> = serde_json::from_str(&a.dup_paths_json).unwrap();
        assert_eq!(dupes, [resolve(&copy).unwrap().to_string_lossy()]);
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_bad_file_is_reported_not_fatal() {
        let dir = tmp_dir();
        let s = settings(&dir);
        std::fs::write(dir.join("broken.mp4"), b"not a video").unwrap();
        make_video(&dir.join("ok.mp4"), 2, false);
        let conn = db::connect(&s.db_path()).unwrap();
        let report = ingest_folder(&conn, &s, &dir, false, None).unwrap();
        assert_eq!((report.added.len(), report.failed.len()), (1, 1));
        assert!(report.failed[0].contains("broken.mp4") && report.failed[0].contains("ffprobe failed"));
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}
