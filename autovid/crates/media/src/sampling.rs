//! Coarse sampling: scene boundaries + fixed-interval grid frames.
//!
//! The baseline policy is ffmpeg scene-change detection for boundaries plus a fixed grid of frames
//! at `grid_interval_s`. The decision layer decides which regions deserve denser sampling on top.

use std::path::Path;

use autovid_core::config::Settings;
use autovid_core::edl::round3;
use autovid_core::{Error, Result, db};
use image::imageops::FilterType;
use rusqlite::{Connection, params};

use crate::frames::extract_grid_and_scene_changes;
use crate::ingest::{Asset, get_asset};

/// Analysis grid frames feed the VLM later — keep them legible.
pub const GRID_WIDTH: u32 = 512;
const MOTION_SIZE: u32 = 64;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingResult {
    pub asset_id: String,
    pub scene_changes: usize,
    pub grid_frames: usize,
    pub warnings: Vec<String>,
}

/// Mean absolute grayscale difference, 0..1, on a small common raster.
fn motion_score(prev: &[f32], cur: &[f32]) -> f64 {
    prev.iter().zip(cur).map(|(a, b)| f64::from((b - a).abs())).sum::<f64>() / cur.len() as f64
}

/// The frame as PIL's `convert("L").resize((64, 64))` sees it, scaled to 0..1.
fn load_gray(path: &Path) -> Result<Vec<f32>> {
    let rgb = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()
        .map_err(|e| Error::new(format!("cannot read frame {}: {e}", path.display())))?
        .to_rgb8();
    // ITU-R 601-2 luma with Pillow's fixed-point rounding (image's to_luma8 uses Rec. 709).
    let gray = image::GrayImage::from_fn(rgb.width(), rgb.height(), |x, y| {
        let [r, g, b] = rgb.get_pixel(x, y).0;
        image::Luma([((u32::from(r) * 19595 + u32::from(g) * 38470 + u32::from(b) * 7471 + 0x8000) >> 16) as u8])
    });
    let small = image::imageops::resize(&gray, MOTION_SIZE, MOTION_SIZE, FilterType::CatmullRom);
    Ok(small.pixels().map(|p| f32::from(p.0[0]) / 255.0).collect())
}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Run baseline sampling for one asset (idempotent: replaces prior rows).
pub fn sample_asset(conn: &Connection, settings: &Settings, asset_id: &str) -> Result<SamplingResult> {
    let asset = get_asset(conn, asset_id)?.ok_or_else(|| Error::new(format!("Unknown asset {asset_id}")))?;
    db::job_start(conn, asset_id, "sampling")?;
    match sample(conn, settings, &asset) {
        Ok(result) => {
            db::job_finish(conn, asset_id, "sampling", None)?;
            Ok(result)
        }
        Err(e) => {
            let msg = e.to_string();
            db::job_finish(conn, asset_id, "sampling", Some(&msg))?;
            conn.execute(
                "UPDATE assets SET status = 'error', error = ?1, updated_at = datetime('now') WHERE id = ?2",
                params![format!("sampling: {msg}"), asset_id],
            )?;
            Err(e)
        }
    }
}

fn sample(conn: &Connection, settings: &Settings, asset: &Asset) -> Result<SamplingResult> {
    let id = asset.id.as_str();
    let source = Path::new(&asset.path);
    if !source.exists() {
        return Err(Error::new(format!("Source file missing: {}", source.display())));
    }
    // One decode serves both the grid frames and the scene-change detections.
    let grid_dir = settings.assets_dir().join(id).join("grid");
    let (grid, changes) =
        extract_grid_and_scene_changes(settings, source, &grid_dir, "grid", settings.grid_interval_s, Some(GRID_WIDTH), settings.scene_threshold)?;

    let tx = conn.unchecked_transaction()?;
    tx.execute("DELETE FROM scenes WHERE asset_id = ?1", [id])?;
    {
        let mut insert = tx.prepare("INSERT INTO scenes (asset_id, start_s, score, source) VALUES (?1, ?2, ?3, 'scdet')")?;
        for c in &changes {
            insert.execute(params![id, round3(c.ts), c.score])?;
        }
    }
    tx.execute("DELETE FROM frames WHERE asset_id = ?1 AND kind = 'grid'", [id])?;
    {
        let mut insert = tx.prepare(
            "INSERT INTO frames (asset_id, ts, kind, path, scene_score, motion_score) VALUES (?1, ?2, 'grid', ?3, NULL, ?4)",
        )?;
        let mut prev: Option<Vec<f32>> = None;
        for (ts, path) in &grid {
            let gray = load_gray(path)?;
            let motion = prev.as_ref().map_or(0.0, |p| motion_score(p, &gray));
            prev = Some(gray);
            insert.execute(params![id, round3(*ts), path.to_string_lossy(), round4(motion)])?;
        }
    }
    tx.execute("UPDATE assets SET status = 'sampled', updated_at = datetime('now') WHERE id = ?1", [id])?;
    tx.commit()?;
    Ok(SamplingResult { asset_id: id.to_string(), scene_changes: changes.len(), grid_frames: grid.len(), warnings: Vec::new() })
}

/// Assets in `status` (the Python default is "ingested"), oldest first.
pub fn pending_assets(conn: &Connection, status: &str) -> Result<Vec<Asset>> {
    let mut stmt = conn.prepare("SELECT * FROM assets WHERE status = ?1 ORDER BY created_at")?;
    let rows = stmt.query_map([status], Asset::from_row)?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{ingest_file, ingest_folder};
    use crate::testutil::{make_multiscene_video, make_video, settings, tmp_dir};

    #[test]
    fn sample_asset_populates_frames_and_scenes_then_resamples() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_multiscene_video(&dir.join("multiscene.mp4"), 3.0, 3);
        let conn = db::connect(&s.db_path()).unwrap();
        let (_, id) = ingest_file(&conn, &s, &clip).unwrap();

        let result = sample_asset(&conn, &Settings { grid_interval_s: 3.0, ..s.clone() }, &id).unwrap();
        assert_eq!((result.scene_changes, result.grid_frames), (2, 3)); // 9 s clip, 3 s grid → t = 0, 3, 6
        let scenes: Vec<f64> = conn
            .prepare("SELECT start_s FROM scenes WHERE asset_id = ?1 ORDER BY start_s")
            .unwrap()
            .query_map([&id], |r| r.get(0))
            .unwrap()
            .map(std::result::Result::unwrap)
            .collect();
        assert!((scenes[0] - 3.0).abs() < 0.3 && (scenes[1] - 6.0).abs() < 0.3);
        let frames: Vec<(f64, String, f64)> = conn
            .prepare("SELECT ts, path, motion_score FROM frames WHERE asset_id = ?1 AND kind = 'grid' ORDER BY ts")
            .unwrap()
            .query_map([&id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(std::result::Result::unwrap)
            .collect();
        assert_eq!(frames.iter().map(|f| f.0).collect::<Vec<_>>(), [0.0, 3.0, 6.0]);
        assert_eq!(frames[0].2, 0.0);
        assert!(frames[1].2 > 0.2, "{}", frames[1].2); // the frame right after the t=3 hard cut
        assert!(frames.iter().all(|f| Path::new(&f.1).exists()));
        assert_eq!(get_asset(&conn, &id).unwrap().unwrap().status, "sampled");
        assert!(db::job_done(&conn, &id, "sampling").unwrap());

        let tight = sample_asset(&conn, &Settings { grid_interval_s: 1.5, ..s.clone() }, &id).unwrap();
        assert_eq!(tight.grid_frames, 6); // 0, 1.5, 3, 4.5, 6, 7.5
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM frames WHERE asset_id = ?1 AND kind = 'grid'", [&id], |r| r.get(0)).unwrap();
        assert_eq!(n, 6);
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_missing_source_is_recorded() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_video(&dir.join("gone.mp4"), 2, false);
        let conn = db::connect(&s.db_path()).unwrap();
        let (_, id) = ingest_file(&conn, &s, &clip).unwrap();
        std::fs::remove_file(&clip).unwrap();
        assert!(sample_asset(&conn, &s, &id).unwrap_err().0.contains("missing"));
        let asset = get_asset(&conn, &id).unwrap().unwrap();
        assert_eq!(asset.status, "error");
        assert!(asset.error.unwrap().contains("sampling"));
        assert!(!db::job_done(&conn, &id, "sampling").unwrap());
        assert!(sample_asset(&conn, &s, "a_nope").unwrap_err().0.contains("Unknown asset"));
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn pending_assets_shrink_as_they_are_sampled() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let folder = dir.join("footage");
        std::fs::create_dir_all(&folder).unwrap();
        for (n, name) in ["a.mp4", "b.mp4", "c.mov"].iter().enumerate() {
            make_video(&folder.join(name), 2 + n as u32, false);
        }
        let conn = db::connect(&s.db_path()).unwrap();
        ingest_folder(&conn, &s, &folder, true, None).unwrap();
        let pending = pending_assets(&conn, "ingested").unwrap();
        assert_eq!(pending.len(), 3);
        sample_asset(&conn, &s, &pending[0].id).unwrap();
        assert_eq!(pending_assets(&conn, "ingested").unwrap().len(), 2);
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}
