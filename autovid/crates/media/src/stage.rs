//! One video file per EDL item (the Python render's `_materialize`), for the render engine.

use std::path::PathBuf;

use autovid_core::config::Settings;
use autovid_core::edl::Edl;
use autovid_core::{Error, Result};
use rusqlite::{Connection, OptionalExtension};

use crate::clips::extract_clip;
use crate::probe::probe;

/// The clip file of every item of `edl`, in item order, extracting whatever the items need.
///
/// - A segment's pre-extracted clip is reused only when the item covers the whole scene span (the
///   classic storyboard case).
/// - Music-driven items trim sub-spans of a scene, so each such item gets an accurate per-item clip
///   cut from the source, staged in `<data_dir>/renders/<edl id>/` (reproducible, never written
///   back over the scene clip). Staged clips are named by provenance `(segment, start, end)`, so
///   re-renders reuse them instead of re-extracting the whole timeline after a one-item edit.
pub fn stage_clips(conn: &Connection, settings: &Settings, edl: &Edl) -> Result<Vec<PathBuf>> {
    let mut clips = Vec::with_capacity(edl.items.len());
    for item in &edl.items {
        let row: Option<(Option<String>, f64, String)> = conn
            .query_row(
                "SELECT s.clip_path, s.start_s, a.path FROM segments s JOIN assets a ON a.id = s.asset_id WHERE s.id = ?1",
                [item.clip_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let (clip_path, seg_start, source) =
            row.ok_or_else(|| Error::new(format!("EDL item references unknown segment {}", item.clip_id)))?;

        let span = item.span();
        if let Some(clip) = clip_path.filter(|p| !p.is_empty()).map(PathBuf::from)
            && clip.exists()
            && item.source_start == seg_start
            && (probe(settings, &clip)?.duration_s - span).abs() < 0.25
        {
            clips.push(clip);
            continue;
        }

        let source = PathBuf::from(source);
        if !source.exists() {
            return Err(Error::new(format!("source file missing for segment {}: {}", item.clip_id, source.display())));
        }
        let stem = format!("item_{}_{:.3}-{:.3}", item.clip_id, item.source_start, item.source_end);
        let dir = settings.data_dir.join("renders").join(&edl.id);
        let staged = dir.join(format!("{stem}.mp4"));
        // a partial/corrupt staged clip (killed render) fails the probe and is re-extracted over,
        // so it can never poison every future render of this EDL
        if staged.exists() && probe(settings, &staged).is_ok_and(|i| (i.duration_s - span).abs() < 0.25) {
            clips.push(staged);
            continue;
        }
        // .part.mp4, not .part: ffmpeg picks its muxer from the extension
        let tmp = dir.join(format!("{stem}.part.mp4"));
        extract_clip(settings, &source, &tmp, item.source_start, item.source_end)?;
        std::fs::rename(&tmp, &staged)?;
        clips.push(staged);
    }
    Ok(clips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::clip_filename;
    use crate::testutil::{make_video, settings, tmp_dir};
    use autovid_core::db;
    use autovid_core::edl::EdlItem;
    use rusqlite::params;

    #[test]
    fn reuses_scene_clips_and_stages_sub_spans() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let src = make_video(&dir.join("src.mp4"), 6, true);
        let conn = db::connect(&s.db_path()).unwrap();
        conn.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name) VALUES ('a_1', 'h', ?1, ?1, 'src.mp4')",
            [src.to_string_lossy()],
        )
        .unwrap();
        let scene_clip = dir.join("clips").join(clip_filename("a_1", 1.0, 4.0));
        extract_clip(&s, &src, &scene_clip, 1.0, 4.0).unwrap();
        conn.execute(
            "INSERT INTO segments (id, asset_id, start_s, end_s, clip_path) VALUES (1, 'a_1', 1.0, 4.0, ?1), (2, 'a_1', 0.0, 6.0, NULL)",
            params![scene_clip.to_string_lossy()],
        )
        .unwrap();
        let edl = Edl {
            id: "e1".into(),
            items: vec![EdlItem::new(1, "a_1", 1.0, 4.0), EdlItem::new(1, "a_1", 1.5, 3.0), EdlItem::new(2, "a_1", 4.0, 5.5)],
            ..Edl::default()
        };
        let clips = stage_clips(&conn, &s, &edl).unwrap();
        let staged = s.data_dir.join("renders").join("e1");
        assert_eq!(clips, [scene_clip.clone(), staged.join("item_1_1.500-3.000.mp4"), staged.join("item_2_4.000-5.500.mp4")]);
        assert!((probe(&s, &clips[1]).unwrap().duration_s - 1.5).abs() < 0.25);
        assert!(!staged.join("item_1_1.500-3.000.part.mp4").exists());

        // a re-render reuses the staged clip; a corrupt one is extracted again
        let before = std::fs::metadata(&clips[1]).unwrap().modified().unwrap();
        std::fs::write(&clips[2], b"killed mid-render").unwrap();
        assert_eq!(stage_clips(&conn, &s, &edl).unwrap(), clips);
        assert_eq!(std::fs::metadata(&clips[1]).unwrap().modified().unwrap(), before);
        assert!((probe(&s, &clips[2]).unwrap().duration_s - 1.5).abs() < 0.25);

        let bad = Edl { items: vec![EdlItem::new(9, "a_1", 0.0, 1.0)], ..Edl::default() };
        assert!(stage_clips(&conn, &s, &bad).unwrap_err().0.contains("unknown segment 9"));
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}
