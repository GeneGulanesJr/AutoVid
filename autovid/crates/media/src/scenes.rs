//! Scene-change detection via ffmpeg's `select=gt(scene,T)` + metadata print.
//!
//! This is the conventional baseline boundary detector; the decision layer verifies/refines these
//! boundaries rather than replacing the mechanism.

use std::path::Path;
use std::process::Command;

use autovid_core::config::Settings;
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::{Error, Result};

use crate::hwaccel_args;
use crate::run::{numbers_after, output, rc, stderr_text, tail};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneChange {
    pub ts: f64,
    pub score: f64,
}

/// `(pts_time, scene_score)` pairs from `metadata=print` log output.
///
/// Pairs are matched line by line: a `pts_time` line arms a pending timestamp that the next
/// `lavfi.scene_score` line completes (same line or adjacent lines). Lines from a showinfo grid
/// branch sharing the log never arm or pair, so this is safe when scene detection shares a decode
/// with frame extraction.
pub fn parse_scene_pairs(stderr: &str) -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    let mut pending: Option<f64> = None;
    for line in stderr.split(['\n', '\r']) {
        if line.contains("Parsed_showinfo") {
            continue;
        }
        let ts = numbers_after(line, "pts_time:").first().copied();
        let score = numbers_after(line, "lavfi.scene_score=").first().copied();
        if let Some(ts) = ts {
            pending = Some(ts);
            if let Some(score) = score {
                pairs.push((ts, score));
                pending = None;
            }
            continue;
        }
        if let (Some(score), Some(ts)) = (score, pending) {
            pairs.push((ts, score));
            pending = None;
        }
    }
    pairs
}

/// Detections closer than `min_gap_s` merged, keeping the highest score.
pub fn merge_detections(found: &[SceneChange], min_gap_s: f64) -> Vec<SceneChange> {
    let mut ordered = found.to_vec();
    ordered.sort_by(|a, b| a.ts.total_cmp(&b.ts));
    let mut merged: Vec<SceneChange> = Vec::new();
    for change in ordered {
        if let Some(last) = merged.last_mut()
            && change.ts - last.ts < min_gap_s
        {
            if change.score > last.score {
                *last = change;
            }
            continue;
        }
        merged.push(change);
    }
    merged
}

pub(crate) fn changes_from_log(stderr: &str, min_gap_s: f64) -> Vec<SceneChange> {
    let found: Vec<SceneChange> = parse_scene_pairs(stderr).into_iter().map(|(ts, score)| SceneChange { ts, score }).collect();
    merge_detections(&found, min_gap_s)
}

/// Timestamps (source pts) where the scene score exceeds `threshold` (Python defaults: 0.3, 1.0).
///
/// For sampling, prefer [`crate::frames::extract_grid_and_scene_changes`], which produces the same
/// detections from a shared decode.
pub fn detect_scene_changes(settings: &Settings, source: &Path, threshold: f64, min_gap_s: f64) -> Result<Vec<SceneChange>> {
    let mut cmd = Command::new(ffmpeg_path(settings)?);
    cmd.args(["-nostdin", "-v", "info"])
        .args(hwaccel_args())
        .arg("-i")
        .arg(source)
        .args(["-vf", &format!("select='gt(scene,{threshold})',metadata=print"), "-fps_mode", "vfr", "-f", "null", "-"]);
    let out = output(&mut cmd)?;
    let stderr = stderr_text(&out);
    if !out.status.success() {
        return Err(Error::new(format!("scene detection failed (rc={}): {}", rc(&out), tail(&stderr, 400))));
    }
    Ok(changes_from_log(&stderr, min_gap_s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{make_multiscene_video, settings, tmp_dir};

    #[test]
    fn pairs_both_log_layouts_and_ignores_showinfo() {
        let log = "[Parsed_showinfo_1 @ 0x1] n:0 pts:0 pts_time:0 checksum\n\
                   [Parsed_metadata_1 @ 0x2] frame:0    pts:36      pts_time:3\n\
                   [Parsed_metadata_1 @ 0x2] lavfi.scene_score=0.912\n\
                   [Parsed_showinfo_1 @ 0x1] n:1 pts:72 pts_time:6\r\
                   [Parsed_metadata_1 @ 0x2] frame:1 pts_time:6.083 lavfi.scene_score=0.5\n\
                   lavfi.scene_score=0.7\n";
        assert_eq!(parse_scene_pairs(log), [(3.0, 0.912), (6.083, 0.5)]);
    }

    #[test]
    fn merges_close_detections_keeping_the_strongest() {
        let c = |ts, score| SceneChange { ts, score };
        let merged = merge_detections(&[c(3.5, 0.9), c(3.0, 0.4), c(6.0, 0.5), c(6.9, 0.6)], 1.0);
        assert_eq!(merged, [c(3.5, 0.9), c(6.9, 0.6)]);
    }

    #[test]
    fn detects_hard_cuts() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_multiscene_video(&dir.join("multiscene.mp4"), 3.0, 3);
        let changes = detect_scene_changes(&s, &clip, 0.3, 1.0).unwrap();
        assert_eq!(changes.len(), 2, "{changes:?}");
        assert!((changes[0].ts - 3.0).abs() < 0.3 && (changes[1].ts - 6.0).abs() < 0.3);
        assert!(changes.iter().all(|c| (0.3..=1.0).contains(&c.score)));
        // threshold above every observed score → no detections
        assert_eq!(detect_scene_changes(&s, &clip, 0.99, 1.0).unwrap(), []);
        assert!(detect_scene_changes(&s, &dir.join("nope.mp4"), 0.3, 1.0).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
