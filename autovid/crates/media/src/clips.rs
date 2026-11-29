//! Clip extraction: source-accurate segments re-encoded for edit stability.
//!
//! Every clip keeps its provenance in the filename (`<asset_id>__<start_s>-<end_s>.mp4`) and in
//! the segments table; the original files are only ever read.

use std::path::Path;
use std::process::Command;

use autovid_core::config::Settings;
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::{Error, Result};

use crate::hwaccel_args;
use crate::run::{output, rc, stderr_text, tail};

pub fn clip_filename(asset_id: &str, start_s: f64, end_s: f64) -> String {
    format!("{asset_id}__{start_s:.3}-{end_s:.3}.mp4")
}

/// Extract `[start_s, end_s)` from `source` into `out_path` (libx264 veryfast crf 20, AAC).
///
/// Seek + re-encode gives frame-accurate cuts independent of keyframe placement.
pub fn extract_clip(settings: &Settings, source: &Path, out_path: &Path, start_s: f64, end_s: f64) -> Result<()> {
    if end_s <= start_s {
        return Err(Error::new(format!("invalid clip span [{start_s:.3}, {end_s:.3})")));
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut cmd = Command::new(ffmpeg_path(settings)?);
    cmd.args(["-nostdin", "-y", "-v", "error", "-ss", &format!("{start_s:.3}")])
        .args(hwaccel_args())
        .arg("-i")
        .arg(source)
        .args(["-t", &format!("{:.3}", end_s - start_s), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
        // x264's default (1.5x cores) needs ~8 GB per 4K encode and fails at the commit limit
        .args(["-threads", "4", "-c:a", "aac", "-movflags", "+faststart"])
        .arg(out_path);
    let out = output(&mut cmd)?;
    if !out.status.success() || !out_path.exists() {
        return Err(Error::new(format!("clip extraction failed (rc={}): {}", rc(&out), tail(&stderr_text(&out), 400))));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::probe;
    use crate::testutil::{make_video, settings, tmp_dir};

    #[test]
    fn filename_keeps_provenance() {
        assert_eq!(clip_filename("a_1", 1.0, 2.5), "a_1__1.000-2.500.mp4");
        assert_eq!(clip_filename("a_1", 0.0005, 12.3456), "a_1__0.001-12.346.mp4");
    }

    #[test]
    fn extracts_an_accurate_span() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let src = make_video(&dir.join("src.mp4"), 4, true);
        let out = dir.join("out").join(clip_filename("a_x", 1.0, 2.5));
        extract_clip(&s, &src, &out, 1.0, 2.5).unwrap();
        let info = probe(&s, &out).unwrap();
        assert!((info.duration_s - 1.5).abs() < 0.15, "{}", info.duration_s);
        assert!(info.has_audio);
        assert!(extract_clip(&s, &src, &out, 2.0, 2.0).unwrap_err().0.contains("invalid clip span"));
        assert!(extract_clip(&s, &dir.join("gone.mp4"), &dir.join("x.mp4"), 0.0, 1.0).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
