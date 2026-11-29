//! Frame extraction helpers.
//!
//! Exact timestamps come from ffmpeg's `showinfo` log (`pts_time`), so every extracted frame is
//! recorded against the true source timeline — never assumed from filter arithmetic. (The `fps`
//! filter dropped all frames in the Python app's build; the `select`-based recipe is the reliable path.)

use std::path::{Path, PathBuf};
use std::process::Command;

use autovid_core::config::Settings;
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::{Error, Result};

use crate::hwaccel_args;
use crate::run::{numbers_after, output, rc, stderr_text, tail};
use crate::scenes::{SceneChange, changes_from_log};

/// Options of [`extract_periodic_frames`]; `PeriodicFrames::every(s)` gives the Python defaults.
#[derive(Debug, Clone)]
pub struct PeriodicFrames<'a> {
    pub interval_s: f64,
    pub width: Option<u32>,
    /// Output files are `<prefix>_%06d.jpg`.
    pub prefix: &'a str,
    pub start_s: Option<f64>,
    pub end_s: Option<f64>,
    /// ~8x faster: only keyframes are decoded, so frames snap to the nearest keyframe.
    pub keyframes_only: bool,
}

impl PeriodicFrames<'_> {
    pub fn every(interval_s: f64) -> Self {
        Self { interval_s, width: None, prefix: "ts", start_s: None, end_s: None, keyframes_only: false }
    }
}

/// Input-seek options for an optional `[start_s, end_s)` span.
///
/// Input seeking resets ffmpeg's timestamps to ~0, so callers rebase parsed `pts_time` values by
/// the returned offset to stay on the source timeline. A span that starts at 0 still gets `-t` —
/// without it the first window would decode the entire file instead of just its span.
fn seek_args(start_s: Option<f64>, end_s: Option<f64>) -> (Vec<String>, f64) {
    let start = start_s.unwrap_or(0.0);
    match end_s {
        Some(end) if end <= start => (Vec::new(), 0.0), // empty/invalid span
        _ if start > 0.0 => {
            let mut args = vec!["-ss".to_string(), format!("{start:.3}")];
            if let Some(end) = end_s {
                args.extend(["-t".to_string(), format!("{:.3}", end - start)]);
            }
            (args, start)
        }
        Some(end) => (vec!["-t".to_string(), format!("{end:.3}")], 0.0),
        None => (Vec::new(), 0.0),
    }
}

fn frame_files(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let head = format!("{prefix}_");
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            name.starts_with(&head) && name.ends_with(".jpg") && p.is_file()
        })
        .collect();
    files.sort();
    files
}

fn remove_all(files: &[PathBuf]) {
    for f in files {
        let _ = std::fs::remove_file(f);
    }
}

fn run_ffmpeg(cmd: &mut Command) -> Result<String> {
    let out = output(cmd)?;
    let stderr = stderr_text(&out);
    if !out.status.success() {
        return Err(Error::new(format!("ffmpeg failed (rc={}): {}", rc(&out), tail(&stderr, 400))));
    }
    Ok(stderr)
}

/// Runs a frame extraction; a failed run leaves no `<prefix>_*.jpg` behind.
fn run_frames(cmd: &mut Command, dir: &Path, prefix: &str) -> Result<String> {
    run_ffmpeg(cmd).inspect_err(|_| remove_all(&frame_files(dir, prefix)))
}

/// Timestamps matched to the written files, or an error (and no files) when the counts differ.
fn pair_frames(pts: Vec<f64>, dir: &Path, prefix: &str) -> Result<Frames> {
    let files = frame_files(dir, prefix);
    if pts.len() != files.len() {
        remove_all(&files);
        return Err(Error::new(format!(
            "frame extraction mismatch: {} pts_time entries vs {} files",
            pts.len(),
            files.len()
        )));
    }
    Ok(pts.into_iter().zip(files).collect())
}

/// `(ts, path)` of extracted frames, ts on the source timeline.
pub type Frames = Vec<(f64, PathBuf)>;

fn every_interval(interval_s: f64) -> String {
    format!("select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval_s})'")
}

/// Extract one frame every `interval_s`; returns `[(ts, path)]`.
///
/// Timestamps are the frames' true `pts_time` values on the source timeline. Output files are
/// `<prefix>_%06d.jpg` in `out_dir` (created if needed). When `start_s`/`end_s` are given, only
/// that span is decoded instead of the whole file — essential for per-window extraction.
pub fn extract_periodic_frames(settings: &Settings, source: &Path, out_dir: &Path, opts: &PeriodicFrames) -> Result<Frames> {
    let (seek, offset) = seek_args(opts.start_s, opts.end_s);
    std::fs::create_dir_all(out_dir)?;
    let pattern = out_dir.join(format!("{}_%06d.jpg", opts.prefix));
    let scale = opts.width.map_or_default(|w| format!(",scale={w}:-2"));
    let vf = format!("{},showinfo{scale}", every_interval(opts.interval_s));
    let mut cmd = Command::new(ffmpeg_path(settings)?);
    cmd.args(["-nostdin", "-y", "-v", "info"]).args(&seek).args(hwaccel_args());
    if opts.keyframes_only {
        cmd.args(["-skip_frame", "nokey"]);
    }
    cmd.arg("-i").arg(source).args(["-vf", &vf, "-fps_mode", "vfr"]).arg(&pattern);
    let stderr = run_frames(&mut cmd, out_dir, opts.prefix)?;
    let pts = numbers_after(&stderr, "pts_time:").into_iter().map(|t| t + offset).collect();
    pair_frames(pts, out_dir, opts.prefix)
}

/// Grid frames AND scene-change detections from a single decode (detections closer than 1 s merged).
///
/// Both branches split off one decoded stream — the grid branch keeps a frame every `interval_s`
/// (each branch has its own `prev_selected_t` state, so the grid phase is identical to running
/// [`extract_periodic_frames`] alone), while the scene branch evaluates `gt(scene,T)` per frame.
pub fn extract_grid_and_scene_changes(
    settings: &Settings,
    source: &Path,
    out_dir: &Path,
    prefix: &str,
    interval_s: f64,
    width: Option<u32>,
    scene_threshold: f64,
) -> Result<(Frames, Vec<SceneChange>)> {
    std::fs::create_dir_all(out_dir)?;
    let pattern = out_dir.join(format!("{prefix}_%06d.jpg"));
    let scale = width.map_or_default(|w| format!(",scale={w}:-2"));
    // nullsink (not -f null): a zero-detection scene branch must not fail the run the way an
    // empty muxer output would.
    let filter = format!(
        "[0:v]split=2[grid][scen];[grid]{},showinfo{scale}[gout];[scen]select='gt(scene,{scene_threshold})',metadata=print,nullsink",
        every_interval(interval_s)
    );
    let mut cmd = Command::new(ffmpeg_path(settings)?);
    cmd.args(["-nostdin", "-y", "-v", "info"])
        .args(hwaccel_args())
        .arg("-i")
        .arg(source)
        .args(["-filter_complex", &filter, "-map", "[gout]", "-fps_mode", "vfr"])
        .arg(&pattern);
    let stderr = run_frames(&mut cmd, out_dir, prefix)?;
    // showinfo logs one line per kept frame; scoping to those lines keeps the grid timestamps
    // unambiguous when the scene branch also logs pts_time.
    let pts = stderr
        .lines()
        .filter_map(|l| l.find("Parsed_showinfo").and_then(|i| numbers_after(&l[i..], "pts_time:").first().copied()))
        .collect();
    let frames = pair_frames(pts, out_dir, prefix)?;
    Ok((frames, changes_from_log(&stderr, 1.0)))
}

/// Extract the single frame at `ts` seconds; returns `(ts, out_path)`.
///
/// Input seeking resets ffmpeg's timestamps, so the frame's true source timestamp is the
/// requested `ts` itself.
pub fn frame_at(settings: &Settings, source: &Path, ts: f64, out_path: &Path, width: Option<u32>) -> Result<(f64, PathBuf)> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut cmd = Command::new(ffmpeg_path(settings)?);
    cmd.args(["-nostdin", "-y", "-v", "error"]).args(hwaccel_args()).args(["-ss", &format!("{ts:.3}")]).arg("-i").arg(source);
    if let Some(w) = width {
        cmd.args(["-vf", &format!("scale={w}:-2")]);
    }
    cmd.args(["-frames:v", "1"]).arg(out_path);
    run_ffmpeg(&mut cmd)?;
    if !out_path.exists() {
        return Err(Error::new(format!("no frame at t={ts:.3}s in {}", source.display())));
    }
    Ok((ts, out_path.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{make_multiscene_video, make_video, settings, tmp_dir};

    #[test]
    fn seek_args_cover_every_span_shape() {
        assert_eq!(seek_args(None, None), (vec![], 0.0));
        assert_eq!(seek_args(Some(0.0), Some(8.0)), (vec!["-t".into(), "8.000".into()], 0.0));
        assert_eq!(seek_args(Some(2.0), Some(5.5)), (vec!["-ss".into(), "2.000".into(), "-t".into(), "3.500".into()], 2.0));
        assert_eq!(seek_args(Some(2.0), None), (vec!["-ss".into(), "2.000".into()], 2.0));
        assert_eq!(seek_args(Some(4.0), Some(4.0)), (vec![], 0.0));
    }

    #[test]
    fn periodic_frames_carry_source_timestamps() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_video(&dir.join("c.mp4"), 6, false);
        let out = dir.join("frames");
        let all = extract_periodic_frames(&s, &clip, &out, &PeriodicFrames { width: Some(64), ..PeriodicFrames::every(2.0) }).unwrap();
        assert_eq!(all.iter().map(|f| f.0).collect::<Vec<_>>(), [0.0, 2.0, 4.0]);
        assert!(all.iter().all(|(_, p)| p.exists() && p.file_name().unwrap().to_string_lossy().starts_with("ts_")));
        assert_eq!(image::image_dimensions(&all[0].1).unwrap(), (64, 48));
        // a window: only that span is decoded, timestamps rebased to the source timeline
        let span = PeriodicFrames { prefix: "w", start_s: Some(3.0), end_s: Some(5.0), ..PeriodicFrames::every(1.0) };
        let ts: Vec<f64> = extract_periodic_frames(&s, &clip, &out, &span).unwrap().iter().map(|f| f.0).collect();
        assert_eq!(ts, [3.0, 4.0]);
        // a failed run leaves nothing behind
        assert!(extract_periodic_frames(&s, &dir.join("gone.mp4"), &out, &PeriodicFrames { prefix: "g", ..PeriodicFrames::every(1.0) }).is_err());
        assert_eq!(frame_files(&out, "g").len(), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn grid_and_scenes_share_one_decode() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_multiscene_video(&dir.join("m.mp4"), 3.0, 3);
        let (grid, changes) = extract_grid_and_scene_changes(&s, &clip, &dir.join("g"), "grid", 3.0, Some(128), 0.3).unwrap();
        assert_eq!(grid.iter().map(|f| f.0).collect::<Vec<_>>(), [0.0, 3.0, 6.0]);
        assert_eq!(changes.len(), 2);
        // zero detections must not fail the run
        let (grid, changes) = extract_grid_and_scene_changes(&s, &clip, &dir.join("g2"), "grid", 3.0, None, 0.99).unwrap();
        assert_eq!((grid.len(), changes.len()), (3, 0));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn frame_at_writes_one_frame() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_video(&dir.join("c.mp4"), 3, false);
        let (ts, path) = frame_at(&s, &clip, 1.5, &dir.join("f").join("one.jpg"), Some(80)).unwrap();
        assert_eq!(ts, 1.5);
        assert_eq!(image::image_dimensions(&path).unwrap(), (80, 60));
        assert!(frame_at(&s, &clip, 99.0, &dir.join("late.jpg"), None).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
