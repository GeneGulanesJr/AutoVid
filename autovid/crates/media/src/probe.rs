//! ffprobe wrapper: typed media metadata for ingested files.
//!
//! All timestamps anywhere in `AutoVid` are seconds (float) against the source timeline as reported
//! here — everything stays traceable to the original media.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::SystemTime;

use autovid_core::config::Settings;
use autovid_core::edl::round3;
use autovid_core::ffmpeg::ffprobe_path;
use autovid_core::{Error, Result};
use serde_json::Value;

use crate::run::{head, output};

/// The subset of ffprobe output `AutoVid` reasons about.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaInfo {
    pub duration_s: f64,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub fps: f64,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub has_audio: bool,
    pub format_name: String,
    pub size_bytes: i64,
    /// The whole `ffprobe -show_format -show_streams` JSON.
    pub raw: Value,
}

type Key = (PathBuf, Option<SystemTime>, u64);
static CACHE: LazyLock<Mutex<HashMap<Key, MediaInfo>>> = LazyLock::new(Mutex::default);
const CACHE_MAX: usize = 512;

/// Run `ffprobe -show_format -show_streams` and reduce to [`MediaInfo`].
///
/// Results are cached per (path, mtime, size): renders re-probe the same immutable derived clips
/// across stages/items, and a re-written file gets a new mtime, so entries stay correct.
pub fn probe(settings: &Settings, path: &Path) -> Result<MediaInfo> {
    let meta = std::fs::metadata(path).map_err(|e| Error::new(format!("cannot probe {}: {e}", path.display())))?;
    let key = (path.to_path_buf(), meta.modified().ok(), meta.len());
    if let Some(hit) = CACHE.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return Ok(hit.clone());
    }
    let info = probe_uncached(settings, path)?;
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    // shortcut: emptied when full instead of LRU eviction; upgrade if one run probes >512 files repeatedly.
    if cache.len() >= CACHE_MAX {
        cache.clear();
    }
    cache.insert(key, info.clone());
    Ok(info)
}

fn probe_uncached(settings: &Settings, path: &Path) -> Result<MediaInfo> {
    let out = output(
        Command::new(ffprobe_path(settings)?)
            .args(["-v", "quiet", "-print_format", "json", "-show_format", "-show_streams"])
            .arg(path),
    )?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Error::new(format!("ffprobe failed for {}: {}", path.display(), head(&stderr, 400))));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let data: Value = serde_json::from_str(if stdout.trim().is_empty() { "{}" } else { &stdout })?;
    Ok(media_info(data))
}

fn media_info(data: Value) -> MediaInfo {
    let format = &data["format"];
    let mut info = MediaInfo {
        format_name: format["format_name"].as_str().unwrap_or_default().to_string(),
        size_bytes: number(&format["size"]).map_or(0, |n| n as i64),
        duration_s: number(&format["duration"]).map_or(0.0, round3),
        ..MediaInfo::default()
    };
    for stream in data["streams"].as_array().into_iter().flatten() {
        match stream["codec_type"].as_str() {
            Some("video") if info.width.is_none() => {
                info.width = stream["width"].as_i64();
                info.height = stream["height"].as_i64();
                info.video_codec = stream["codec_name"].as_str().map(str::to_string);
                let rate = [&stream["avg_frame_rate"], &stream["r_frame_rate"]]
                    .into_iter()
                    .filter_map(Value::as_str)
                    .find(|r| !r.is_empty());
                info.fps = rate.map_or(0.0, parse_fps);
                // format duration can be missing for some containers; fall back.
                if info.duration_s == 0.0 {
                    info.duration_s = number(&stream["duration"]).map_or(0.0, round3);
                }
            }
            Some("audio") if !info.has_audio => {
                info.has_audio = true;
                info.audio_codec = stream["codec_name"].as_str().map(str::to_string);
            }
            _ => {}
        }
    }
    info.raw = data;
    info
}

/// ffprobe writes numbers as strings ("12.500000").
fn number(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

/// "30000/1001" → 29.97; empty/0/invalid → 0.0.
pub fn parse_fps(rate: &str) -> f64 {
    match rate.split_once('/') {
        Some((n, d)) => match (n.trim().parse::<f64>(), d.trim().parse::<f64>()) {
            (Ok(n), Ok(d)) if d != 0.0 => round3(n / d),
            _ => 0.0,
        },
        None => rate.trim().parse().unwrap_or(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{make_video, settings, tmp_dir};

    #[test]
    fn parses_frame_rates() {
        assert_eq!(parse_fps("30000/1001"), 29.97);
        assert_eq!(parse_fps("12/1"), 12.0);
        assert_eq!(parse_fps("0/0"), 0.0);
        assert_eq!(parse_fps("25"), 25.0);
        assert_eq!(parse_fps(""), 0.0);
        assert_eq!(parse_fps("x/y"), 0.0);
    }

    #[test]
    fn probes_a_synthetic_clip_and_caches_it() {
        let dir = tmp_dir();
        let s = settings(&dir);
        let clip = make_video(&dir.join("c.mp4"), 4, true);
        let info = probe(&s, &clip).unwrap();
        assert_eq!((info.width, info.height, info.fps), (Some(160), Some(120), 12.0));
        assert!((info.duration_s - 4.0).abs() < 0.1, "{}", info.duration_s);
        assert!(info.has_audio);
        assert_eq!(info.video_codec.as_deref(), Some("h264"));
        assert_eq!(info.audio_codec.as_deref(), Some("aac"));
        assert!(info.format_name.contains("mp4"));
        assert_eq!(info.size_bytes, std::fs::metadata(&clip).unwrap().len() as i64);
        assert!(info.raw["streams"].is_array());
        assert_eq!(probe(&s, &clip).unwrap(), info);
        assert!(probe(&s, &dir.join("nope.mp4")).is_err());
        std::fs::write(dir.join("bad.mp4"), b"not a video").unwrap();
        assert!(probe(&s, &dir.join("bad.mp4")).unwrap_err().0.contains("ffprobe failed"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn stream_duration_backs_up_a_missing_format_duration() {
        let info = media_info(serde_json::json!({
            "format": {"format_name": "matroska", "size": "10"},
            "streams": [{"codec_type": "video", "width": 4, "height": 2, "avg_frame_rate": "0/0",
                         "r_frame_rate": "25/1", "duration": "2.0004"}]}));
        assert_eq!((info.duration_s, info.fps, info.size_bytes, info.has_audio), (2.0, 0.0, 10, false));
    }
}
