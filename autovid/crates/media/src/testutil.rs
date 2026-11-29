//! Test fixtures: tiny real videos generated with the bundled ffmpeg (as in the Python tests).

use std::path::{Path, PathBuf};
use std::process::Command;

use autovid_core::config::Settings;
use autovid_core::ffmpeg::ffmpeg_path;

pub fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("autovid-media-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Hermetic settings: no `.env`, the catalog under `dir`.
pub fn settings(dir: &Path) -> Settings {
    Settings { data_dir: dir.join("catalog"), ..Settings::default() }
}

fn ffmpeg(args: &[String]) {
    let out = Command::new(ffmpeg_path(&Settings::default()).unwrap()).args(args).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// A short synthetic clip: animated colour bars, 160x120 at 12 fps.
pub fn make_video(path: &Path, duration: u32, audio: bool) -> PathBuf {
    let mut a: Vec<String> = ["-y", "-v", "error", "-f", "lavfi", "-i"].map(String::from).to_vec();
    a.push(format!("testsrc2=duration={duration}:size=160x120:rate=12"));
    if audio {
        a.extend(["-f", "lavfi", "-i"].map(String::from));
        a.push(format!("sine=frequency=440:duration={duration}"));
    }
    a.extend(["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"].map(String::from));
    if audio {
        a.extend(["-c:a", "aac", "-shortest"].map(String::from));
    }
    a.push(path.to_string_lossy().into_owned());
    ffmpeg(&a);
    path.to_path_buf()
}

/// Concatenated distinct sources → hard cuts at `scene_s`, `2*scene_s`, …
pub fn make_multiscene_video(path: &Path, scene_s: f64, scenes: usize) -> PathBuf {
    let spec = format!("duration={scene_s}:size=160x120:rate=12");
    let sources = [format!("smptebars={spec}"), format!("testsrc2={spec}"), format!("color=red:{spec}"), format!("gradients={spec}")];
    let mut a: Vec<String> = ["-y", "-v", "error"].map(String::from).to_vec();
    for i in 0..scenes {
        a.extend(["-f".into(), "lavfi".into(), "-i".into(), sources[i % sources.len()].clone()]);
    }
    let inputs = (0..scenes).map(|i| format!("[{i}:v]")).collect::<Vec<_>>().concat();
    a.extend(["-filter_complex".into(), format!("{inputs}concat=n={scenes}:v=1[v]")]);
    a.extend(["-map", "[v]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"].map(String::from));
    a.push(path.to_string_lossy().into_owned());
    ffmpeg(&a);
    path.to_path_buf()
}
