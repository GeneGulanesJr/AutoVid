//! Generate a heterogeneous synthetic bench fixture + ground truth (port of
//! `tools/bench_fixture.py`).
//!
//! Four clips with different resolutions, frame rates, scene counts and audio, built from ffmpeg
//! lavfi sources so the true cut timestamps are exact. Writes `<folder>/truth.json` mapping clip
//! filename → true boundary seconds (the input for `run_bench`).
//!
//!     cargo run -p autovid-analyze --example bench_fixture -- <folder>

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use autovid_core::config::{Settings, repo_root};
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::edl::round3;

/// (name, width, height, fps, audio, [(lavfi source, seconds), …])
type Clip = (&'static str, u32, u32, u32, bool, &'static [(&'static str, u32)]);

const CLIPS: [Clip; 4] = [
    ("bench_a", 1280, 720, 30, false, &[("smptebars", 8), ("testsrc2", 8), ("color=c=black", 8)]),
    ("bench_b", 1920, 1080, 24, true, &[("gradients", 12), ("testsrc2", 12), ("color=c=red", 12), ("smptebars", 12)]),
    ("bench_c", 480, 270, 15, false, &[("testsrc2", 10), ("smptebars", 10)]),
    ("bench_d", 640, 480, 25, false, &[("gradients", 30)]),
];

fn make_clip(path: &Path, w: u32, h: u32, fps: u32, audio: bool, scenes: &[(&str, u32)]) {
    let mut cmd = Command::new(ffmpeg_path(&Settings::default()).expect("ffmpeg"));
    cmd.args(["-nostdin", "-y", "-v", "error"]);
    for (src, secs) in scenes {
        // a source that already carries an option ("color=c=black") continues with ':'
        let sep = if src.contains('=') { ':' } else { '=' };
        cmd.args(["-f", "lavfi", "-i", &format!("{src}{sep}duration={secs}:size={w}x{h}:rate={fps}")]);
    }
    let total: u32 = scenes.iter().map(|s| s.1).sum();
    if audio {
        cmd.args(["-f", "lavfi", "-i", &format!("sine=frequency=440:duration={total}")]);
    }
    let n = scenes.len();
    let inputs: String = (0..n).map(|i| format!("[{i}:v]")).collect::<Vec<_>>().concat();
    cmd.args(["-filter_complex", &format!("{inputs}concat=n={n}:v=1[v]"), "-map", "[v]"]);
    if audio {
        cmd.args(["-map", &format!("{n}:a")]);
    }
    cmd.args(["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"]);
    if audio {
        cmd.args(["-c:a", "aac", "-shortest"]);
    }
    let out = cmd.arg(path).output().expect("run ffmpeg");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

fn main() {
    let folder = std::env::args().nth(1).map_or_else(|| repo_root().join("bench").join("fixture"), PathBuf::from);
    std::fs::create_dir_all(&folder).expect("create fixture folder");
    let mut truth: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (name, w, h, fps, audio, scenes) in CLIPS {
        let file = format!("{name}.mp4");
        make_clip(&folder.join(&file), w, h, fps, audio, scenes);
        let cuts: Vec<f64> = (1..scenes.len()).map(|i| round3(f64::from(scenes[..i].iter().map(|s| s.1).sum::<u32>()))).collect();
        println!("{file}: {w}x{h}@{fps} audio={audio} cuts={cuts:?}");
        truth.insert(file, cuts);
    }
    let path = folder.join("truth.json");
    std::fs::write(&path, serde_json::to_string_pretty(&truth).expect("JSON")).expect("write truth.json");
    println!("truth.json → {}", path.display());
}
