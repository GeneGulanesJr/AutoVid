//! Running ffmpeg-family programs and reading their logs.

use std::process::{Command, Output, Stdio};

use autovid_core::{Error, Result};

/// Input options for GPU decoding; ffmpeg falls back to the CPU when the GPU can't decode a file.
///
/// `AUTOVID_FFMPEG_HWACCEL`: d3d11va (Windows default, ~3.7x faster on 4K HEVC 10-bit than CPU),
/// auto (other OSes), or none. Frames are copied back to system memory, so every filter still works.
pub fn hwaccel_args() -> Vec<String> {
    hwaccel_from(std::env::var("AUTOVID_FFMPEG_HWACCEL").ok().as_deref())
}

fn hwaccel_from(value: Option<&str>) -> Vec<String> {
    let hw = value.filter(|v| !v.is_empty()).unwrap_or(if cfg!(windows) { "d3d11va" } else { "auto" });
    if hw.eq_ignore_ascii_case("none") { Vec::new() } else { vec!["-hwaccel".into(), hw.into()] }
}

/// Run to completion with stdout/stderr captured; stdin is closed so ffmpeg never waits on it.
/// shortcut: no timeout (the Python app used 120 s for ffprobe, 30-60 min for ffmpeg/whisper);
/// add a wait-with-deadline if a hung ffmpeg is ever seen.
pub(crate) fn output(cmd: &mut Command) -> Result<Output> {
    cmd.stdin(Stdio::null())
        .output()
        .map_err(|e| Error::new(format!("cannot run {}: {e}", cmd.get_program().to_string_lossy())))
}

pub(crate) fn rc(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}

/// stderr as text with `\r\n` and `\r` turned into `\n`, like Python's text-mode pipes.
pub(crate) fn stderr_text(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n").replace('\r', "\n")
}

/// The last `n` characters of the trimmed text (error messages quote the end of the log).
pub(crate) fn tail(s: &str, n: usize) -> String {
    let s = s.trim();
    s.chars().skip(s.chars().count().saturating_sub(n)).collect()
}

pub(crate) fn head(s: &str, n: usize) -> String {
    s.trim().chars().take(n).collect()
}

/// Every number (`\d+(?:\.\d+)?`) written directly after `key` in `s`, in order.
pub(crate) fn numbers_after(s: &str, key: &str) -> Vec<f64> {
    s.match_indices(key).filter_map(|(i, _)| leading_number(&s[i + key.len()..])).collect()
}

fn leading_number(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let int = b.iter().take_while(|c| c.is_ascii_digit()).count();
    if int == 0 {
        return None;
    }
    let frac = if b.get(int) == Some(&b'.') { b[int + 1..].iter().take_while(|c| c.is_ascii_digit()).count() } else { 0 };
    let end = if frac > 0 { int + 1 + frac } else { int };
    s[..end].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hwaccel_env() {
        assert_eq!(hwaccel_from(Some("none")).len(), 0);
        assert_eq!(hwaccel_from(Some("cuda")), ["-hwaccel", "cuda"]);
        assert_eq!(hwaccel_from(None)[0], "-hwaccel"); // GPU decode is on by default
        assert_eq!(hwaccel_from(Some(""))[0], "-hwaccel");
    }

    #[test]
    fn numbers_follow_the_key_only() {
        let log = "n:0 pts:0 pts_time:0 x pts_time:1.5 pts_time:-2 pts_time:3. pts_time:4.25s";
        assert_eq!(numbers_after(log, "pts_time:"), [0.0, 1.5, 3.0, 4.25]);
        assert_eq!(tail("  abcdef \n", 3), "def");
        assert_eq!(head("  abcdef", 2), "ab");
    }
}
