//! Speech-to-text stage: asset audio → timestamped utterances in `transcripts`.
//!
//! whisper.cpp with the Vulkan backend, which runs on AMD (and Intel/NVIDIA) GPUs. Needs the
//! Windows build + a ggml model under `whispercpp_dir` (`bin/whisper-cli.exe`,
//! `models/ggml-<model>.bin`, `models/ggml-silero-v5.1.2.bin`). Silence is dropped (VAD), which
//! otherwise shows up as hallucinated text. (The Python app's faster-whisper backend is not ported.)

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use autovid_core::config::Settings;
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::{Error, Result, db};
use rusqlite::{Connection, params};
use serde_json::Value;

use crate::ingest::get_asset;
use crate::run::{output, rc, stderr_text, tail};

/// `(start_s, end_s, text)`
pub type Utterance = (f64, f64, String);

fn cli(settings: &Settings) -> PathBuf {
    settings.whispercpp_dir.join("bin").join("whisper-cli.exe")
}

/// Timestamped utterances (and the detected language) of any audio/video file.
pub fn transcribe_file(settings: &Settings, source: &Path) -> Result<(Vec<Utterance>, Option<String>)> {
    let models = settings.whispercpp_dir.join("models");
    let (exe, model, vad) = (cli(settings), models.join(format!("ggml-{}.bin", settings.whisper_model)), models.join("ggml-silero-v5.1.2.bin"));
    for p in [&exe, &model, &vad] {
        if !p.exists() {
            return Err(Error::new(format!("whisper.cpp backend missing {}", p.display())));
        }
    }
    let tmp = std::env::temp_dir().join(format!("autovid-whisper-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp)?;
    let result = (|| {
        let (wav, out) = (tmp.join("audio.wav"), tmp.join("out"));
        let audio = output(
            Command::new(ffmpeg_path(settings)?).args(["-y", "-v", "error", "-i"]).arg(source).args(["-vn", "-ac", "1", "-ar", "16000"]).arg(&wav),
        )?;
        if !audio.status.success() {
            return Err(Error::new(format!("audio extraction failed (rc={}): {}", rc(&audio), tail(&stderr_text(&audio), 400))));
        }
        let proc = output(Command::new(&exe).args(whisper_args(&model, &wav, &vad, &out)))?;
        let stderr = stderr_text(&proc);
        if !proc.status.success() {
            return Err(Error::new(format!("whisper-cli failed (rc={}): {}", rc(&proc), tail(&stderr, 400))));
        }
        if !stderr.contains("ggml_vulkan: Found") {
            // seen in the wild: "GPU acceleration on" but CPU
            eprintln!("warning: whisper.cpp did not report a Vulkan device — this ran on the CPU");
        }
        let json: Value = serde_json::from_slice(&std::fs::read(out.with_extension("json"))?)?;
        parse_whispercpp(&json)
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}

/// `-mc 0` = no cross-segment context, so one bad line cannot poison the next ones.
/// `-vsd/-vmsd/-ml/-sow` keep segments sentence-sized: the default VAD merges speech across
/// pauses into 10 s+ spans, which would make the script's cuts land on dead air.
fn whisper_args<'a>(model: &'a Path, wav: &'a Path, vad: &'a Path, out: &'a Path) -> Vec<&'a OsStr> {
    let s = OsStr::new;
    vec![
        s("-m"), model.as_os_str(), s("-f"), wav.as_os_str(), s("-l"), s("auto"), s("-mc"), s("0"),
        s("--vad"), s("-vm"), vad.as_os_str(), s("-vsd"), s("300"), s("-vmsd"), s("6"), s("-ml"), s("70"),
        s("-sow"), s("-oj"), s("-of"), out.as_os_str(),
    ]
}

/// whisper-cli's `-oj` JSON → utterances and language.
fn parse_whispercpp(data: &Value) -> Result<(Vec<Utterance>, Option<String>)> {
    let items = data["transcription"].as_array().ok_or_else(|| Error::new("whisper.cpp output has no transcription"))?;
    let mut rows = Vec::new();
    for t in items {
        let text = t["text"].as_str().unwrap_or_default().trim();
        if text.is_empty() {
            continue;
        }
        let offset = |k: &str| t["offsets"][k].as_f64().ok_or_else(|| Error::new(format!("whisper.cpp segment without offsets.{k}")));
        let (start, end) = (offset("from")? / 1000.0, offset("to")? / 1000.0);
        // shortcut: whisper.cpp stretches a segment's end over trailing silence; cap it by a slow
        // speaking rate (9 chars/s). Upgrade: word-level timestamps (needs -dtw alignment heads).
        rows.push((start, end.min(start + text.chars().count() as f64 / 9.0 + 0.5), text.to_string()));
    }
    Ok((rows, data["result"]["language"].as_str().map(str::to_string)))
}

/// Transcribe one asset (replacing any earlier transcript); returns the utterance count.
pub fn transcribe_asset(conn: &Connection, settings: &Settings, asset_id: &str) -> Result<usize> {
    store_transcript(conn, asset_id, |source| transcribe_file(settings, source))
}

fn store_transcript(
    conn: &Connection,
    asset_id: &str,
    run: impl FnOnce(&Path) -> Result<(Vec<Utterance>, Option<String>)>,
) -> Result<usize> {
    let asset = get_asset(conn, asset_id)?.ok_or_else(|| Error::new(format!("Unknown asset {asset_id}")))?;
    let source = PathBuf::from(&asset.path);
    if !source.exists() {
        return Err(Error::new(format!("Source file missing: {}", source.display())));
    }
    db::job_start(conn, asset_id, "transcribe")?;
    let result = (|| {
        let (utterances, language) = run(&source)?;
        let tx = conn.unchecked_transaction()?;
        tx.execute("DELETE FROM transcripts WHERE asset_id = ?1", [asset_id])?;
        {
            let mut insert = tx.prepare("INSERT INTO transcripts (asset_id, start_s, end_s, text, language) VALUES (?1, ?2, ?3, ?4, ?5)")?;
            for (s, e, t) in &utterances {
                insert.execute(params![asset_id, s, e, t, language])?;
            }
        }
        tx.commit()?;
        Ok(utterances.len())
    })();
    let error = result.as_ref().err().map(ToString::to_string);
    db::job_finish(conn, asset_id, "transcribe", error.as_deref())?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tmp_dir;

    fn catalog(dir: &Path) -> Connection {
        let c = db::connect(&dir.join("t.db")).unwrap();
        let f = dir.join("DJI_0001.MP4");
        std::fs::write(&f, b"x").unwrap();
        c.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s, has_audio)
             VALUES ('a_0', 'sha0', ?1, ?1, 'DJI_0001.MP4', 30.0, 1)",
            [f.to_string_lossy()],
        )
        .unwrap();
        c
    }

    #[test]
    fn parses_whispercpp_json_and_caps_stretched_ends() {
        let data = serde_json::json!({"result": {"language": "tl"}, "transcription": [
            {"offsets": {"from": 500, "to": 9500}, "text": " Tara na!"},   // end stretched over silence
            {"offsets": {"from": 3000, "to": 3500}, "text": "  "},
            {"offsets": {"from": 10000, "to": 10400}, "text": "Oo"}]});
        let (rows, lang) = parse_whispercpp(&data).unwrap();
        assert_eq!(rows, [(0.5, 0.5 + 8.0 / 9.0 + 0.5, "Tara na!".to_string()), (10.0, 10.4, "Oo".to_string())]);
        assert_eq!(lang.as_deref(), Some("tl"));
        assert!(parse_whispercpp(&serde_json::json!({})).is_err());
    }

    #[test]
    fn whisper_args_keep_vad_and_auto_language() {
        let p = |x| Path::new(x);
        let a = whisper_args(p("m.bin"), p("a.wav"), p("vad.bin"), p("out"));
        let after = |flag: &str| a[a.iter().position(|x| *x == flag).unwrap() + 1].to_str().unwrap();
        assert!(a.contains(&OsStr::new("--vad")));
        assert_eq!((after("-l"), after("-vm"), after("-of"), after("-m")), ("auto", "vad.bin", "out", "m.bin"));
    }

    #[test]
    fn transcript_replaces_earlier_rows_and_tracks_the_job() {
        let dir = tmp_dir();
        let conn = catalog(&dir);
        let run = |_: &Path| Ok((vec![(0.5, 1.4, "Tara na!".to_string())], Some("tl".to_string())));
        assert_eq!(store_transcript(&conn, "a_0", run).unwrap(), 1);
        assert_eq!(store_transcript(&conn, "a_0", run).unwrap(), 1);
        let (n, text, lang): (i64, String, String) =
            conn.query_row("SELECT COUNT(*), MAX(text), MAX(language) FROM transcripts", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
        assert_eq!((n, text.as_str(), lang.as_str()), (1, "Tara na!", "tl"));
        assert!(db::job_done(&conn, "a_0", "transcribe").unwrap());

        let err = store_transcript(&conn, "a_0", |_| Err(Error::new("boom"))).unwrap_err();
        assert_eq!(err.0, "boom");
        assert!(!db::job_done(&conn, "a_0", "transcribe").unwrap());
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM transcripts", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 1); // a failed run keeps the old transcript
        assert!(store_transcript(&conn, "a_9", run).unwrap_err().0.contains("Unknown asset"));
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_backend_files_are_named() {
        let dir = tmp_dir();
        let conn = catalog(&dir);
        let s = Settings { whispercpp_dir: dir.join("wcpp"), ..Settings::default() };
        let err = transcribe_asset(&conn, &s, "a_0").unwrap_err();
        assert!(err.0.contains("whisper.cpp backend missing") && err.0.contains("whisper-cli.exe"), "{}", err.0);
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}
