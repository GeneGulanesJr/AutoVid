//! Footage kinds: what each asset *is*, from metadata and transcripts (no model calls).
//!
//! Tags, and what the pipeline does with them:
//!
//! - `speech`       talking footage: the cut stage ignores its (low) visual highlight score,
//!   because the value is in what is said.
//! - `timelapse`    time-compressed footage: a long run of near-identical shots; the script stage
//!   keeps at most one food shot from it.
//! - `other_camera` frame size / rate differs from most of the footage: rendering conforms it.
//! - `no_audio`     no audio track: rendering adds silence so clips can be joined.
//!
//! shortcut: timelapse is inferred from recording times. A clip counts when the next clip was
//! recorded `TIMELAPSE_RATIO` times its length later *and* it is in a different format (the usual
//! timelapse mode), or when the gap is extreme on its own. A long pause between ordinary clips
//! (waiting for food) has the ratio but not the format, so it is not flagged. Upgrade: read the
//! camera's own timelapse flag when the container carries one.

use std::collections::{BTreeSet, HashMap};

use autovid_core::Result;
use rusqlite::Connection;
use serde_json::Value;

/// Gap to the next clip / this clip's length, with a different format...
pub const TIMELAPSE_RATIO: f64 = 4.0;
/// ... or this much on its own.
pub const TIMELAPSE_RATIO_ALONE: f64 = 20.0;
/// Spoken seconds / clip seconds.
pub const SPEECH_DENSITY: f64 = 0.25;

/// The camera's `creation_time` (container or stream tag) as Unix seconds, else None.
fn recorded_at(ffprobe_json: &str) -> Option<f64> {
    let info: Value = serde_json::from_str(if ffprobe_json.is_empty() { "{}" } else { ffprobe_json }).ok()?;
    let streams = info["streams"].as_array().into_iter().flatten().map(|s| &s["tags"]);
    let time = std::iter::once(&info["format"]["tags"])
        .chain(streams)
        .map(|t| &t["creation_time"])
        .find(|v| !v.is_null() && v.as_str() != Some(""))?;
    parse_iso(time.as_str()?) // the first tag decides, even when it does not parse
}

/// ISO 8601 date-time (`2026-10-06T02:11:49.000000Z`, `+08:00` offsets) → Unix seconds; a time
/// without an offset counts as UTC.
fn parse_iso(s: &str) -> Option<f64> {
    let field = |a: usize, b: usize| s.get(a..b).filter(|t| t.bytes().all(|c| c.is_ascii_digit())).and_then(|t| t.parse::<i64>().ok());
    let (y, m, d) = (field(0, 4)?, field(5, 7)?, field(8, 10)?);
    if s.get(4..5) != Some("-") || s.get(7..8) != Some("-") || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let mut secs = days_from_civil(y, m, d) as f64 * 86400.0;
    let rest = s.get(10..)?;
    let Some(sep) = rest.chars().next() else { return Some(secs) };
    let rest = &rest[sep.len_utf8()..];
    let (time, offset) = match rest.find(['Z', '+', '-']) {
        Some(i) => rest.split_at(i),
        None => (rest, ""),
    };
    let mut parts = time.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let mi: f64 = parts.next().map_or(Some(0.0), |p| p.parse().ok())?;
    let sec: f64 = parts.next().map_or(Some(0.0), |p| p.parse().ok())?;
    if parts.next().is_some() || h >= 24.0 || mi >= 60.0 || sec >= 61.0 {
        return None;
    }
    secs += h * 3600.0 + mi * 60.0 + sec;
    match offset {
        "" | "Z" => {}
        _ => {
            let sign = if offset.starts_with('-') { -1.0 } else { 1.0 };
            let digits: String = offset[1..].chars().filter(|c| *c != ':').collect();
            let oh: f64 = digits.get(..2)?.parse().ok()?;
            let om: f64 = if digits.len() > 2 { digits.get(2..4)?.parse().ok()? } else { 0.0 };
            secs -= sign * (oh * 3600.0 + om * 60.0);
        }
    }
    Some(secs)
}

/// Days since 1970-01-01 of a proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// (width, height, fps x 100)
type Format = (Option<i64>, Option<i64>, i64);

struct Row {
    id: String,
    duration_s: f64,
    format: Format,
    has_audio: bool,
    when: Option<f64>,
}

/// Kind tags per asset id (an asset with no special kind maps to an empty set).
pub fn classify(conn: &Connection) -> Result<HashMap<String, BTreeSet<&'static str>>> {
    let mut stmt = conn.prepare("SELECT id, duration_s, fps, width, height, has_audio, ffprobe_json FROM assets")?;
    let rows: Vec<Row> = stmt
        .query_map([], |r| {
            let fps: Option<f64> = r.get(2)?;
            let probe: Option<String> = r.get(6)?;
            Ok(Row {
                id: r.get(0)?,
                duration_s: r.get::<_, Option<f64>>(1)?.unwrap_or(0.0),
                // fps compared at 2 decimals, like the Python app's round(fps, 2)
                format: (r.get(3)?, r.get(4)?, (fps.unwrap_or(0.0) * 100.0).round() as i64),
                has_audio: r.get::<_, Option<i64>>(5)?.unwrap_or(0) != 0,
                when: recorded_at(probe.as_deref().unwrap_or_default()),
            })
        })?
        .collect::<rusqlite::Result<_>>()?;

    let mut weight: Vec<(Format, f64)> = Vec::new();
    for r in &rows {
        match weight.iter_mut().find(|(f, _)| *f == r.format) {
            Some((_, w)) => *w += r.duration_s,
            None => weight.push((r.format, r.duration_s)),
        }
    }
    // the first format with the most footage, like Python's max() over an insertion-ordered dict
    let majority = weight.iter().fold(None, |best: Option<&(_, f64)>, x| match best {
        Some(b) if b.1 >= x.1 => Some(b),
        _ => Some(x),
    });

    let mut timed: Vec<&Row> = rows.iter().filter(|r| r.when.is_some()).collect();
    timed.sort_by(|a, b| a.when.unwrap().total_cmp(&b.when.unwrap()));
    let next_start: HashMap<&str, f64> = timed.windows(2).map(|w| (w[0].id.as_str(), w[1].when.unwrap())).collect();

    let mut speech: HashMap<String, f64> = HashMap::new();
    let mut stmt = conn.prepare("SELECT asset_id, SUM(end_s - start_s) FROM transcripts GROUP BY asset_id")?;
    for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (id, s) = row?;
        speech.insert(id, s.unwrap_or(0.0));
    }

    let mut kinds = HashMap::new();
    for r in &rows {
        let mut tags = BTreeSet::new();
        let dur = r.duration_s;
        if !r.has_audio {
            tags.insert("no_audio");
        }
        if majority.is_some_and(|m| m.0 != r.format) {
            tags.insert("other_camera");
        }
        if dur > 0.0
            && let (Some(next), Some(when)) = (next_start.get(r.id.as_str()), r.when)
        {
            let ratio = (next - when) / dur;
            if ratio >= TIMELAPSE_RATIO_ALONE || (ratio >= TIMELAPSE_RATIO && tags.contains("other_camera")) {
                tags.insert("timelapse");
            }
        }
        if dur > 0.0 && speech.get(&r.id).copied().unwrap_or(0.0) / dur >= SPEECH_DENSITY {
            tags.insert("speech");
        }
        kinds.insert(r.id.clone(), tags);
    }
    Ok(kinds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tmp_dir;
    use autovid_core::db;
    use rusqlite::params;

    fn asset(c: &Connection, n: u32, at: &str, dur: f64, fps: f64, size: (i64, i64), audio: i64) {
        let tags = serde_json::json!({"format": {"tags": {"creation_time": format!("2026-10-06T{at}.000000Z")}}});
        c.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s, fps, width, height,
             has_audio, ffprobe_json) VALUES (?1,?2,'p','p',?3,?4,?5,?6,?7,?8,?9)",
            params![format!("a{n}"), format!("s{n}"), format!("c{n}.mp4"), dur, fps, size.0, size.1, audio, tags.to_string()],
        )
        .unwrap();
    }

    fn set(tags: &[&'static str]) -> BTreeSet<&'static str> {
        tags.iter().copied().collect()
    }

    #[test]
    fn classify_flags_timelapse_other_camera_no_audio_and_speech() {
        let dir = tmp_dir();
        let c = db::connect(&dir.join("k.db")).unwrap();
        let big = (3840, 2880);
        asset(&c, 0, "02:11:49", 90.0, 23.98, big, 1); // ordinary, then the next starts 2 min later
        asset(&c, 1, "02:14:14", 60.0, 23.98, big, 1);
        asset(&c, 2, "02:26:38", 60.0, 23.98, big, 1); // 8 min wait after it: ratio 8, same format
        asset(&c, 3, "02:35:00", 78.0, 29.97, (3840, 2160), 1); // other format, next clip 20 min later
        asset(&c, 4, "02:55:00", 2.0, 23.98, big, 0);
        c.execute("INSERT INTO transcripts (asset_id, start_s, end_s, text) VALUES ('a0', 0, 40, 'chika')", []).unwrap();
        let kinds = classify(&c).unwrap();
        assert_eq!(kinds["a0"], set(&["speech"])); // 40 s of 90 s spoken
        assert_eq!(kinds["a2"], set(&[])); // a long pause is not a timelapse
        assert_eq!(kinds["a3"], set(&["other_camera", "timelapse"]));
        assert_eq!(kinds["a4"], set(&["no_audio"])); // last clip: no gap to measure
        drop(c);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn extreme_gap_alone_marks_a_timelapse_and_missing_metadata_is_harmless() {
        let dir = tmp_dir();
        let c = db::connect(&dir.join("k.db")).unwrap();
        asset(&c, 0, "01:00:00", 30.0, 23.98, (3840, 2880), 1);
        asset(&c, 1, "02:00:00", 30.0, 23.98, (3840, 2880), 1); // gap 3600 s / 30 s = 120x
        c.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s, ffprobe_json)
             VALUES ('x', 'sx', 'p', 'p', 'x.mp4', 10, 'not json')",
            [],
        )
        .unwrap();
        let kinds = classify(&c).unwrap();
        assert!(kinds["a0"].contains("timelapse"));
        assert!(kinds["x"].is_subset(&set(&["no_audio", "other_camera"])));
        drop(c);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn parses_camera_timestamps() {
        let base = parse_iso("2026-10-06T02:11:49.000000Z").unwrap();
        assert_eq!(base, 1_791_252_709.0); // Python's datetime.fromisoformat(...).timestamp()
        assert_eq!(parse_iso("2026-10-06 10:11:49+08:00"), Some(base));
        assert_eq!(parse_iso("2026-10-06T02:11:49"), Some(base));
        assert_eq!(parse_iso("2026-10-06T01:11:49-0100"), Some(base));
        assert_eq!(parse_iso("2026-10-06"), Some(base - 2.0 * 3600.0 - 11.0 * 60.0 - 49.0));
        assert_eq!(parse_iso("yesterday"), None);
        assert_eq!(recorded_at(r#"{"streams":[{"tags":{"creation_time":"2026-10-06T02:11:49Z"}}]}"#), Some(base));
        assert_eq!(recorded_at(r#"{"format":{"tags":{"creation_time":"bad"}},"streams":[{"tags":{"creation_time":"2026-10-06T02:11:49Z"}}]}"#), None);
    }
}
