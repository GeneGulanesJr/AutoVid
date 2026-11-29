//! Music analysis: measurable timing for music-driven editing (port of `autovid/music.py`).
//!
//! Extracts what the planner needs from a BGM track — beat timestamps, tempo, an approximate
//! downbeat grid, an RMS energy envelope, and energy-based sections — from an ffmpeg-decoded mono
//! waveform, with a port of the librosa routines the Python app used (see [`dsp`]). Editorial
//! labels (intro/build/climax/outro) are inferred later by the planner from the energy curve; this
//! module stays measurable.
//!
//! Downbeats are an approximation assuming 4/4: the bar phase is chosen as the beat offset whose
//! beats carry the most onset strength. Good enough for placing emphasis; not a substitute for a
//! dedicated downbeat tracker.

pub mod dsp;

use std::fmt;
use std::path::Path;
use std::process::Command;

use autovid_core::config::Settings;
use autovid_core::edl::{EdlItem, round3};
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_core::{AskJson, Error, Result};
use base64::Engine;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;

pub const SR: u32 = 22050;
/// Shorter energy sections carry no editing value.
pub const ENERGY_SECTION_MIN_S: f64 = 8.0;
/// Fraction of the median level change that counts.
pub const ENERGY_CHANGE_SENSITIVITY: f64 = 0.35;
/// The song plays at least this long before its peak.
pub const MIN_BUILD_S: f64 = 20.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicSection {
    pub start: f64,
    pub end: f64,
    pub energy_mean: f64,
    /// -1 falling, 0 flat, +1 rising vs the previous section.
    pub energy_trend: i32,
}

#[derive(Clone)]
pub struct MusicAnalysis {
    pub path: String,
    pub duration_s: f64,
    pub tempo_bpm: f64,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub sections: Vec<MusicSection>,
    pub analyzer: String,
    /// Decoded mono waveform at [`SR`], kept so per-section mood calls slice memory instead of
    /// re-decoding the file with a fresh ffmpeg process each time.
    pub waveform: Option<Vec<f32>>,
}

impl Default for MusicAnalysis {
    fn default() -> Self {
        Self {
            path: String::new(),
            duration_s: 0.0,
            tempo_bpm: 0.0,
            beats: Vec::new(),
            downbeats: Vec::new(),
            sections: Vec::new(),
            analyzer: "librosa".into(),
            waveform: None,
        }
    }
}

impl fmt::Debug for MusicAnalysis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MusicAnalysis")
            .field("path", &self.path)
            .field("duration_s", &self.duration_s)
            .field("tempo_bpm", &self.tempo_bpm)
            .field("beats", &self.beats)
            .field("downbeats", &self.downbeats)
            .field("sections", &self.sections)
            .field("analyzer", &self.analyzer)
            .finish_non_exhaustive()
    }
}

/// The waveform is left out of equality, as in the Python dataclass.
impl PartialEq for MusicAnalysis {
    fn eq(&self, o: &Self) -> bool {
        (&self.path, self.duration_s, self.tempo_bpm, &self.beats, &self.downbeats, &self.sections, &self.analyzer)
            == (&o.path, o.duration_s, o.tempo_bpm, &o.beats, &o.downbeats, &o.sections, &o.analyzer)
    }
}

fn tail(s: &str, n: usize) -> String {
    let s = s.trim();
    let skip = s.chars().count().saturating_sub(n);
    s.chars().skip(skip).collect()
}

/// numpy `.round(3)` (half to even).
fn round3_even(x: f64) -> f64 {
    (x * 1000.0).round_ties_even() / 1000.0
}

/// Runs ffmpeg writing raw s16le mono to stdout; the Python app wrote a 16-bit WAV and read it
/// back, so the samples are the same.
// shortcut: no 600 s/300 s timeout like the Python subprocess call; add a watchdog thread if
// ffmpeg is ever seen hanging.
fn ffmpeg_s16(settings: &Settings, pre: &[String], path: &Path, rate: u32, what: &str) -> Result<Vec<i16>> {
    let out = Command::new(ffmpeg_path(settings)?)
        .args(["-nostdin", "-y", "-v", "error"])
        .args(pre)
        .arg("-i")
        .arg(path)
        .args(["-ac", "1", "-ar", &rate.to_string(), "-f", "s16le", "-acodec", "pcm_s16le", "-"])
        .output()?;
    if !out.status.success() {
        return Err(Error::new(format!("{what} failed: {}", tail(&String::from_utf8_lossy(&out.stderr), 300))));
    }
    Ok(out.stdout.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect())
}

/// Any audio/video container → mono f32 waveform at [`SR`] via ffmpeg.
pub fn decode_mono(settings: &Settings, path: &Path) -> Result<Vec<f32>> {
    let pcm = ffmpeg_s16(settings, &[], path, SR, "audio decode")?;
    Ok(pcm.into_iter().map(|s| f32::from(s) / 32768.0).collect())
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Split the RMS envelope into sustained-energy sections (start, end, mean).
///
/// Compares the mean level of adjacent ~2–4 s windows; a relative jump of
/// [`ENERGY_CHANGE_SENSITIVITY`] × the median level marks a section cut.
pub fn energy_sections(times: &[f64], rms: &[f64]) -> Vec<(f64, f64, f64)> {
    if rms.len() < 8 {
        return vec![(times[0], times[times.len() - 1], mean(rms))];
    }
    let win = (rms.len() / 32).max(8);
    let step = (win / 2).max(1);
    let (mut levels, mut centers) = (Vec::new(), Vec::new());
    for i in (0..=rms.len() - win).step_by(step) {
        levels.push(mean(&rms[i..i + win]));
        centers.push(times[i + win / 2]);
    }
    let mut sorted = levels.clone();
    sorted.sort_by(f64::total_cmp);
    let m = sorted.len();
    let median = if m % 2 == 1 { sorted[m / 2] } else { f64::midpoint(sorted[m / 2 - 1], sorted[m / 2]) };
    let scale = if median == 0.0 { 1.0 } else { median };

    let mut cut_times: Vec<f64> = Vec::new();
    for i in 1..levels.len() {
        if (levels[i] - levels[i - 1]).abs() > ENERGY_CHANGE_SENSITIVITY * scale {
            let t = f64::midpoint(centers[i - 1], centers[i]);
            if cut_times.last().is_none_or(|&last| t - last > ENERGY_SECTION_MIN_S) {
                cut_times.push(t);
            }
        }
    }

    let mut edges = vec![times[0]];
    edges.extend(cut_times);
    edges.push(times[times.len() - 1]);
    let mut sections: Vec<(f64, f64, f64)> = Vec::new();
    for w in edges.windows(2) {
        let (a, b) = (w[0], w[1]);
        let inside: Vec<f64> = times.iter().zip(rms).filter(|(t, _)| **t >= a && **t < b).map(|(_, r)| *r).collect();
        if inside.is_empty() {
            continue;
        }
        let mean = mean(&inside);
        if let Some(prev) = sections.last_mut().filter(|_| b - a < ENERGY_SECTION_MIN_S) {
            // too short to edit against — fold into the previous section
            *prev = (prev.0, b, f64::midpoint(prev.2, mean));
            continue;
        }
        sections.push((a, b, mean));
    }
    sections
}

/// `[start, end)` of an audio file as base64 mono int16 PCM at `sample_rate` (Python defaults:
/// `max_s` 28, `sample_rate` 16000).
///
/// Sections longer than `max_s` contribute their middle `max_s` window (the checkpoint cuts audio
/// at 30 s; 28 s leaves transport headroom). Feeds the decision layer's audio mood tool.
///
/// `waveform` (mono f32 at [`SR`], as carried by [`MusicAnalysis`]) serves the section from
/// memory; without it the span is decoded from the file with a fresh ffmpeg process.
pub fn section_audio_b64(
    settings: &Settings,
    path: &Path,
    mut start: f64,
    mut end: f64,
    max_s: f64,
    sample_rate: u32,
    waveform: Option<&[f32]>,
) -> Result<String> {
    if end - start > max_s {
        let mid = f64::midpoint(start, end);
        (start, end) = (mid - max_s / 2.0, mid + max_s / 2.0);
    }
    start = start.max(0.0);
    let zero = || Error::new(format!("section audio decoded to zero samples: {}", path.display()));

    let pcm: Vec<i16> = if let Some(wave) = waveform {
        let sr = f64::from(SR);
        let a = ((start * sr) as usize).min(wave.len());
        let b = ((end * sr).max(0.0) as usize).min(wave.len());
        let seg = &wave[a..b.max(a)];
        if seg.is_empty() {
            return Err(zero());
        }
        let to_i16 = |v: f64| (v.clamp(-1.0, 1.0) * 32767.0) as i16;
        if sample_rate == SR {
            seg.iter().map(|&v| to_i16(f64::from(v))).collect()
        } else {
            let n_out = ((seg.len() as f64 * f64::from(sample_rate) / sr).round_ties_even() as usize).max(1);
            let last = (seg.len() - 1) as f64;
            (0..n_out)
                .map(|i| {
                    let x = if n_out == 1 { 0.0 } else { last * i as f64 / (n_out - 1) as f64 };
                    let j = (x.floor() as usize).min(seg.len() - 1);
                    let v = if j + 1 < seg.len() {
                        f64::from(seg[j]) + (f64::from(seg[j + 1]) - f64::from(seg[j])) * (x - j as f64)
                    } else {
                        f64::from(seg[j])
                    };
                    to_i16(v)
                })
                .collect()
        }
    } else {
        let pre = ["-ss".to_string(), format!("{start:.3}"), "-t".into(), format!("{:.3}", end - start)];
        let pcm = ffmpeg_s16(settings, &pre, path, sample_rate, "section audio decode")?;
        if pcm.is_empty() {
            return Err(zero());
        }
        pcm
    };
    let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// Full measurable analysis of a music/BGM file.
pub fn analyze_music(settings: &Settings, path: &Path) -> Result<MusicAnalysis> {
    if !path.exists() {
        return Err(Error::new(format!("music file missing: {}", path.display())));
    }
    let y = decode_mono(settings, path)?;
    let sr = f64::from(SR);
    if y.len() < SR as usize {
        return Err(Error::new(format!("music file too short: {}", path.display())));
    }
    let duration_s = round3_even(y.len() as f64 / sr);
    let frame_s = dsp::HOP as f64 / sr;

    let spec = dsp::log_mel(&y, sr);
    let (tempo, beat_frames) = dsp::beat_track(&dsp::onset_strength(&spec, true), sr);
    let beats: Vec<f64> = beat_frames.iter().map(|&f| round3_even(f as f64 * frame_s)).collect();
    let tempo_bpm = (tempo * 100.0).round_ties_even() / 100.0;

    // downbeat approximation: 4/4 bar phase with the strongest onsets
    let onset = dsp::onset_strength(&spec, false);
    let onset_times: Vec<f64> = (0..onset.len()).map(|t| t as f64 * frame_s).collect();
    let mut downbeats = Vec::new();
    if beats.len() >= 8 {
        let strengths: Vec<f64> = beats
            .iter()
            .map(|&b| onset[onset_times.partition_point(|&t| t < b).min(onset.len() - 1)])
            .collect();
        let phase_sum = |p: usize| strengths.iter().skip(p).step_by(4).sum::<f64>();
        let best = (1..4).fold(0, |best, p| if phase_sum(p) > phase_sum(best) { p } else { best });
        downbeats = beats.iter().skip(best).step_by(4).copied().collect();
    }

    let rms = dsp::rms(&y);
    let rms_times: Vec<f64> = (0..rms.len()).map(|t| t as f64 * frame_s).collect();
    let raw = energy_sections(&rms_times, &rms);
    let sections = raw
        .iter()
        .enumerate()
        .map(|(i, &(start, end, mean))| {
            let energy_trend = match i.checked_sub(1).map(|p| raw[p].2) {
                Some(prev) if mean > prev * 1.15 => 1,
                Some(prev) if mean < prev * 0.85 => -1,
                _ => 0,
            };
            MusicSection { start, end, energy_mean: (mean * 1e5).round_ties_even() / 1e5, energy_trend }
        })
        .collect();

    Ok(MusicAnalysis {
        path: path.display().to_string(),
        duration_s,
        tempo_bpm,
        beats,
        downbeats,
        sections,
        analyzer: format!("librosa 1.0 port (autovid-music {})", env!("CARGO_PKG_VERSION")),
        waveform: Some(y),
    })
}

fn snap_flagged(items: &mut [EdlItem], beats: &[f64], flexible: &[bool], min_len: f64) -> usize {
    let (mut t, mut moved) = (0.0, 0);
    for (item, &flex) in items.iter_mut().zip(flexible) {
        let end = t + item.span();
        let k = beats.partition_point(|&b| b <= end + 1e-6);
        if flex && k >= 1 && beats[k - 1] - t >= min_len {
            item.source_end = round3(item.source_start + beats[k - 1] - t);
            item.beat_ref = Some(format!("beat {k}"));
            moved += 1;
        }
        t += item.span();
    }
    moved
}

/// Trim each `flexible(item)` item's end back to the last beat before it, so the cut after it
/// lands on the beat. Other items (speech) keep their length; the timeline is the items back to
/// back. Only trims, so no shot grows into footage another shot uses. Returns how many cuts moved.
pub fn snap_cuts(items: &mut [EdlItem], beats: &[f64], flexible: impl Fn(&EdlItem) -> bool, min_len: f64) -> usize {
    let flags: Vec<bool> = items.iter().map(flexible).collect();
    snap_flagged(items, beats, &flags, min_len)
}

const LYRIC_SYSTEM: &str = "You match song lyrics to the shots of a food vlog. You get numbered lyric lines \
and numbered shots. Return JSON {\"matches\": [{\"lyric\": <lyric number>, \"shot\": <shot number>}]} with \
only the pairs whose words clearly fit what the shot shows (a dish, an ingredient, an action, a mood). \
Leave weak fits out; an empty list is fine.";

/// Python `int(v)` on a JSON value: ints, floats (truncated), bools and integer strings.
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// (lyric index, item index) pairs the LLM says fit; only `flexible` items are offered.
/// A failed or malformed reply means no matches, never a failed cut.
pub fn lyric_matches(
    vlm: &dyn AskJson,
    lyrics: &[(f64, f64, String)],
    items: &[EdlItem],
    flexible: impl Fn(&EdlItem) -> bool,
) -> Vec<(usize, usize)> {
    let shots: Vec<usize> = (0..items.len()).filter(|&k| flexible(&items[k])).collect();
    if lyrics.is_empty() || shots.is_empty() {
        return Vec::new();
    }
    let lyric_lines: Vec<String> = lyrics.iter().enumerate().map(|(n, (_, _, text))| format!("{}. {text}", n + 1)).collect();
    let shot_lines: Vec<String> = shots.iter().enumerate().map(|(n, &k)| format!("{}. {}", n + 1, items[k].note)).collect();
    let prompt = format!("Lyrics:\n{}\n\nShots:\n{}", lyric_lines.join("\n"), shot_lines.join("\n"));
    let reply = match vlm.ask_json(LYRIC_SYSTEM, &prompt) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("lyric matching failed ({e}) — song placed by beats only");
            return Vec::new();
        }
    };
    let Some(matches) = reply.get("matches").and_then(Value::as_array) else { return Vec::new() };
    matches
        .iter()
        .filter_map(|m| Some((py_int(m.get("lyric")?)? - 1, py_int(m.get("shot")?)? - 1)))
        .filter(|&(l, s)| (0..lyrics.len() as i64).contains(&l) && (0..shots.len() as i64).contains(&s))
        .map(|(l, s)| (l as usize, shots[s as usize]))
        .collect()
}

/// Pick where in the song the cut starts (a bar line, with the song covering the whole cut), snap
/// the flexible cuts to that start's beats, and return the start. The start that puts the most
/// matched lyric seconds over their shots wins; the earliest wins ties, so no matches means the
/// song's first bar.
pub fn fit_to_song(
    items: &mut [EdlItem],
    song: &MusicAnalysis,
    lyrics: &[(f64, f64, String)],
    matches: &[(usize, usize)],
    flexible: impl Fn(&EdlItem) -> bool,
    min_len: f64,
) -> f64 {
    let flags: Vec<bool> = items.iter().map(flexible).collect();
    let cut_s: f64 = items.iter().map(EdlItem::span).sum();
    let starts = std::iter::once(0.0).chain(song.downbeats.iter().copied().filter(|&d| d > 0.0 && d <= song.duration_s - cut_s));
    let mut best: Option<(f64, f64, Vec<EdlItem>)> = None;
    for off in starts {
        let mut trial = items.to_vec();
        let beats: Vec<f64> = song.beats.iter().filter(|&&b| b >= off).map(|b| b - off).collect();
        snap_flagged(&mut trial, &beats, &flags, min_len);
        let mut t = 0.0;
        let spans: Vec<(f64, f64)> = trial
            .iter()
            .map(|i| {
                let s = (t, t + i.span());
                t = s.1;
                s
            })
            .collect();
        let score: f64 = matches
            .iter()
            .map(|&(l, s)| {
                ((lyrics[l].1 - off).min(spans[s].1) - (lyrics[l].0 - off).max(spans[s].0)).max(0.0)
            })
            .sum();
        if best.as_ref().is_none_or(|b| score > b.0 + 1e-6) {
            best = Some((score, off, trial));
        }
    }
    let (_, off, trial) = best.expect("the song's top is always a candidate start");
    for (item, fitted) in items.iter_mut().zip(trial) {
        item.source_end = fitted.source_end;
        item.beat_ref = fitted.beat_ref;
    }
    off
}

/// Per item: does someone talk in it (a transcript line overlaps its range by at least 0.5 s)?
pub fn spoken_items(conn: &Connection, items: &[EdlItem]) -> Result<Vec<bool>> {
    let mut stmt = conn.prepare(
        "SELECT 1 FROM transcripts WHERE asset_id = ? AND MIN(end_s, ?) - MAX(start_s, ?) >= 0.5 LIMIT 1",
    )?;
    items
        .iter()
        .map(|i| {
            let hit: Option<i64> =
                stmt.query_row(params![i.asset_id, i.source_end, i.source_start], |r| r.get(0)).optional()?;
            Ok(hit.is_some())
        })
        .collect()
}

const HERO_SYSTEM: &str = "You pick where a song's climax should land in a travel vlog: the biggest reveal of the \
place, a wide or aerial shot that shows the whole world they are in. You get numbered shots with their \
position in the vlog. Return JSON {\"shots\": [<shot number>, ...]}, best first, at most 3, each from a \
different part of the vlog.";

/// Item indices of the best "show the world" shots for the song's peak (the LLM picks; no-speech
/// shots only). Python default `n` is 2.
pub fn pick_heroes(vlm: &dyn AskJson, items: &[EdlItem], spoken: &[bool], n: usize) -> Result<Vec<usize>> {
    let (mut t, mut lines, mut cands) = (0.0f64, Vec::new(), Vec::new());
    for (k, i) in items.iter().enumerate() {
        if !spoken[k] {
            cands.push(k);
            lines.push(format!("{}. at {}:{:02} — {}", cands.len(), (t / 60.0).floor() as i64, (t % 60.0) as i64, i.note));
        }
        t += i.span();
    }
    if cands.is_empty() {
        return Err(Error::new("every shot has speech — pick the peak shot with --at"));
    }
    let picked = vlm.ask_json(HERO_SYSTEM, &lines.join("\n")).and_then(|reply| {
        let shots = match reply.get("shots") {
            None => return Ok(Vec::new()),
            Some(Value::Array(a)) => a.clone(),
            Some(other) => return Err(Error::new(format!("'shots' is not a list: {other}"))),
        };
        let mut out = Vec::new();
        for s in &shots {
            let s = py_int(s).ok_or_else(|| Error::new(format!("invalid shot number: {s}")))?;
            if (1..=cands.len() as i64).contains(&s) {
                out.push(cands[(s - 1) as usize]);
            }
        }
        Ok(out)
    });
    let picked = picked.map_err(|e| Error::new(format!("could not pick the peak shot ({e}) — name it with --at")))?;
    let mut picks: Vec<usize> = Vec::new();
    for p in picked {
        if !picks.contains(&p) {
            picks.push(p);
        }
    }
    picks.truncate(n);
    if picks.is_empty() {
        return Err(Error::new("the model picked no peak shot — name it with --at"));
    }
    Ok(picks)
}

fn timeline_starts(items: &[EdlItem]) -> Vec<f64> {
    let mut out = vec![0.0];
    for i in items {
        out.push(out[out.len() - 1] + i.span());
    }
    out
}

/// Lay `song` over a cut so its peak (`peak_s`, snapped to the nearest beat) lands on the start of
/// `items[hero]`. The song comes in on an earlier no-speech shot (as early as the song allows, at
/// least [`MIN_BUILD_S`] before the peak); from the peak on, no-speech shots are trimmed onto its
/// beats. Items get their audio mode: inside the song, speech `duck` and the rest `music`; outside
/// it `clip`. Cuts before the peak shot never move, so the alignment holds. Returns (timeline
/// start, song in-point). Python default `min_len` is 2.0.
pub fn place_song(
    items: &mut [EdlItem],
    spoken: &[bool],
    song: &MusicAnalysis,
    peak_s: f64,
    hero: usize,
    min_len: f64,
) -> (f64, f64) {
    let peak = song
        .beats
        .iter()
        .copied()
        .reduce(|best, b| if (b - peak_s).abs() < (best - peak_s).abs() { b } else { best })
        .unwrap_or(peak_s);

    let st = timeline_starts(items);
    let t_hero = st[hero];
    let earliest = t_hero - peak; // entering earlier would need song time < 0
    let entries: Vec<usize> = (0..hero).filter(|&k| st[k] >= earliest - 1e-6 && t_hero - st[k] >= MIN_BUILD_S).collect();
    let quiet: Vec<usize> = entries.iter().copied().filter(|&k| !spoken[k]).collect();
    let entry = quiet.first().or(entries.first()).map_or(earliest.max(0.0), |&k| st[k]);
    let in_point = peak - (t_hero - entry);
    let song_end = entry + song.duration_s - in_point;

    // shots from the peak that end inside the song follow its beats
    let mut last = hero;
    while last + 1 < items.len() && st[last + 1] + items[last + 1].span() <= song_end {
        last += 1;
    }
    let beats: Vec<f64> = song.beats.iter().filter(|&&b| b >= peak).map(|b| b - peak).collect();
    let quiet_flags: Vec<bool> = spoken[hero..=last].iter().map(|s| !s).collect();
    snap_flagged(&mut items[hero..=last], &beats, &quiet_flags, min_len);

    let st = timeline_starts(items);
    for (k, i) in items.iter_mut().enumerate() {
        let inside = st[k] >= entry - 1e-6 && st[k + 1] <= song_end + 1e-6;
        let overlaps = st[k] < song_end && st[k + 1] > entry;
        i.audio = if inside { if spoken[k] { "duck" } else { "music" } } else if overlaps { "duck" } else { "clip" }.into();
    }
    (round3(entry), round3(in_point))
}
