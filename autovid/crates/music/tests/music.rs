//! Port of the Python `tests/test_music.py`: analysis against synthetic audio with known timing,
//! plus the editing helpers (snap, fit, lyrics, heroes, placement).

use std::cell::RefCell;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use autovid_core::config::Settings;
use autovid_core::edl::EdlItem;
use autovid_core::{AskJson, Error, Result};
use autovid_music::*;
use base64::Engine;
use serde_json::{Value, json};

const RATE: usize = 22050;

fn tmp_dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("autovid-music-{}-{}", std::process::id(), rand_suffix()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn rand_suffix() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
}

/// A metronome at `bpm` with optional (start, level) energy changes, written as a float WAV.
fn click_track(path: &Path, bpm: f64, duration_s: f64, energy_profile: &[(f64, f64)]) -> PathBuf {
    let total = (duration_s * RATE as f64) as usize;
    let mut audio = vec![0.0f32; total];
    let beat_len = 60.0 / bpm;
    let n_beats = (duration_s / beat_len) as usize;
    let width = (0.03 * RATE as f64) as usize; // 30 ms click
    for i in 0..n_beats {
        let start = (i as f64 * beat_len * RATE as f64) as usize;
        let mut level = 0.5;
        for &(seg_start, seg_level) in energy_profile {
            if i as f64 * beat_len >= seg_start {
                level = seg_level;
            }
        }
        for k in 0..width.min(total.saturating_sub(start)) {
            audio[start + k] = ((2.0 * PI * 1000.0 * k as f64 / RATE as f64).sin() * level) as f32;
        }
    }
    // fill the level into the gaps too so the RMS envelope follows the profile
    if !energy_profile.is_empty() {
        let mut env = vec![0.02f32; total];
        for &(seg_start, seg_level) in energy_profile {
            for e in &mut env[(seg_start * RATE as f64) as usize..] {
                *e = e.max((seg_level * 0.3) as f32);
            }
        }
        for (k, a) in audio.iter_mut().enumerate() {
            *a += env[k] * (2.0 * PI * 220.0 * k as f64 / RATE as f64).sin() as f32;
        }
    }
    let data: Vec<u8> = audio.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&(RATE as u32).to_le_bytes());
    wav.extend_from_slice(&(RATE as u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&32u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).unwrap();
    path.to_path_buf()
}

fn analyze(path: &Path) -> MusicAnalysis {
    analyze_music(&Settings::default(), path).unwrap()
}

fn mean_gap(v: &[f64]) -> f64 {
    (v[v.len() - 1] - v[0]) / (v.len() - 1) as f64
}

#[test]
fn tempo_and_beats_detected_on_click_track() {
    let out = analyze(&click_track(&tmp_dir().join("click120.wav"), 120.0, 20.0, &[]));
    assert!((out.tempo_bpm - 120.0).abs() <= 3.0, "{}", out.tempo_bpm);
    assert!(out.beats.len() >= 35, "{}", out.beats.len()); // ~40 beats in 20 s at 120 BPM
    assert!((mean_gap(&out.beats) - 0.5).abs() <= 0.05);
    assert!(out.beats.windows(2).all(|w| w[0] <= w[1]));
}

/// Beyond the Python suite: every detected beat sits on a click, at 90/120/140 BPM. The tempo is
/// librosa's, quantised to its lag grid (60·sr/hop/k), so 120 reads 117.45 and 140 reads 143.55.
#[test]
fn click_tracks_beats_land_on_the_clicks() {
    let dir = tmp_dir();
    for bpm in [90.0, 120.0, 140.0] {
        let out = analyze(&click_track(&dir.join(format!("c{bpm}.wav")), bpm, 30.0, &[]));
        assert!((out.tempo_bpm - bpm).abs() <= 4.0, "{bpm}: {}", out.tempo_bpm);
        let period = 60.0 / bpm;
        let near = out
            .beats
            .iter()
            .filter(|&&b| {
                let off = b % period;
                off.min(period - off) <= 0.05
            })
            .count();
        assert!(near as f64 >= 0.9 * out.beats.len() as f64, "{bpm}: {near}/{}", out.beats.len());
        assert!(out.beats.len() as f64 >= 0.8 * 30.0 / period, "{bpm}: {} beats", out.beats.len());
    }
}

#[test]
fn downbeats_approximate_bar_grid() {
    let out = analyze(&click_track(&tmp_dir().join("click90.wav"), 90.0, 24.0, &[]));
    assert!(out.downbeats.len() >= 5);
    // ~4 beats per bar at 90 BPM → ~2.67 s per bar
    assert!((mean_gap(&out.downbeats) - 4.0 * 60.0 / 90.0).abs() <= 0.3);
}

#[test]
fn energy_sections_detect_level_change() {
    let out = analyze(&click_track(&tmp_dir().join("dynamics.wav"), 120.0, 30.0, &[(0.0, 0.2), (15.0, 1.0)]));
    assert!(out.sections.len() >= 2);
    // some section boundary lands near the 15 s dynamics change
    let starts: Vec<f64> = out.sections[1..].iter().map(|s| s.start).collect();
    assert!(starts.iter().any(|s| (s - 15.0).abs() < 3.0), "{starts:?}");
    // the louder later section carries more energy
    assert!(out.sections[out.sections.len() - 1].energy_mean > out.sections[0].energy_mean);
    assert_eq!(out.sections[1].energy_trend, 1);
}

#[test]
fn analyze_missing_file_raises() {
    let err = analyze_music(&Settings::default(), &tmp_dir().join("nope.mp3")).unwrap_err();
    assert!(err.to_string().contains("missing"), "{err}");
}

#[test]
fn analyze_reports_analyzer_and_duration() {
    let out = analyze(&click_track(&tmp_dir().join("short.wav"), 120.0, 12.0, &[]));
    assert!(out.analyzer.contains("librosa"));
    assert!((out.duration_s - 12.0).abs() <= 0.2);
    assert!(Path::new(&out.path).exists());
}

#[test]
fn section_audio_from_memory_and_from_file_agree_in_length() {
    let path = click_track(&tmp_dir().join("sec.wav"), 120.0, 12.0, &[]);
    let s = Settings::default();
    let out = analyze(&path);
    let b64 = |w: Option<&[f32]>| section_audio_b64(&s, &path, 2.0, 4.0, 28.0, 16000, w).unwrap();
    let mem = base64::engine::general_purpose::STANDARD.decode(b64(out.waveform.as_deref())).unwrap();
    let file = base64::engine::general_purpose::STANDARD.decode(b64(None)).unwrap();
    assert_eq!(mem.len(), 2 * 32000); // 2 s of 16 kHz int16
    assert!((file.len() as i64 - mem.len() as i64).abs() <= 64, "{}", file.len());
    // a section longer than max_s contributes its middle window
    let long = section_audio_b64(&s, &path, 0.0, 12.0, 4.0, 22050, out.waveform.as_deref()).unwrap();
    assert_eq!(base64::engine::general_purpose::STANDARD.decode(long).unwrap().len(), 2 * 4 * 22050);
    assert!(section_audio_b64(&s, &path, 50.0, 60.0, 28.0, 16000, out.waveform.as_deref()).is_err());
}

#[test]
fn energy_sections_fold_short_sections_and_handle_tiny_input() {
    assert_eq!(energy_sections(&[0.0, 1.0], &[0.2, 0.4]), vec![(0.0, 1.0, 0.300_000_000_000_000_04)]);
    // 40 s flat then 40 s loud at 10 frames/s: one cut near 40 s
    let times: Vec<f64> = (0..800).map(|i| f64::from(i) / 10.0).collect();
    let rms: Vec<f64> = (0..800).map(|i| if i < 400 { 0.1 } else { 0.5 }).collect();
    let secs = energy_sections(&times, &rms);
    assert_eq!(secs.len(), 2, "{secs:?}");
    assert!((secs[1].0 - 40.0).abs() < 2.0);
}

fn item(clip_id: i64, start: f64, end: f64, audio: &str) -> EdlItem {
    let mut i = EdlItem::new(clip_id, "a", start, end);
    i.audio = audio.into();
    i
}

#[test]
fn snap_cuts_trims_flexible_items_onto_beats_and_leaves_speech() {
    let beats: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.5).collect();
    let mut items = vec![item(1, 10.0, 13.2, "duck"), item(2, 20.0, 23.4, "music"), item(3, 30.0, 32.2, "music")];
    let moved = snap_cuts(&mut items, &beats, |i| i.audio == "music", 2.0);
    assert_eq!((items[0].source_start, items[0].source_end), (10.0, 13.2)); // speech never moves
    assert!((items[1].source_end - 23.3).abs() < 1e-9); // timeline 3.2–6.6 → ends on the beat at 6.5
    assert_eq!(items[1].beat_ref.as_deref(), Some("beat 14"));
    // 6.5–8.7: the last beat (8.5) would leave it 2.0 s, which is still allowed
    assert!((items[2].source_end - 32.0).abs() < 1e-9);
    assert_eq!(moved, 2);
}

fn food(n: i64) -> Vec<EdlItem> {
    (0..n)
        .map(|k| {
            let mut i = item(k, 10.0 * k as f64, 10.0 * k as f64 + 4.0, "music");
            i.note = format!("[food] dish {k}");
            i
        })
        .collect()
}

fn song(duration_s: f64, n_beats: usize, n_bars: usize) -> MusicAnalysis {
    MusicAnalysis {
        path: "s".into(),
        duration_s,
        tempo_bpm: 120.0,
        beats: (0..n_beats).map(|i| i as f64 * 0.5).collect(),
        downbeats: (0..n_bars).map(|i| i as f64 * 2.0).collect(),
        ..Default::default()
    }
}

#[test]
fn fit_to_song_starts_the_song_where_a_matched_lyric_lands_on_its_shot() {
    let s = song(60.0, 120, 30);
    let mut items = food(3); // timeline 0–4, 4–8, 8–12
    let lyrics = vec![(1.0, 2.0, "la la".to_string()), (22.0, 24.0, "pancakes in the morning".to_string())];
    let off = fit_to_song(&mut items, &s, &lyrics, &[(1, 1)], |_| true, 2.0);
    assert_eq!(off, 16.0); // earliest bar that puts 22–24 s of the song inside shot 2 (4–8 s)
    // no matches: the song starts at its top
    assert_eq!(fit_to_song(&mut food(3), &s, &lyrics, &[], |_| true, 2.0), 0.0);
}

struct Fake<F: Fn(&str) -> Result<Value>> {
    reply: F,
    prompt: RefCell<String>,
}

impl<F: Fn(&str) -> Result<Value>> AskJson for Fake<F> {
    fn ask_json(&self, _system: &str, prompt: &str) -> Result<Value> {
        *self.prompt.borrow_mut() = prompt.to_string();
        (self.reply)(prompt)
    }
}

fn fake<F: Fn(&str) -> Result<Value>>(reply: F) -> Fake<F> {
    Fake { reply, prompt: RefCell::new(String::new()) }
}

#[test]
fn lyric_matches_keeps_valid_pairs_and_maps_shots_back_to_items() {
    let llm = fake(|_| Ok(json!({"matches": [{"lyric": 1, "shot": 2}, {"lyric": 9, "shot": 1}, {"shot": 1}, "junk"]})));
    let mut speech = item(9, 0.0, 3.0, "duck");
    speech.note = "hi".into();
    let f = food(2);
    let items = vec![f[0].clone(), speech, f[1].clone()]; // food, speech, food
    let pairs = lyric_matches(&llm, &[(0.0, 1.0, "syrup".into())], &items, |i| i.audio == "music");
    assert_eq!(pairs, vec![(0, 2)]); // shot 2 of the food-only list is item 2; out-of-range/junk dropped
    assert!(!llm.prompt.borrow().contains("hi")); // speech is never offered

    let down = fake(|_| Err(Error::new("offline")));
    assert_eq!(lyric_matches(&down, &[(0.0, 1.0, "x".into())], &items, |_| true), vec![]);
}

#[test]
fn pick_heroes_offers_quiet_shots_and_dedupes() {
    let mut items = food(3);
    items[0].note = "talk".into();
    let llm = fake(|_| Ok(json!({"shots": [2, "2", 1, 7]})));
    assert_eq!(pick_heroes(&llm, &items, &[true, false, false], 2).unwrap(), vec![2, 1]);
    assert!(llm.prompt.borrow().starts_with("1. at 0:04 — [food] dish 1\n2. at 0:08"));
    assert!(pick_heroes(&llm, &items, &[true, true, true], 2).unwrap_err().to_string().contains("every shot"));
    let none = fake(|_| Ok(json!({"shots": []})));
    assert!(pick_heroes(&none, &items, &[false; 3], 2).unwrap_err().to_string().contains("picked no peak"));
    let bad = fake(|_| Ok(json!({"shots": ["x"]})));
    assert!(pick_heroes(&bad, &items, &[false; 3], 2).unwrap_err().to_string().contains("could not pick"));
}

#[test]
fn place_song_lands_the_peak_on_the_hero_shot_and_cuts_after_it_on_beats() {
    let it = |k: i64, len: f64, note: &str| {
        let mut i = EdlItem::new(k, "a", 100.0 * k as f64, 100.0 * k as f64 + len);
        i.note = note.into();
        i
    };
    // talk 0–30, ride 30–50, talk 50–80, drone (hero) 80–90.3, drone 90.3–99.9, talk 99.9–120
    let mut items =
        vec![it(0, 30.0, "talk"), it(1, 20.0, "ride"), it(2, 30.0, "talk"), it(3, 10.3, "drone"), it(4, 9.6, "drone 2"), it(5, 20.1, "talk")];
    let spoken = [true, false, true, false, false, true];
    let (start, in_point) = place_song(&mut items, &spoken, &song(160.0, 320, 80), 111.9, 3, 2.0);

    assert_eq!(start, 30.0); // comes in on the ride (first quiet cut it can reach)
    assert_eq!(in_point, 62.0); // peak 112.0 (nearest beat) - 50 s of build
    assert_eq!(items[0].audio, "clip"); // before the song: the footage's own sound
    let modes: Vec<&str> = items[1..].iter().map(|i| i.audio.as_str()).collect();
    assert_eq!(modes, ["music", "duck", "music", "music", "duck"]);
    assert!((items[3].span() - 10.0).abs() < 1e-9); // hero trimmed onto the beat after the peak
    assert_eq!(items[2].source_end, 230.0); // cuts before the peak never move
}

#[test]
fn spoken_items_needs_half_a_second_of_overlap() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE transcripts (asset_id TEXT, start_s REAL, end_s REAL, text TEXT);
         INSERT INTO transcripts VALUES ('a', 10.0, 12.0, 'hi'), ('b', 0.0, 100.0, 'other asset');",
    )
    .unwrap();
    let items = [item(1, 11.0, 15.0, "music"), item(2, 11.7, 15.0, "music"), item(3, 20.0, 25.0, "music")];
    assert_eq!(spoken_items(&conn, &items).unwrap(), vec![true, false, false]);
}
