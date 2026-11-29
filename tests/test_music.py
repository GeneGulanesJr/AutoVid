"""Music analysis tests against synthetic audio with known timing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autovid.music import analyze_music

SR = 22050


def _click_track(path: Path, *, bpm: float, duration_s: float,
                 energy_profile: list[tuple[float, float]] | None = None) -> Path:
    """A metronome at ``bpm`` with optional (start, level) energy changes."""
    total = int(duration_s * SR)
    t = np.arange(total) / SR
    audio = np.zeros(total, dtype=np.float32)
    beat_len = 60.0 / bpm
    n_beats = int(duration_s / beat_len)
    for i in range(n_beats):
        start = int(i * beat_len * SR)
        width = int(0.03 * SR)  # 30 ms click
        level = 0.5
        if energy_profile:
            elapsed = i * beat_len
            for seg_start, seg_level in energy_profile:
                if elapsed >= seg_start:
                    level = seg_level
        audio[start : start + width] = (np.sin(
            2 * np.pi * 1000 * t[:width]) * level).astype(np.float32)
    # fill the level into the gaps too so the RMS envelope follows the profile
    if energy_profile:
        env = np.full(total, 0.02, dtype=np.float32)
        for seg_start, seg_level in energy_profile:
            env[int(seg_start * SR):] = np.maximum(env[int(seg_start * SR):], seg_level * 0.3)
        audio = audio + env * np.sin(2 * np.pi * 220 * t)
    sf.write(path, audio, SR, subtype="FLOAT")
    return path


def test_tempo_and_beats_detected_on_click_track(tmp_path: Path) -> None:
    clip = _click_track(tmp_path / "click120.wav", bpm=120, duration_s=20.0)
    out = analyze_music(clip)

    assert out.tempo_bpm == pytest.approx(120, abs=3)
    assert len(out.beats) >= 35  # ~40 beats in 20 s at 120 BPM
    gaps = np.diff(out.beats)
    assert np.mean(gaps) == pytest.approx(0.5, abs=0.05)
    # beats stay in mono direction
    assert out.beats == sorted(out.beats)


def test_downbeats_approximate_bar_grid(tmp_path: Path) -> None:
    clip = _click_track(tmp_path / "click90.wav", bpm=90, duration_s=24.0)
    out = analyze_music(clip)
    assert len(out.downbeats) >= 5
    gaps = np.diff(out.downbeats)
    # ~4 beats per bar at 90 BPM → ~2.67 s per bar
    assert np.mean(gaps) == pytest.approx(4 * 60 / 90, abs=0.3)


def test_energy_sections_detect_level_change(tmp_path: Path) -> None:
    clip = _click_track(tmp_path / "dynamics.wav", bpm=120, duration_s=30.0,
                        energy_profile=[(0.0, 0.2), (15.0, 1.0)])
    out = analyze_music(clip)
    assert len(out.sections) >= 2
    # some section boundary lands near the 15 s dynamics change
    starts = [s.start for s in out.sections[1:]]
    assert any(abs(s - 15.0) < 3.0 for s in starts), starts
    # the louder later section carries more energy
    assert out.sections[-1].energy_mean > out.sections[0].energy_mean


def test_analyze_missing_file_raises(tmp_path: Path) -> None:
    from autovid.errors import AutoVidError

    with pytest.raises(AutoVidError, match="missing"):
        analyze_music(tmp_path / "nope.mp3")


def test_analyze_reports_analyzer_and_duration(tmp_path: Path) -> None:
    clip = _click_track(tmp_path / "short.wav", bpm=120, duration_s=12.0)
    out = analyze_music(clip)
    assert "librosa" in out.analyzer
    assert out.duration_s == pytest.approx(12.0, abs=0.2)
    assert Path(out.path).exists()


def test_snap_cuts_trims_flexible_items_onto_beats_and_leaves_speech() -> None:
    from autovid.edl import EDLItem
    from autovid.music import snap_cuts

    beats = [i * 0.5 for i in range(40)]
    speech = EDLItem(clip_id=1, asset_id="a", source_start=10.0, source_end=13.2, audio="duck")
    food = EDLItem(clip_id=2, asset_id="a", source_start=20.0, source_end=23.4, audio="music")
    short = EDLItem(clip_id=3, asset_id="a", source_start=30.0, source_end=32.2, audio="music")
    moved = snap_cuts([speech, food, short], beats, flexible=lambda i: i.audio == "music", min_len=2.0)

    assert (speech.source_start, speech.source_end) == (10.0, 13.2)   # speech never moves
    assert food.source_end == pytest.approx(23.3)    # timeline 3.2–6.6 → ends on the beat at 6.5
    assert food.beat_ref == "beat 14"
    # 6.5–8.7: the last beat (8.5) would leave it 2.0 s, which is still allowed
    assert short.source_end == pytest.approx(32.0)
    assert moved == 2


def _food(n: int, length: float = 4.0):
    from autovid.edl import EDLItem
    return [EDLItem(clip_id=k, asset_id="a", source_start=10.0 * k, source_end=10.0 * k + length,
                    audio="music", note=f"[food] dish {k}") for k in range(n)]


def test_fit_to_song_starts_the_song_where_a_matched_lyric_lands_on_its_shot() -> None:
    from autovid.music import MusicAnalysis, fit_to_song

    song = MusicAnalysis(path="s", duration_s=60.0, tempo_bpm=120.0, beats=[i * 0.5 for i in range(120)],
                         downbeats=[i * 2.0 for i in range(30)], sections=[])
    items = _food(3)                                   # timeline 0–4, 4–8, 8–12
    lyrics = [(1.0, 2.0, "la la"), (22.0, 24.0, "pancakes in the morning")]
    off = fit_to_song(items, song, lyrics, [(1, 1)], flexible=lambda i: True)
    assert off == 16.0          # earliest bar that puts 22–24 s of the song inside shot 2 (4–8 s)
    # no matches: the song starts at its top
    assert fit_to_song(_food(3), song, lyrics, [], flexible=lambda i: True) == 0.0


def test_lyric_matches_keeps_valid_pairs_and_maps_shots_back_to_items() -> None:
    from autovid.edl import EDLItem
    from autovid.music import lyric_matches

    class LLM:
        def ask_json(self, system, prompt):
            self.prompt = prompt
            return {"matches": [{"lyric": 1, "shot": 2}, {"lyric": 9, "shot": 1}, {"shot": 1}, "junk"]}

    speech = EDLItem(clip_id=9, asset_id="a", source_start=0, source_end=3, audio="duck", note="hi")
    items = [_food(1)[0], speech, *_food(2)[1:]]       # food, speech, food
    llm = LLM()
    pairs = lyric_matches(llm, [(0.0, 1.0, "syrup")], items, flexible=lambda i: i.audio == "music")
    assert pairs == [(0, 2)]          # shot 2 of the food-only list is item 2; out-of-range/junk dropped
    assert "hi" not in llm.prompt     # speech is never offered

    class Down:
        def ask_json(self, system, prompt):
            raise RuntimeError("offline")

    assert lyric_matches(Down(), [(0.0, 1.0, "x")], items, flexible=lambda i: True) == []


def test_place_song_lands_the_peak_on_the_hero_shot_and_cuts_after_it_on_beats() -> None:
    from autovid.edl import EDLItem
    from autovid.music import MusicAnalysis, place_song

    def item(k, length, note):
        return EDLItem(clip_id=k, asset_id="a", source_start=100.0 * k, source_end=100.0 * k + length, note=note)

    # talk 0–30, ride 30–50, talk 50–80, drone (hero) 80–90.3, drone 90.3–99.9, talk 99.9–120
    items = [item(0, 30, "talk"), item(1, 20, "ride"), item(2, 30, "talk"), item(3, 10.3, "drone"),
             item(4, 9.6, "drone 2"), item(5, 20.1, "talk")]
    spoken = [True, False, True, False, False, True]
    song = MusicAnalysis(path="s", duration_s=160.0, tempo_bpm=120.0, beats=[i * 0.5 for i in range(320)],
                         downbeats=[i * 2.0 for i in range(80)], sections=[])
    start, in_point = place_song(items, spoken, song, peak_s=111.9, hero=3)

    assert start == 30.0                    # comes in on the ride (first quiet cut it can reach)
    assert in_point == 62.0                 # peak 112.0 (nearest beat) - 50 s of build
    assert items[0].audio == "clip"         # before the song: the footage's own sound
    assert [i.audio for i in items[1:]] == ["music", "duck", "music", "music", "duck"]
    assert items[3].source_end - items[3].source_start == 10.0   # hero trimmed onto the beat after the peak
    assert items[2].source_end == 230.0     # cuts before the peak never move
