"""Render internals: per-EDL cross-process lock."""
from __future__ import annotations

from pathlib import Path

import pytest

from autovid.errors import AutoVidError
from autovid.render import _render_lock


def test_render_lock_excludes_second_holder(tmp_path: Path) -> None:
    lock = tmp_path / "renders" / "edl1" / ".render.lock"
    with _render_lock(lock):
        with pytest.raises(AutoVidError, match="already running"):
            with _render_lock(lock):
                pass  # pragma: no cover — the inner acquire must fail


def test_render_lock_releases_on_exit_and_crash(tmp_path: Path) -> None:
    lock = tmp_path / "renders" / "edl2" / ".render.lock"

    with _render_lock(lock):
        pass
    with _render_lock(lock):  # releasable after a clean exit
        pass

    # releasable after an exception mid-render (the finally must unlock)
    with pytest.raises(RuntimeError):
        with _render_lock(lock):
            raise RuntimeError("killed render")
    with _render_lock(lock):
        pass


def test_fit_filter_crops_close_shapes_and_letterboxes_far_ones():
    from autovid.render import _fit_filter
    # 9:16 drone clip into a 3:4 portrait timeline: fill with a small crop, no black bars
    assert "crop=2880:3840" in _fit_filter(2160, 3840, 2880, 3840)
    # 16:9 landscape into a 3:4 portrait timeline: cropping would cut most of it away, so letterbox
    assert "pad=2880:3840" in _fit_filter(3840, 2160, 2880, 3840)


def test_gain_expr_only_lists_modes_that_change_the_gain():
    from autovid.render import _gain_expr
    spans = [(0.0, 2.0, "music"), (2.0, 5.0, "duck")]
    assert _gain_expr(spans, {"duck": 0.2}) == "if(between(t,2.000,5.000),0.2,1)"
    assert _gain_expr(spans, {"clip": 0.0}) == "1"


def test_music_render_mutes_clip_sound_on_music_items_and_keeps_it_on_clip_items(tmp_path: Path):
    import subprocess

    import numpy as np
    import soundfile as sf

    from autovid.ffmpeg_io.bins import ffmpeg_path
    from autovid.render import _concat_line, _render_with_music

    ff = ffmpeg_path()
    clips = []
    for k in range(2):  # 2 s clips whose own sound is a loud tone
        p = tmp_path / f"c{k}.mp4"
        subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=2",
                        "-f", "lavfi", "-i", "sine=f=440:d=2", "-c:v", "libx264", "-c:a", "aac",
                        "-shortest", str(p)], check=True)
        clips.append(p)
    music = tmp_path / "silence.wav"
    sf.write(music, np.zeros(22050 * 4, dtype=np.float32), 22050)
    concat = tmp_path / "concat.txt"
    concat.write_text("\n".join(_concat_line(p) for p in clips), encoding="utf-8")
    out = tmp_path / "out.mp4"

    _render_with_music(concat, music, clips, out, modes=["music", "clip"])

    wav = tmp_path / "out.wav"
    subprocess.run([ff, "-y", "-v", "error", "-i", str(out), "-ac", "1", "-ar", "8000", str(wav)], check=True)
    audio, sr = sf.read(wav)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
    assert rms(audio[int(0.3 * sr):int(1.7 * sr)]) < 0.01     # "music" item: the clip's tone is muted
    assert rms(audio[int(2.3 * sr):int(3.7 * sr)]) > 0.05     # "clip" item: the clip's tone plays


def test_ducked_music_dips_under_speech_and_comes_back_in_the_pause(tmp_path: Path):
    import subprocess

    import numpy as np
    import soundfile as sf

    from autovid.ffmpeg_io.bins import ffmpeg_path
    from autovid.render import _concat_line, _render_with_music

    ff = ffmpeg_path()
    clips = []
    for k, sound in enumerate(["sine=f=440:r=44100:d=3", "anullsrc=r=44100:cl=mono"]):  # talking, then a pause
        p = tmp_path / f"c{k}.mp4"
        subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=3",
                        "-f", "lavfi", "-i", sound, "-t", "3", "-c:v", "libx264", "-c:a", "aac",
                        "-ac", "1", str(p)], check=True)
        clips.append(p)
    sr = 22050
    music = tmp_path / "song.wav"
    sf.write(music, (0.3 * np.sin(2 * np.pi * 1000 * np.arange(sr * 8) / sr)).astype(np.float32), sr)
    concat = tmp_path / "concat.txt"
    concat.write_text("\n".join(_concat_line(p) for p in clips), encoding="utf-8")
    out = tmp_path / "out.mp4"

    _render_with_music(concat, music, clips, out, modes=["duck", "duck"])

    wav = tmp_path / "out.wav"
    subprocess.run([ff, "-y", "-v", "error", "-i", str(out), "-ac", "1", "-ar", "8000", str(wav)], check=True)
    audio, rate = sf.read(wav)

    def song_level(a: float, b: float) -> float:  # the 1 kHz song's amplitude in [a, b) s
        seg = audio[int(a * rate):int(b * rate)]
        spec = np.abs(np.fft.rfft(seg)) / len(seg)
        return float(spec[int(1000 * len(seg) / rate)])

    assert song_level(4.5, 5.5) > 3 * song_level(1.0, 2.5)   # ducked while talking, full in the pause


def test_grade_vf_applies_each_look_only_during_its_shots():
    from autovid.render import _grade_vf
    vf = _grade_vf("basic", [(0.0, 5.0, "night", 0), (5.0, 9.0, "lush", 1), (9.0, 12.0, None, 1)])
    assert "between(t,0.000,5.000)" in vf and "brightness=0.000" in vf and "gamma=1.344" in vf  # night + too dark
    assert "eq=contrast=1.06" in vf and "enable='between(t,5.000,9.000)'" in vf
    assert "enable='between(t,9.000,12.000)'" in vf                       # no look → overcast default
    assert vf.endswith("unsharp=5:5:0.3")
    assert _grade_vf("off", []) is None


def test_export_project_writes_shots_song_and_timeline(tmp_path: Path):
    import json
    import subprocess

    from autovid import db
    from autovid.config import Settings
    from autovid.edl import EDL, EDLItem
    from autovid.ffmpeg_io.bins import ffmpeg_path
    from autovid.render import export_project

    ff = ffmpeg_path()
    c = db.connect(tmp_path / "m.db")
    items = []
    for n, audio in enumerate([True, False]):    # a talking clip and a silent drone clip
        p = tmp_path / f"v{n}.mp4"
        cmd = [ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=5"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=5", "-c:a", "aac", "-shortest"]
        subprocess.run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)], check=True)
        c.execute("INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s)"
                  " VALUES (?,?,?,?,?,5)", (f"a{n}", f"s{n}", str(p), str(p), p.name))
        seg = c.execute("INSERT INTO segments (asset_id, start_s, end_s) VALUES (?,0,5)", (f"a{n}",)).lastrowid
        items.append(EDLItem(clip_id=seg, asset_id=f"a{n}", source_start=1.0, source_end=3.0,
                             audio="duck" if audio else "music", look="lush" if n else None))
    song = tmp_path / "Song.MP3"
    subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=8", str(song)], check=True)
    board = EDL(name="t", items=items, music_path=str(song), music_start_s=1.5, music_offset_s=4.0)

    project = export_project(c, Settings(data_dir=tmp_path / "data", _env_file=None), board, tmp_path / "proj")

    p = json.loads(project.read_text(encoding="utf-8"))
    assert [s["file"] for s in p["shots"]] == ["shot_000.mp4", "shot_001.mp4"]
    assert all((tmp_path / "proj" / s["file"]).exists() for s in p["shots"])
    assert [s["has_audio"] for s in p["shots"]] == [True, False]
    assert [s["look"] for s in p["shots"]] == [None, "lush"] and abs(p["shots"][0]["seconds"] - 2.0) < 0.1
    assert p["music"] == {"file": "song.mp3", "start": 1.5, "offset": 4.0}
    assert (tmp_path / "proj" / "song.mp3").exists()
