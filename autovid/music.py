"""Music analysis: measurable timing for music-driven editing.

Extracts what the planner needs from a BGM track — beat timestamps, tempo,
an approximate downbeat grid, an RMS energy envelope, and energy-based
sections — using librosa on an ffmpeg-decoded mono waveform. Editorial labels
(intro/build/climax/outro) are inferred later by the planner from the energy
curve; this module stays measurable.

Downbeats are an approximation assuming 4/4: the bar phase is chosen as the
beat offset whose beats carry the most onset strength. Good enough for
placing emphasis; not a substitute for a dedicated downbeat tracker.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import AutoVidError
from .ffmpeg_io.bins import ffmpeg_path

logger = logging.getLogger(__name__)

SR = 22050
ENERGY_SECTION_MIN_S = 8.0   # shorter energy sections carry no editing value
ENERGY_CHANGE_SENSITIVITY = 0.35  # fraction of median level change that counts


@dataclass(frozen=True)
class MusicSection:
    start: float
    end: float
    energy_mean: float
    energy_trend: int  # -1 falling, 0 flat, +1 rising vs the previous section


@dataclass(frozen=True)
class MusicAnalysis:
    path: str
    duration_s: float
    tempo_bpm: float
    beats: list[float]
    downbeats: list[float]
    sections: list[MusicSection]
    analyzer: str = field(default="librosa")
    # Decoded mono waveform at SR, kept so per-section mood calls slice memory
    # instead of re-decoding the file with a fresh ffmpeg process each time.
    waveform: np.ndarray | None = field(default=None, compare=False, repr=False)


def _decode_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Any audio/video container → mono float32 waveform at SR via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_path(), "-nostdin", "-y", "-v", "error",
            "-i", str(path),
            "-ac", "1", "-ar", str(SR),
            "-f", "wav", str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise AutoVidError(f"audio decode failed: {proc.stderr.strip()[-300:]}")
        import soundfile as sf

        data, sr = sf.read(wav_path, dtype="float32")
        return np.asarray(data, dtype=np.float32), int(sr)
    finally:
        wav_path.unlink(missing_ok=True)


def _energy_sections(
    times: np.ndarray, rms: np.ndarray
) -> list[tuple[float, float, float]]:
    """Split the RMS envelope into sustained-energy sections (start, end, mean).

    Compares the mean level of adjacent ~2–4 s windows; a relative jump of
    ``ENERGY_CHANGE_SENSITIVITY`` × the median level marks a section cut.
    """
    if len(rms) < 8:
        return [(float(times[0]), float(times[-1]), float(np.mean(rms)))]
    win = max(8, len(rms) // 32)
    step = max(1, win // 2)
    levels, centers = [], []
    for i in range(0, len(rms) - win + 1, step):
        levels.append(float(np.mean(rms[i : i + win])))
        centers.append(float(times[i + win // 2]))
    scale = float(np.median(levels)) or 1.0

    cut_times: list[float] = []
    for i in range(1, len(levels)):
        if abs(levels[i] - levels[i - 1]) > ENERGY_CHANGE_SENSITIVITY * scale:
            t = (centers[i - 1] + centers[i]) / 2
            if not cut_times or t - cut_times[-1] > ENERGY_SECTION_MIN_S:
                cut_times.append(t)

    edges = [float(times[0])] + cut_times + [float(times[-1])]
    sections: list[tuple[float, float, float]] = []
    for a, b in zip(edges, edges[1:]):
        mask = (times >= a) & (times < b)
        if not np.any(mask):
            continue
        mean = float(np.mean(rms[mask]))
        if sections and b - a < ENERGY_SECTION_MIN_S:
            # too short to edit against — fold into the previous section
            ps, _, pm = sections[-1]
            sections[-1] = (ps, b, (pm + mean) / 2)
            continue
        sections.append((a, b, mean))
    return sections


def section_audio_b64(
    path: str | Path,
    start: float,
    end: float,
    *,
    max_s: float = 28.0,
    sample_rate: int = 16000,
    waveform: np.ndarray | None = None,
) -> str:
    """[start, end) of an audio file as base64 16 kHz mono int16 PCM.

    Sections longer than ``max_s`` contribute their middle ``max_s`` window
    (the checkpoint cuts audio at 30 s; 28 s leaves transport headroom).
    Feeds the decision layer's audio mood tool.

    ``waveform`` (mono float32 at SR, as carried by :class:`MusicAnalysis`)
    serves the section from memory; without it the span is decoded from the
    file with a fresh ffmpeg process.
    """
    if end - start > max_s:
        mid = (start + end) / 2
        start, end = mid - max_s / 2, mid + max_s / 2
    start = max(start, 0.0)

    if waveform is not None:
        import base64

        seg = np.asarray(waveform[int(start * SR):int(end * SR)], dtype=np.float32)
        if len(seg) == 0:
            raise AutoVidError(f"section audio decoded to zero samples: {path}")
        if sample_rate != SR:
            n_out = max(1, int(round(len(seg) * sample_rate / SR)))
            seg = np.interp(
                np.linspace(0.0, len(seg) - 1.0, n_out), np.arange(len(seg), dtype=np.float64), seg
            )
        pcm = np.clip(seg, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        return base64.b64encode(pcm.tobytes()).decode("ascii")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_path(), "-nostdin", "-y", "-v", "error",
            "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
            "-i", str(path),
            "-ac", "1", "-ar", str(sample_rate),
            "-f", "wav", str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise AutoVidError(f"section audio decode failed: {proc.stderr.strip()[-300:]}")
        import base64

        import soundfile as sf

        data, sr = sf.read(wav_path, dtype="int16")
        if len(data) == 0:
            raise AutoVidError(f"section audio decoded to zero samples: {path}")
        return base64.b64encode(np.asarray(data, dtype=np.int16).tobytes()).decode("ascii")
    finally:
        wav_path.unlink(missing_ok=True)


def analyze_music(path: str | Path) -> MusicAnalysis:
    """Full measurable analysis of a music/BGM file."""
    try:
        import librosa
    except ImportError as e:
        raise AutoVidError(
            f"music analysis needs librosa ({e}); install with: pip install librosa soundfile"
        ) from e

    path = Path(path)
    if not path.exists():
        raise AutoVidError(f"music file missing: {path}")
    y, sr = _decode_mono(path)
    if len(y) < sr:  # <1s of audio
        raise AutoVidError(f"music file too short: {path}")

    duration_s = round(len(y) / sr, 3)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beats = librosa.frames_to_time(beat_frames, sr=sr).round(3).tolist()
    tempo_bpm = round(float(np.atleast_1d(tempo)[0]), 2)

    onset = librosa.onset.onset_strength(y=y, sr=sr)
    onset_times = librosa.times_like(onset, sr=sr)

    # downbeat approximation: 4/4 bar phase with the strongest onsets
    downbeats: list[float] = []
    if len(beats) >= 8:
        beat_strengths = []
        for b in beats:
            idx = int(np.searchsorted(onset_times, b))
            beat_strengths.append(float(onset[max(0, min(idx, len(onset) - 1))]))
        best_phase = max(
            range(4),
            key=lambda phase: sum(
                beat_strengths[i] for i in range(phase, len(beats), 4)
            ),
        )
        downbeats = [round(beats[i], 3) for i in range(best_phase, len(beats), 4)]

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_times = librosa.times_like(rms, sr=sr, hop_length=512)
    raw_sections = _energy_sections(rms_times, rms)

    sections: list[MusicSection] = []
    for i, (start, end, mean) in enumerate(raw_sections):
        if i == 0:
            trend = 0
        else:
            prev = raw_sections[i - 1][2]
            trend = 1 if mean > prev * 1.15 else -1 if mean < prev * 0.85 else 0
        sections.append(MusicSection(start=start, end=end, energy_mean=round(mean, 5),
                                     energy_trend=trend))

    import librosa as _lib

    return MusicAnalysis(
        path=str(path),
        duration_s=duration_s,
        tempo_bpm=tempo_bpm,
        beats=beats,
        downbeats=downbeats,
        sections=sections,
        analyzer=f"librosa {_lib.__version__}",
        waveform=y,
    )


def snap_cuts(items: list, beats: list[float], *, flexible, min_len: float = 2.0) -> int:
    """Trim each ``flexible(item)`` item's end back to the last beat before it, so the cut after it
    lands on the beat. Other items (speech) keep their length; the timeline is the items back to back.
    Only trims, so no shot grows into footage another shot uses. Returns how many cuts moved."""
    import bisect

    t, moved = 0.0, 0
    for item in items:
        end = t + item.source_end - item.source_start
        k = bisect.bisect_right(beats, end + 1e-6) - 1
        if flexible(item) and k >= 0 and beats[k] - t >= min_len:
            item.source_end = round(item.source_start + beats[k] - t, 3)
            item.beat_ref = f"beat {k + 1}"
            moved += 1
        t += item.source_end - item.source_start
    return moved


_LYRIC_SYSTEM = """You match song lyrics to the shots of a food vlog. You get numbered lyric lines \
and numbered shots. Return JSON {"matches": [{"lyric": <lyric number>, "shot": <shot number>}]} with \
only the pairs whose words clearly fit what the shot shows (a dish, an ingredient, an action, a mood). \
Leave weak fits out; an empty list is fine."""


def lyric_matches(vlm, lyrics: list[tuple[float, float, str]], items: list, *, flexible) -> list[tuple[int, int]]:
    """(lyric index, item index) pairs the LLM says fit; only ``flexible`` items are offered.
    A failed or malformed reply means no matches, never a failed cut."""
    shots = [k for k, i in enumerate(items) if flexible(i)]
    if not lyrics or not shots:
        return []
    prompt = ("Lyrics:\n" + "\n".join(f"{n}. {text}" for n, (_, _, text) in enumerate(lyrics, 1))
              + "\n\nShots:\n" + "\n".join(f"{n}. {items[k].note}" for n, k in enumerate(shots, 1)))
    try:
        reply = vlm.ask_json(_LYRIC_SYSTEM, prompt)
    except Exception as e:  # noqa: BLE001 — lyrics are a bonus
        logger.warning("lyric matching failed (%s) — song placed by beats only", e)
        return []
    pairs = []
    for m in (reply.get("matches") or []) if isinstance(reply, dict) else []:
        try:
            lyric, shot = int(m["lyric"]) - 1, int(m["shot"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= lyric < len(lyrics) and 0 <= shot < len(shots):
            pairs.append((lyric, shots[shot]))
    return pairs


def fit_to_song(items: list, song: MusicAnalysis, lyrics: list[tuple[float, float, str]],
                matches: list[tuple[int, int]], *, flexible, min_len: float = 2.0) -> float:
    """Pick where in the song the cut starts (a bar line, with the song covering the whole cut), snap the
    flexible cuts to that start's beats, and return the start. The start that puts the most matched lyric
    seconds over their shots wins; the earliest wins ties, so no matches means the song's first bar."""
    cut_s = sum(i.source_end - i.source_start for i in items)
    starts = [0.0] + [d for d in song.downbeats if 0 < d <= song.duration_s - cut_s]
    best: tuple[float, float, list] | None = None
    for off in starts:
        trial = [i.model_copy() for i in items]
        snap_cuts(trial, [b - off for b in song.beats if b >= off], flexible=flexible, min_len=min_len)
        spans, t = [], 0.0
        for i in trial:
            spans.append((t, t + i.source_end - i.source_start))
            t = spans[-1][1]
        score = sum(max(0.0, min(lyrics[l][1] - off, spans[s][1]) - max(lyrics[l][0] - off, spans[s][0]))
                    for l, s in matches)
        if best is None or score > best[0] + 1e-6:
            best = (score, off, trial)
    _, off, trial = best
    for item, fitted in zip(items, trial):
        item.source_end, item.beat_ref = fitted.source_end, fitted.beat_ref
    return off


def spoken_items(conn, items: list) -> list[bool]:
    """Per item: does someone talk in it (a transcript line overlaps its range by at least 0.5 s)?"""
    return [conn.execute(
        "SELECT 1 FROM transcripts WHERE asset_id = ? AND MIN(end_s, ?) - MAX(start_s, ?) >= 0.5 LIMIT 1",
        (i.asset_id, i.source_end, i.source_start)).fetchone() is not None for i in items]


_HERO_SYSTEM = """You pick where a song's climax should land in a travel vlog: the biggest reveal of the \
place, a wide or aerial shot that shows the whole world they are in. You get numbered shots with their \
position in the vlog. Return JSON {"shots": [<shot number>, ...]}, best first, at most 3, each from a \
different part of the vlog."""


def pick_heroes(vlm, items: list, spoken: list[bool], n: int = 2) -> list[int]:
    """Item indices of the best "show the world" shots for the song's peak (the LLM picks; no-speech shots only)."""
    t, lines, cands = 0.0, [], []
    for k, i in enumerate(items):
        if not spoken[k]:
            cands.append(k)
            lines.append(f"{len(cands)}. at {int(t // 60)}:{int(t % 60):02d} — {i.note}")
        t += i.source_end - i.source_start
    if not cands:
        raise AutoVidError("every shot has speech — pick the peak shot with --at")
    try:
        reply = vlm.ask_json(_HERO_SYSTEM, "\n".join(lines))
        picks = [cands[int(s) - 1] for s in reply.get("shots", []) if 1 <= int(s) <= len(cands)]
    except Exception as e:  # noqa: BLE001
        raise AutoVidError(f"could not pick the peak shot ({e}) — name it with --at") from e
    picks = list(dict.fromkeys(picks))[:n]
    if not picks:
        raise AutoVidError("the model picked no peak shot — name it with --at")
    return picks


MIN_BUILD_S = 20.0   # the song plays at least this long before its peak


def place_song(items: list, spoken: list[bool], song: MusicAnalysis, *, peak_s: float, hero: int,
               min_len: float = 2.0) -> tuple[float, float]:
    """Lay ``song`` over a cut so its peak (``peak_s``, snapped to the nearest beat) lands on the start of
    ``items[hero]``. The song comes in on an earlier no-speech shot (as early as the song allows, at least
    ``MIN_BUILD_S`` before the peak); from the peak on, no-speech shots are trimmed onto its beats. Items get
    their audio mode: inside the song, speech ``duck`` and the rest ``music``; outside it ``clip``.
    Cuts before the peak shot never move, so the alignment holds. Returns (timeline start, song in-point)."""
    peak = min(song.beats, key=lambda b: abs(b - peak_s)) if song.beats else peak_s

    def starts() -> list[float]:
        out, t = [], 0.0
        for i in items:
            out.append(t)
            t += i.source_end - i.source_start
        return out + [t]

    st = starts()
    t_hero = st[hero]
    earliest = t_hero - peak                     # entering earlier would need song time < 0
    entries = [k for k in range(hero) if st[k] >= earliest - 1e-6 and t_hero - st[k] >= MIN_BUILD_S]
    quiet = [k for k in entries if not spoken[k]]
    entry = st[(quiet or entries)[0]] if (quiet or entries) else max(0.0, earliest)
    in_point = peak - (t_hero - entry)
    song_end = entry + song.duration_s - in_point

    last = hero                                   # shots from the peak that end inside the song follow its beats
    while last + 1 < len(items) and st[last + 1] + (items[last + 1].source_end - items[last + 1].source_start) <= song_end:
        last += 1
    quiet_ids = {id(i) for i, s in zip(items, spoken) if not s}
    snap_cuts(items[hero:last + 1], [b - peak for b in song.beats if b >= peak],
              flexible=lambda i: id(i) in quiet_ids, min_len=min_len)

    st = starts()
    for k, i in enumerate(items):
        inside = st[k] >= entry - 1e-6 and st[k + 1] <= song_end + 1e-6
        overlaps = st[k] < song_end and st[k + 1] > entry
        i.audio = ("duck" if spoken[k] else "music") if inside else ("duck" if overlaps else "clip")
    return round(entry, 3), round(in_point, 3)
