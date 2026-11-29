"""Rough-cut preview rendering: an EDL → one MP4 via the concat demuxer.

All clips come from :mod:`autovid.ffmpeg_io.clips` (same libx264/aac
parameters), so a lossless concat copy is safe and fast. Transitions marked
``fade`` become fade-to/from-black on the affected clip (re-encode of that
clip only). The render never touches originals; output lands in
``catalog/renders/<edl_id>/``. A byte-range lock file makes concurrent
renders of the same EDL (e.g. CLI and web) fail fast instead of corrupting
each other's staged clips.
"""
from __future__ import annotations

import contextlib
import logging
import subprocess
from pathlib import Path
from typing import Any, Iterator

from .config import Settings
from .edl import EDL
from .errors import AutoVidError
from .ffmpeg_io.bins import ffmpeg_path
from .organize import slugify

logger = logging.getLogger(__name__)

try:
    import msvcrt  # windows
except ImportError:  # posix
    msvcrt = None  # type: ignore[assignment]
try:
    import fcntl  # posix
except ImportError:  # windows
    fcntl = None  # type: ignore[assignment]


@contextlib.contextmanager
def _render_lock(lock_file: Path) -> Iterator[None]:
    """One render per EDL dir across processes.

    A byte-range lock (msvcrt on Windows, flock on POSIX) is released by the
    OS when the owning process dies — a killed render can never wedge future
    ones, which is why this is not a mkdir/pidfile lock.
    """
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, "a+") as fh:
        try:
            if msvcrt is not None:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            elif fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise AutoVidError(
                f"another render of this EDL is already running "
                f"(lock: {lock_file.name})"
            ) from e
        try:
            yield
        finally:
            if msvcrt is not None:
                with contextlib.suppress(OSError):
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            elif fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _concat_line(path: Path) -> str:
    """One concat-demuxer ``file`` directive, safe for ``'`` in the path."""
    return "file '{}'".format(path.as_posix().replace("'", "'\\''"))


def _fade_clip(src: Path, dst: Path, *, fade_in: bool, fade_out: bool) -> Path:
    """Re-encode one clip with fade-to/from-black (0.4 s) at its edges."""
    from .ffmpeg_io.probe import probe

    duration = max(probe(src).duration_s, 0.2)
    fade_len = min(0.4, duration / 3)
    vf = []
    if fade_in:
        vf.append(f"fade=t=in:st=0:d={fade_len:.3f}")
    if fade_out:
        vf.append(f"fade=t=out:st={max(duration - fade_len, 0):.3f}:d={fade_len:.3f}")
    cmd = [
        ffmpeg_path(), "-nostdin", "-y", "-v", "error", "-i", str(src),
        "-vf", ",".join(vf),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "4",
        "-c:a", "copy", str(dst),  # fade is video-only; clips are already AAC
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not dst.exists():
        raise AutoVidError(f"fade render failed: {proc.stderr.strip()[-300:]}")
    return dst


def _fit_filter(src_w: int, src_h: int, w: int, h: int) -> str:
    """Fill the frame with a small crop when the shapes are close (9:16 into 3:4); letterbox when they are not
    (landscape into portrait), since cropping that would cut away most of the picture."""
    ratio = (src_w / src_h) / (w / h)
    if 1 / 1.4 <= ratio <= 1.4:
        return f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    return f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"


def _conform(src: Path, dst: Path, ref, info) -> Path:
    """Re-encode ``src`` (probed as ``info``) to ``ref``'s frame size and frame rate, with an audio track."""
    w, h = ref.width, ref.height
    has_audio = info.has_audio
    cmd = [ffmpeg_path(), "-y", "-v", "error", "-i", str(src)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-vf", f"{_fit_filter(info.width, info.height, w, h)},setsar=1,fps={ref.fps:.6f}",
            "-map", "0:v", "-map", "0:a" if has_audio else "1:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "4", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2"]
    if not has_audio:
        cmd += ["-shortest"]
    proc = subprocess.run(cmd + [str(dst)], capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not dst.exists():
        raise AutoVidError(f"conform failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
    return dst


def _materialize(conn, settings: Settings, board: EDL) -> list[tuple[Any, Path]]:
    """(item, video file) pairs, extracting whatever the items need.

    - A segment's pre-extracted clip is reused only when the item covers the
      whole scene span (the classic storyboard case).
    - Music-driven items trim sub-spans of a scene, so each such item gets an
      accurate per-item clip cut from the source (staged in the render dir —
      reproducible, never written back over the scene clip). Staged clips are
      named by provenance ``(segment, start, end)``, so re-renders reuse them
      instead of re-extracting the whole timeline after a one-item edit.
    """
    from .edl import EDLItem
    from .ffmpeg_io.clips import extract_clip
    from .ffmpeg_io.probe import probe

    pairs: list[tuple[EDLItem, Path]] = []
    for i, item in enumerate(board.items):
        row = conn.execute(
            """SELECT s.clip_path, s.start_s, s.end_s, s.asset_id,
                      a.path AS source_path
               FROM segments s JOIN assets a ON a.id = s.asset_id
               WHERE s.id = ?""",
            (item.clip_id,),
        ).fetchone()
        if row is None:
            raise AutoVidError(f"EDL item references unknown segment {item.clip_id}")

        item_span = item.source_end - item.source_start
        clip_path = Path(row["clip_path"]) if row["clip_path"] else None
        if (
            clip_path is not None
            and clip_path.exists()
            and item.source_start == row["start_s"]
            and abs(probe(clip_path).duration_s - item_span) < 0.25
        ):
            pairs.append((item, clip_path))
            continue

        source = Path(row["source_path"])
        if not source.exists():
            raise AutoVidError(f"source file missing for segment {item.clip_id}: {source}")
        staged = (
            settings.data_dir / "renders" / board.id
            / f"item_{item.clip_id}_{item.source_start:.3f}-{item.source_end:.3f}.mp4"
        )
        if staged.exists():
            try:
                if abs(probe(staged).duration_s - item_span) < 0.25:
                    pairs.append((item, staged))
                    continue
            except Exception:  # noqa: BLE001 — partial/corrupt staged clip
                pass  # fall through: re-extract over it (a killed render must
                # never poison every future render of this EDL)
        # .part.mp4, not .part: ffmpeg picks its muxer from the extension
        tmp = staged.with_name(staged.stem + ".part.mp4")
        extract_clip(source, tmp, start_s=item.source_start, end_s=item.source_end)
        tmp.replace(staged)
        pairs.append((item, staged))
    return pairs


def export_project(conn, settings: Settings, board: EDL, out_dir: Path) -> Path:
    """Write an engine project folder (AutoVid-Engine / fframes): one clip per shot, the song, and
    ``project.json`` (order, length, audio mode, colour look, where the song comes in).

    Shot clips come from the same extraction as a render and are hard-linked when they can be (no
    copy of the footage). Returns the project.json path.
    shortcut: fade transitions are not exported yet; the engine cuts straight.
    """
    import json
    import os
    import shutil

    from .ffmpeg_io.probe import probe

    def place(src: Path, dst: Path) -> None:
        dst.unlink(missing_ok=True)
        try:
            os.link(src, dst)
        except OSError:  # another drive, or a filesystem without hard links
            shutil.copy2(src, dst)

    out_dir.mkdir(parents=True, exist_ok=True)
    shots = []
    for n, (item, path) in enumerate(_materialize(conn, settings, board)):
        name = f"shot_{n:03d}.mp4"
        place(path, out_dir / name)
        info = probe(path)
        shots.append({"file": name, "seconds": round(info.duration_s, 3), "audio": item.audio,
                      "has_audio": info.has_audio, "look": item.look, "exposure": item.exposure,
                      "note": item.note})
    music = None
    if board.music_path:
        song = Path(board.music_path)
        name = "song" + song.suffix.lower()
        place(song, out_dir / name)
        music = {"file": name, "start": board.music_start_s, "offset": board.music_offset_s}
    project = out_dir / "project.json"
    project.write_text(json.dumps({"name": board.name, "edl_id": board.id, "shots": shots, "music": music},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
    return project


def render_edl(conn, settings: Settings, board: EDL) -> Path:
    """Render the rough-cut preview; returns the output path.

    With ``board.music_path`` set (music-driven editing), the music is muxed
    over the stitched video: video length always wins, the audio is padded if
    short and faded out over the last 2 s.

    The EDL is validated first (unknown segments, bad ranges, timeline
    overlaps, mixed resolutions) — rendering an invalid cut wastes minutes of
    ffmpeg only to produce a broken file.
    """
    from .edl import validate_edl

    # ffmpeg resolves concat-list entries against the list's folder, so a relative --data-dir breaks.
    settings = settings.model_copy(update={"data_dir": settings.data_dir.resolve()})
    validation = validate_edl(conn, board)
    if not validation.ok:
        details = "; ".join(e.message for e in validation.errors)
        raise AutoVidError(f"EDL failed validation: {details}")

    out_dir = settings.data_dir / "renders" / board.id
    with _render_lock(out_dir / ".render.lock"):
        return _render_unlocked(conn, settings, board, out_dir)


def _render_unlocked(conn, settings: Settings, board: EDL, out_dir: Path) -> Path:
    """The render itself; caller holds the per-EDL lock."""
    from .ffmpeg_io.probe import probe

    pairs = _materialize(conn, settings, board)
    if not pairs:
        raise AutoVidError("EDL has no items")

    out_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    concat_file = out_dir / "concat.txt"
    concat_out = out_dir / "_video_only.mp4"
    # The name is client- and LLM-settable free text — slugify it so it can
    # never escape out_dir or carry Windows-illegal characters. The EDL keeps
    # its display name; only the file on disk is sanitized.
    out_path = out_dir / f"{slugify(board.name)}.mp4"
    try:
        for i, (item, path) in enumerate(pairs):
            fade_in = item.transition_in == "fade"
            fade_out = item.transition_out == "fade"
            if fade_in or fade_out:
                staged.append(_fade_clip(
                    path, out_dir / f"faded_{i:04d}.mp4",
                    fade_in=fade_in, fade_out=fade_out,
                ))
            else:
                staged.append(path)

        # Stream-copy concat needs identical streams. Clips from different cameras (size, frame rate,
        # no audio track) otherwise leave timestamp gaps, so conform them all to the majority format.
        infos = [probe(p) for p in staged]
        if len({(i.width, i.height, round(i.fps, 2), i.has_audio) for i in infos}) > 1:
            # the format most clips (by length) already have, so the majority is not letterboxed
            weight: dict[tuple, float] = {}
            for i in infos:
                weight[(i.width, i.height, round(i.fps, 2))] = weight.get((i.width, i.height, round(i.fps, 2)), 0) + i.duration_s
            ref = next(i for i in infos if (i.width, i.height, round(i.fps, 2)) == max(weight, key=weight.get))
            staged = [_conform(p, out_dir / f"conformed_{k:04d}.mp4", ref, i)
                      for k, (p, i) in enumerate(zip(staged, infos))]

        concat_file.write_text(
            "\n".join(_concat_line(p) for p in staged), encoding="utf-8"
        )
        spans, t = [], 0.0
        for (item, _), info in zip(pairs, infos):
            spans.append((t, t + info.duration_s, item.look, item.exposure))
            t += info.duration_s
        vf = _grade_vf(settings.grade, spans)
        if board.music_path:
            # Single pass: the concat demuxer feeds the muxer directly, so the
            # stitched video is never written to disk just to be re-read.
            # to a temp name, renamed when done: a half-written mp4 (no index yet) must never sit at
            # the final name looking finished
            _render_with_music(concat_file, Path(board.music_path), staged, concat_out,
                               modes=[item.audio for item, _ in pairs], offset_s=board.music_offset_s,
                               start_s=board.music_start_s, vf=vf)
            concat_out.replace(out_path)
        else:
            cmd = [
                ffmpeg_path(), "-nostdin", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_file),
                *_video_args(vf), "-af", MASTER, "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(concat_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if proc.returncode != 0 or not concat_out.exists():
                raise AutoVidError(
                    f"render failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}"
                )
            concat_out.replace(out_path)
        if not out_path.exists():
            raise AutoVidError("render produced no output")
        return out_path
    finally:
        # faded intermediates and staged clips no longer referenced by this
        # render are reproducible from the EDL; referenced item clips stay so
        # the next re-render skips their extraction
        # by pattern, not via ``staged``: conforming replaces that list, which used to leak the faded clips
        for p in [*out_dir.glob("faded_*.mp4"), *out_dir.glob("conformed_*.mp4")]:
            p.unlink(missing_ok=True)
        keep = {p.resolve() for _, p in pairs}
        for p in out_dir.glob("item_*.mp4"):
            if p.resolve() not in keep:
                p.unlink(missing_ok=True)  # includes *.part.mp4 leftovers
        concat_file.unlink(missing_ok=True)
        concat_out.unlink(missing_ok=True)


# Song ducking under speech: ~-12 dB while talking, back to full ~0.8 s into a pause.
# shortcut: tuned on synthetic tones, not real footage; raise threshold if loud ambience keeps the song down
DUCK = "threshold=0.01:ratio=12:attack=30:release=800"
# The usual BGM chain (EQ → compression → limiter): drop sub rumble, lift the kick/bass for punch, carve
# the 2.5 kHz voice range so speech sits on top, glue gently, catch peaks.
MUSIC_POLISH = ("highpass=f=30,equalizer=f=90:t=q:w=1:g=3,equalizer=f=2500:t=q:w=1.5:g=-3,"
                "acompressor=threshold=0.25:ratio=2:attack=20:release=250:makeup=1.5,alimiter=limit=0.95")
# Whole mix to YouTube's loudness (-14 LUFS, -1.5 dBTP) so it plays as loud as other channels.
MASTER = "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"
# Colour looks per shot (d1 picks one per shot, see `autovid grade`): eq (contrast, brightness, saturation,
# gamma) + optional warm/cool shift (kelvin, mix). "overcast" is the default: phone footage of grey days
# needs lifted mids and warmth. An RGB S-curve was tried first: on real footage it darkened grey days and
# crushed night shots. Night adds no saturation (it would amplify dark-area colour noise) and is
# brightened through gamma only: a brightness offset lifts the blacks and turns night milky grey.
LOOKS: dict[str, tuple[tuple[float, float, float, float], tuple[int, float] | None]] = {
    "overcast": ((1.08, 0.03, 1.20, 1.05), (5800, 0.6)),
    "lush":     ((1.06, 0.01, 1.22, 1.02), (6200, 0.3)),
    "golden":   ((1.05, 0.01, 1.15, 1.00), (4800, 0.5)),
    "night":    ((1.04, 0.00, 1.00, 1.20), None),
    "water":    ((1.08, 0.02, 1.15, 1.03), (7000, 0.3)),
    "people":   ((1.03, 0.02, 1.08, 1.03), (5600, 0.4)),
}
EXPOSURE_GAMMA = 1.12  # a too-dark shot's gamma is multiplied by this, a too-bright one's divided


def _grade_vf(grade: str, spans: list[tuple[float, float, str | None, int]]) -> str | None:
    """One filter chain that applies each shot's look only during its (start, end) timeline span."""
    if grade == "off":
        return None
    if grade != "basic":
        raise AutoVidError(f"unknown grade {grade!r} (use basic or off)")
    groups: dict[tuple[str, int], list[str]] = {}
    for start, end, look, exposure in spans:
        key = (look if look in LOOKS else "overcast", exposure)
        groups.setdefault(key, []).append(f"between(t,{start:.3f},{end:.3f})")
    chain = []
    for (look, exposure), parts in groups.items():
        (contrast, brightness, saturation, gamma), temp = LOOKS[look]
        gamma *= EXPOSURE_GAMMA ** (1 - exposure)   # mids move, black and white points stay
        enable = f"enable='{'+'.join(parts)}'"
        chain.append(f"eq=contrast={contrast}:brightness={brightness:.3f}:saturation={saturation}:"
                     f"gamma={gamma:.3f}:{enable}")
        if temp:
            chain.append(f"colortemperature=temperature={temp[0]}:mix={temp[1]}:{enable}")
    return ",".join(chain + ["unsharp=5:5:0.3"])


def _video_args(vf: str | None) -> list[str]:
    """Stream copy when ungraded; a graded render re-encodes the whole timeline."""
    if vf is None:
        return ["-c:v", "copy"]
    return ["-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]


def _gain_expr(spans: list[tuple[float, float, str]], gains: dict[str, float]) -> str:
    """ffmpeg ``volume`` expression: per timeline span, the gain of that span's audio mode (default 1)."""
    expr = "1"
    for start, end, mode in reversed(spans):
        if gains.get(mode, 1.0) != 1.0:
            expr = f"if(between(t,{start:.3f},{end:.3f}),{gains[mode]},{expr})"
    return expr


def _render_with_music(
    concat_file: Path, music: Path, staged: list[Path], out_path: Path,
    modes: list[str] | None = None, offset_s: float = 0.0, vf: str | None = None, start_s: float = 0.0,
) -> None:
    """Concat + music mux in one ffmpeg pass: video stream-copied from the
    concat demuxer, music padded if short and faded out over the last 2 s.

    ``modes`` is each item's audio: "music" plays only the song, "clip" only the
    footage's own sound, "duck" both, the song dipping while someone talks and
    coming back up in the pauses.

    ``-shortest`` plus infinite audio pad (``apad``) means the video track
    always defines the output length — a short BGM never truncates the cut.
    """
    from .ffmpeg_io.probe import probe

    infos = [probe(p) for p in staged]
    duration = sum(max(i.duration_s, 0.0) for i in infos)
    fade_st = max(duration - 2.0, 0.0)
    modes = modes or ["music"] * len(staged)
    # Entering mid-song gets a short fade-in; a song placed later in the cut is delayed to its position.
    enter = (f"afade=t=in:d=1.5," if offset_s > 0 else "") + \
        (f"adelay={int(start_s * 1000)}:all=1," if start_s > 0 else "")
    cmd = [
        ffmpeg_path(), "-nostdin", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-ss", f"{offset_s:.3f}", "-i", str(music),
    ]
    if any(m != "music" for m in modes) and all(i.has_audio for i in infos):
        spans, t = [], 0.0
        for info, mode in zip(infos, modes):
            spans.append((t, t + info.duration_s, mode))
            t += info.duration_s
        # shortcut: gains switch hard at each cut (masked by the picture cut); add ramps if it ever clicks
        music_gain = _gain_expr(spans, {"clip": 0.0})
        clip_gain = _gain_expr(spans, {"music": 0.0})
        # The song ducks while the clip's own voice band is loud and swells back in its pauses; the key is
        # taken after the clip gain, so muted ("music") items never duck it.
        cmd += [
            "-filter_complex",
            f"[0:a]volume='{clip_gain}':eval=frame,asplit=2[c][k];"
            "[k]highpass=f=200,lowpass=f=3500[key];"
            f"[1:a]{enter}apad,{MUSIC_POLISH},volume='{music_gain}':eval=frame[m0];"
            f"[m0][key]sidechaincompress={DUCK}[m];"
            f"[c][m]amix=inputs=2:duration=first:normalize=0,{MASTER},"
            f"afade=t=out:st={fade_st:.3f}:d=2[a]",
            "-map", "0:v:0", "-map", "[a]",
        ]
    else:
        # the fade comes after loudnorm, which would otherwise lift the fading tail back up
        cmd += ["-map", "0:v:0", "-map", "1:a:0",
                "-af", f"{enter}apad,{MUSIC_POLISH},{MASTER},afade=t=out:st={fade_st:.3f}:d=2"]
    cmd += [
        *_video_args(vf),
        "-shortest",
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not out_path.exists():
        raise AutoVidError(
            f"render failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}"
        )
