# AutoVid engine (on fframes)

This folder is a copy of [fframes](https://github.com/dmtrKovalenko/fframes) (MIT, kept as the
`upstream` remote) with AutoVid's render/preview engine added on the `autovid` branch:

- `autovid/engine/` — the `autovid-engine` crate: plays an AutoVid edit (EDL) straight from the
  catalog, or a project folder exported by the Python app.
- `autovid/crates/` — the Rust port of the AutoVid pipeline (`autovid-core`, `autovid-media`, ...).
- `autovid/dev-env.cmd` — Windows build environment (MSVC, FFmpeg 9.0 in `.deps/`, LLVM).

```bat
:: an EDL of a catalog: preview (window with a scrubbable timeline) or render
autovid\dev-env.cmd cargo run --release -p autovid-engine -- --edl <edl_id> --data-dir ..\AutoVid\catalog\<catalog> preview
autovid\dev-env.cmd cargo run --release -p autovid-engine -- --edl <edl_id> --data-dir ..\AutoVid\catalog\<catalog> render
:: a range only:          ... render 100s..130s -o test.mp4
:: still frames to check: ... frame 7s 115s -o frames
```

`--edl` loads the EDL from `<data dir>/autovid.db` (`--data-dir` defaults to `AUTOVID_DATA_DIR`,
see `autovid-core` `Settings`), stages one clip per item under `<data dir>/renders/<edl id>/`
(`autovid-media` `stage_clips`: clips already there are reused, so a re-render starts at once),
probes them, and plays them from there. Everything the project folder could only default comes
from the EDL and the probes: each shot's length, sound track, size, `audio`, `look`, `exposure`,
`transition_in` / `transition_out`, `speed`, and the song (`music_path`, coming in at `music_start_s`
from `music_offset_s`). `render` without `-o` writes `<data dir>/renders/<edl id>/<slug of the EDL
name>.mp4`, like the Python render; render chunks go to `.render-tmp` next to the output file.

The older project folder (`autovid engine-export <edl_id> <folder>` in the Python app: one clip
per shot, the song, `project.json`) still plays with `--project <folder>` instead of `--edl`.

What the engine does with the cut (`--edl`, or `project.json` with `--project`):

- the output frame is `output` (`{"width": 2160, "height": 2880, "fps": 30}`) if the project has
  one, else the shape most of the footage has (by length) at its base size and 30 fps. Shapes:
  3:4 (1080x1440), 9:16 (1080x1920), 16:9 (1920x1080), 1:1 (1080x1080), 4:3 (1440x1080); fps 24,
  25, 30 or 60. Any pixel size of a shape works (2160x2880 is 3:4 at 2x); `--scale` and
  `--draft` are relative to the project's size;
- each shot is a scene playing its clip with its colour look (the d1-picked `look` / `exposure`
  from `autovid grade`) as an SVG colour filter. Like render.py `_fit_filter`, it is cropped to
  fill when its shape is within 1.4x of the frame's and letterboxed on black otherwise (a
  landscape drone shot in a portrait cut). Shot sizes come from optional `width` / `height` per
  shot, else from the file's video stream;
- `transition_in` / `transition_out: "fade"` fades the shot from / to black and its sound in /
  out over 0.4 s (at most a third of the shot), like render.py `_fade_clip`;
- `speed` (optional, default 1) plays the shot faster or slower, its sound too (tape-style);
- shots are placed on the frame grid by their running total, so cuts land where AutoVid put
  them on the song;
- `duck` / `clip` shots play their own sound, level-matched to -18 LUFS, as voice tracks;
- the song comes in at `music.start` from `music.offset`, EQ'd (rumble cut, bass lift, voice
  pocket), at -16 LUFS (measured once over the whole stretch it plays), ducked 14 dB under the
  voices on the timeline, and silent during `clip` shots (it stops and comes back with 0.1 s
  fades); master gain into the limiter lands the mix near YouTube's -14 LUFS.

All the new project.json fields are optional: older project folders play as before (3:4 when
most footage is 3:4, cuts, speed 1). `autovid engine-export` does not write `transition_*`,
`speed`, `width`/`height` or `output`; `--edl` fills all but `output` (no EDL field for it yet).

Setup on a new Windows machine: Rust (rustup), LLVM (`winget install LLVM.LLVM`), MSVC Build
Tools with the C++ workload, and the BtbN FFmpeg **9.0** shared build unzipped to
`.deps/ffmpeg-9.0` (9.1 does not work: its CUDA headers break `ffmpeg-sys-fframes` 9.0.0).

Not done yet: the render decodes 4K phone footage on the CPU (about half real time on this
machine; the GPU renderer is not faster because decoding is the bottleneck); rotation metadata
of source files is not applied (AutoVid's exported clips carry none so far).
