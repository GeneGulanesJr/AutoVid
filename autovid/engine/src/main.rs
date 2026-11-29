//! AutoVid's render and preview engine on fframes.
//!
//! It plays an edit (EDL) of the AutoVid catalog, staging one clip per shot, or a project folder
//! written by `autovid engine-export`: one short clip per shot, the song, and `project.json`
//! (order, audio mode, colour look, where the song comes in):
//!
//! ```text
//! autovid\dev-env.cmd cargo run --release -p autovid-engine -- --edl <id> --data-dir <catalog> preview
//! autovid\dev-env.cmd cargo run --release -p autovid-engine -- --project <folder> render -o out.mp4
//! ```

mod catalog;
mod project;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use fframes::AudioTimestamp::{Eof, Second};
use fframes::media::{DecodeMode, FFmpegDecoder};
use fframes::{
    AudioData, AudioMap, AudioMixOptions, AudioMixer, AudioTimelineSamples, AudioTrack, Clip,
    Ducking, Duration, DynamicMediaProvider, EncoderOptions, FFramesContext, Frame,
    LoudnessAnalysis, MediaDirectory, RenderOptions, Scene, Scenes, Svgr, TimeBase, Video, cli,
};
use fframes_skia_renderer::cli::SkiaRenderers;
use project::{Music, Project, Shot};

/// Frame shapes the engine renders, at their base size. fframes takes the size and fps as
/// `Video` constants, so each shape and fps compiles the render pipeline once; the pixel size of
/// a project (2160x2880 is 3:4 at 2x) is fframes' scale over the base size.
const SHAPES: [(usize, usize); 5] = [(1080, 1440), (1080, 1920), (1920, 1080), (1080, 1080), (1440, 1080)];
const FPS_CHOICES: [usize; 4] = [24, 25, 30, 60];
const DEFAULT_FPS: usize = 30;

/// Cover-crop when the shot's shape is within this factor of the frame's, letterbox otherwise
/// (render.py `_fit_filter`): cropping a landscape shot to portrait would leave a sliver.
const CROP_WITHIN: f64 = 1.4;
/// Fade to/from black at a `fade` transition (render.py `_fade_clip`), at most a third of the shot.
const FADE_S: f64 = 0.4;
/// The song fades this long where it stops for a clip-mode shot and where it comes back.
const SONG_GAP_FADE_S: f32 = 0.1;

/// Track levels (EBU R128): talking level-matched across shots, the song a little louder so its
/// music-only parts hit; master gain into the limiter lands the mix near YouTube's -14 LUFS.
const VOICE_LUFS: f32 = -18.;
const MUSIC_LUFS: f32 = -16.;
// +1.5 measured -15.9 LUFS over the whole Tarlac vlog (talking-heavy); the limiter holds the song peaks
const MASTER_GAIN_DB: f32 = 3.5;
const MIX_RATE: usize = 48_000;

#[derive(Debug, Args)]
struct EngineArgs {
    /// Project folder written by `autovid engine-export` (holds project.json).
    // Optional for clap and checked in main: a required global flag is rejected before and after
    // the subcommand alike.
    #[arg(long, global = true)]
    project: Option<PathBuf>,
    /// Or: id of an EDL of the catalog (its clips are staged under `<data dir>/renders/<id>/`).
    #[arg(long, global = true, conflicts_with = "project")]
    edl: Option<String>,
    /// Catalog folder of `--edl` (holds autovid.db); default `AUTOVID_DATA_DIR`.
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
}

/// A colour look as SVG filter numbers, mirroring AutoVid's ffmpeg LOOKS (render.py): contrast,
/// brightness, saturation, gamma, and red/blue gains for the warm/cool shift.
#[derive(Debug, Clone, Copy)]
struct Look {
    contrast: f32,
    brightness: f32,
    saturation: f32,
    gamma: f32,
    red: f32,
    blue: f32,
}

fn look(name: Option<&str>, exposure: u8) -> Look {
    let (contrast, brightness, saturation, gamma, red, blue) = match name.unwrap_or("overcast") {
        "lush" => (1.06, 0.01, 1.22, 1.02, 1.02, 0.97),
        "golden" => (1.05, 0.01, 1.15, 1.00, 1.06, 0.90),
        // brightened through gamma only: an offset lifts the blacks and turns night milky grey
        "night" => (1.04, 0.00, 1.00, 1.20, 1.00, 1.00),
        "water" => (1.08, 0.02, 1.15, 1.03, 0.99, 1.03),
        "people" => (1.03, 0.02, 1.08, 1.03, 1.03, 0.95),
        _ => (1.08, 0.03, 1.20, 1.05, 1.04, 0.94), // overcast, the default
    };
    // too dark: gamma up, too bright: gamma down (mids move, black and white stay)
    let gamma = gamma * 1.12f32.powi(1 - i32::from(exposure.min(2)));
    Look { contrast, brightness, saturation, gamma, red, blue }
}

#[derive(Debug)]
struct ShotScene {
    file: String,
    /// Seconds of the file played (all of it).
    source_seconds: f64,
    speed: f32,
    /// Length on the timeline.
    frames: usize,
    seconds: f32,
    /// The shot's own sound plays (as a voice the song ducks under).
    voice: bool,
    /// Seconds of fade from / to black, 0 for a cut.
    fade_in: f32,
    fade_out: f32,
    /// Letterboxed on black instead of cropped to fill.
    contain: bool,
    /// The output frame in viewBox units.
    width: usize,
    height: usize,
    filter_id: String,
    look: Look,
}

impl Scene for ShotScene {
    fn duration(&self) -> Duration<'_> {
        Duration::Frames(self.frames)
    }

    fn audio(&self) -> AudioMap<'_> {
        if self.voice {
            // level-match the talking across shots (phone clips vary a lot)
            AudioMap::from([AudioTrack::new(&self.file, Second(0.)..Second(self.seconds))
                .rate(self.speed)
                .fade_in(self.fade_in)
                .fade_out(self.fade_out)
                .highpass(80.)
                .normalize_lufs(VOICE_LUFS)
                .voice()])
        } else {
            AudioMap::none()
        }
    }

    fn render_frame<'a>(&'a self, mut frame: Frame, ctx: &FFramesContext<'a, '_>) -> Svgr<'a> {
        let t = frame.index as f32 / frame.fps as f32;
        let mut opacity = 1f32;
        if self.fade_in > 0. {
            opacity = opacity.min(t / self.fade_in);
        }
        if self.fade_out > 0. {
            opacity = opacity.min((self.seconds - t) / self.fade_out);
        }
        let clip = Clip::new(&self.file, 0.0..self.source_seconds).speed(self.speed);
        // the shot is cut to the frame grid of the whole timeline, so it can be a frame longer than the clip
        frame.index = frame.index.min(clip.frames(frame.fps).saturating_sub(1));
        let Some(image) = clip.image(&frame, ctx) else {
            return Svgr::empty();
        };
        let l = self.look;
        // gamma then contrast around mid grey, per channel: C' = amp * C^exp + offset
        let exponent = 1.0 / l.gamma;
        let offset = 0.5 * (1.0 - l.contrast) + l.brightness;
        let fit = if self.contain { "xMidYMid meet" } else { "xMidYMid slice" };
        fframes::svgr!(
            <defs>
                <filter id={self.filter_id.as_str()} x="0" y="0" width="100%" height="100%"
                        color-interpolation-filters="sRGB">
                    <feColorMatrix type="saturate" values={l.saturation} />
                    <feComponentTransfer>
                        <feFuncR type="gamma" amplitude={l.contrast * l.red} exponent={exponent} offset={offset} />
                        <feFuncG type="gamma" amplitude={l.contrast} exponent={exponent} offset={offset} />
                        <feFuncB type="gamma" amplitude={l.contrast * l.blue} exponent={exponent} offset={offset} />
                    </feComponentTransfer>
                </filter>
            </defs>
            <image href={image.href()} x="0" y="0" width={self.width} height={self.height}
                   preserveAspectRatio={fit} opacity={opacity.clamp(0., 1.)}
                   filter={format!("url(#{})", self.filter_id)} />
        )
    }
}

/// A stretch of the song between clip-mode shots (timeline seconds; `end` None = to the end).
#[derive(Debug, Clone, PartialEq)]
struct SongPart {
    start: f32,
    end: Option<f32>,
    /// Second of the song at `start`.
    offset: f32,
    fade_in: f32,
    fade_out: f32,
}

/// The song from timeline second `start` (song second `offset`), silent during `clip_spans`
/// (timeline seconds, in order).
fn song_parts(start: f32, offset: f32, clip_spans: &[Range<f32>]) -> Vec<SongPart> {
    let part = |from: f32, end: Option<f32>, first: bool| {
        let offset = offset + (from - start);
        SongPart {
            start: from,
            end,
            offset,
            // entering mid-song gets a short fade-in
            fade_in: if !first { SONG_GAP_FADE_S } else if offset > 0. { 1.5 } else { 0. },
            fade_out: if end.is_some() { SONG_GAP_FADE_S } else { 2. },
        }
    };
    let mut parts = Vec::new();
    let mut from = start;
    for span in clip_spans {
        if span.end <= from {
            continue;
        }
        if span.start - from > 2. * SONG_GAP_FADE_S {
            parts.push(part(from, Some(span.start), parts.is_empty()));
        }
        from = from.max(span.end);
    }
    parts.push(part(from, None, parts.is_empty()));
    parts
}

/// The song's EQ: drop rumble, lift the kick, carve the voice range.
fn song_eq(track: AudioTrack<'_>) -> AudioTrack<'_> {
    track.highpass(30.).low_shelf(90., 3.).peak(2500., -3., 0.7)
}

/// Gain that brings the song, as it plays from `music.start` to the end of the cut, to
/// `MUSIC_LUFS`. Measured once over the whole stretch, so the parts around clip-mode shots keep
/// one level (a `normalize_lufs` per part would level each part on its own).
fn song_gain_db(media: &DynamicMediaProvider<'_>, music: &Music, cut_seconds: f32) -> f32 {
    let Some(AudioData::Preloaded(song)) = media.audio.get(&music.file) else { return 0. };
    let song_left = song.samples.len() as f32 / song.sample_rate.max(1) as f32 - music.offset;
    let seconds = (cut_seconds - music.start).min(song_left);
    if seconds <= 0. {
        return 0.;
    }
    let map = AudioMap::from([song_eq(
        AudioTrack::new(&music.file, Second(0.)..Second(seconds)).offset(music.offset),
    )]);
    let time_base = TimeBase { fps: DEFAULT_FPS, sample_rate: MIX_RATE };
    let Ok(Some(resolved)) = map.resolve_with_scenes::<AudioTimelineSamples>(None, &time_base, |_| Ok(0.)) else {
        return 0.;
    };
    let total = (f64::from(seconds) * MIX_RATE as f64) as usize;
    let options = AudioMixOptions { master_gain_db: 0., limiter: None, declick: false };
    let (left, right) = AudioMixer::new(Some(&resolved), Some(media), MIX_RATE, 0..total, total, options).render_all();
    let measured = LoudnessAnalysis::new(&left, &right, MIX_RATE).integrated(0..left.len());
    if measured.is_finite() { MUSIC_LUFS - measured as f32 } else { 0. }
}

struct AutovidVideo<const W: usize, const H: usize, const FPS: usize> {
    music: Option<Music>,
    song_parts: Vec<SongPart>,
    song_gain_db: f32,
    shots: Vec<ShotScene>,
}

impl<const W: usize, const H: usize, const FPS: usize> Video for AutovidVideo<W, H, FPS> {
    const FPS: usize = FPS;
    const WIDTH: usize = W;
    const HEIGHT: usize = H;

    fn duration(&self) -> Duration<'_> {
        Duration::Auto
    }

    fn audio(&self) -> AudioMap<'_> {
        let Some(m) = &self.music else { return AudioMap::none() };
        // The usual BGM chain at a bed level, one track per stretch between clip-mode shots;
        // timeline ducking under the shots' voices (fframes knows exactly when they play).
        self.song_parts
            .iter()
            .map(|p| {
                song_eq(AudioTrack::new(&m.file, Second(p.start)..p.end.map_or(Eof, Second)).offset(p.offset))
                    .fade_in(p.fade_in)
                    .fade_out(p.fade_out)
                    .gain_db(self.song_gain_db)
                    .duck(Ducking { depth_db: -14., ..Ducking::default() })
            })
            .collect()
    }

    fn define_scenes(&self) -> Scenes<'_> {
        let scenes: Vec<&dyn Scene> = self.shots.iter().map(|s| s as &dyn Scene).collect();
        Scenes::from(scenes)
    }

    fn render_frame<'a>(&'a self, frame: Frame, ctx: &FFramesContext<'a, '_>) -> Svgr<'a> {
        fframes::svgr!(
            <svg xmlns="http://www.w3.org/2000/svg" viewBox={format!("0 0 {W} {H}")}
                 width={ctx.current_video_size.width} height={ctx.current_video_size.height}>
                {ctx.render_scenes(&frame)}
            </svg>
        )
    }
}

/// The frame size of a shot: from the project (always there with `--edl`), else from the file's
/// video stream.
fn shot_size(shot: &Shot, media: &DynamicMediaProvider<'_>) -> Option<(u32, u32)> {
    if let (Some(w), Some(h)) = (shot.width, shot.height) {
        return Some((w, h));
    }
    let video = media.videos.get(&shot.file)?;
    // SAFETY: opens (and drops, closing it) a software decoder of a file of the media folder
    let decoder = unsafe { FFmpegDecoder::new_with_mode(&video.path, DEFAULT_FPS, 1, DecodeMode::Software) }.ok()?;
    let stream = decoder.get_raw_frame();
    Some((stream.get_stream_width(), stream.get_stream_height())).filter(|&(w, h)| w > 0 && h > 0)
}

fn aspect(w: f64, h: f64) -> f64 {
    w / h
}

fn nearest_shape(w: u32, h: u32) -> usize {
    let a = aspect(f64::from(w), f64::from(h));
    let off = |i: usize| (a / aspect(SHAPES[i].0 as f64, SHAPES[i].1 as f64)).ln().abs();
    (0..SHAPES.len()).fold(0, |best, i| if off(i) < off(best) { i } else { best })
}

/// The output: `project.output`, else the shape most of the footage (by length) has, at its
/// base size and 30 fps. Returns (shape, scale over the base size, fps).
fn choose_output(project: &Project, sizes: &[Option<(u32, u32)>]) -> Result<((usize, usize), f64, usize), String> {
    if let Some(o) = project.output {
        let shape = SHAPES
            .into_iter()
            .find(|&(w, h)| (aspect(o.width as f64, o.height as f64) / aspect(w as f64, h as f64) - 1.).abs() < 0.01)
            .ok_or_else(|| format!("output {}x{}: shape not supported (3:4, 9:16, 16:9, 1:1, 4:3)", o.width, o.height))?;
        if !FPS_CHOICES.contains(&o.fps) {
            return Err(format!("output fps {}: use one of {FPS_CHOICES:?}", o.fps));
        }
        return Ok((shape, o.width as f64 / shape.0 as f64, o.fps));
    }
    let mut weight = [0f64; SHAPES.len()];
    for (shot, size) in project.shots.iter().zip(sizes) {
        if let Some((w, h)) = *size {
            weight[nearest_shape(w, h)] += shot.seconds / f64::from(shot.speed);
        }
    }
    // ties and unknown sizes keep 3:4, the first shape
    let best = (0..SHAPES.len()).fold(0, |best, i| if weight[i] > weight[best] { i } else { best });
    Ok((SHAPES[best], 1., DEFAULT_FPS))
}

/// Letterbox a `size` shot in a `frame` when cropping it would cut away too much.
fn letterbox(size: Option<(u32, u32)>, frame: (usize, usize)) -> bool {
    let Some((w, h)) = size else { return false };
    let ratio = aspect(f64::from(w), f64::from(h)) / aspect(frame.0 as f64, frame.1 as f64);
    !(1. / CROP_WITHIN..=CROP_WITHIN).contains(&ratio)
}

/// Each shot's length in frames, rounded on the running total so cuts stay where AutoVid put
/// them (truncating each shot drifts the picture off the song by up to a frame per shot).
fn shot_frames(shots: &[Shot], fps: usize) -> Vec<usize> {
    let (mut seconds, mut placed) = (0f64, 0usize);
    shots
        .iter()
        .map(|s| {
            seconds += s.seconds / f64::from(s.speed);
            let frames = ((seconds * fps as f64).round() as usize).saturating_sub(placed).max(1);
            placed += frames;
            frames
        })
        .collect()
}

fn run<const W: usize, const H: usize, const FPS: usize>(
    args: cli::Cli<EngineArgs>,
    project: Project,
    sizes: &[Option<(u32, u32)>],
    media: &DynamicMediaProvider<'_>,
    tmp: &PathBuf,
    output: &Path,
) -> ExitCode {
    let frames = shot_frames(&project.shots, FPS);
    let mut clip_spans = Vec::new();
    let mut start = 0usize;
    let shots: Vec<ShotScene> = project
        .shots
        .iter()
        .zip(&frames)
        .zip(sizes)
        .enumerate()
        .map(|(n, ((s, &frames), &size))| {
            let seconds = frames as f32 / FPS as f32;
            if s.audio == "clip" {
                clip_spans.push(start as f32 / FPS as f32..(start + frames) as f32 / FPS as f32);
            }
            start += frames;
            let fade = FADE_S.min(f64::from(seconds) / 3.) as f32;
            ShotScene {
                file: s.file.clone(),
                source_seconds: s.seconds,
                speed: s.speed,
                frames,
                seconds,
                voice: s.has_audio && s.audio != "music",
                fade_in: if s.transition_in == "fade" { fade } else { 0. },
                fade_out: if s.transition_out == "fade" { fade } else { 0. },
                contain: letterbox(size, (W, H)),
                width: W,
                height: H,
                filter_id: format!("look{n}"),
                look: look(s.look.as_deref(), s.exposure),
            }
        })
        .collect();
    let cut_seconds = start as f32 / FPS as f32;
    let (song_parts, song_gain_db) = match &project.music {
        Some(m) => (song_parts(m.start, m.offset, &clip_spans), song_gain_db(media, m, cut_seconds)),
        None => (Vec::new(), 0.),
    };
    let video = AutovidVideo::<W, H, FPS> { music: project.music, song_parts, song_gain_db, shots };

    cli::new(
        &video,
        RenderOptions {
            media: Some(media),
            tmp_files_directory: Some(tmp),
            audio_mix: AudioMixOptions { master_gain_db: MASTER_GAIN_DB, ..Default::default() },
            video_encoder_options: EncoderOptions {
                preferred_encoder: Some("libx264"),
                codec_params: Some(&[("crf", "18"), ("preset", "veryfast")]),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .args(args)
    .default_output(output)
    .preview(fframes_native_player::cli_preview)
    .renderers(SkiaRenderers::default())
    .run()
}

/// `run` for a shape, at one of `FPS_CHOICES`.
fn run_shape<const W: usize, const H: usize>(
    fps: usize,
    args: cli::Cli<EngineArgs>,
    project: Project,
    sizes: &[Option<(u32, u32)>],
    media: &DynamicMediaProvider<'_>,
    tmp: &PathBuf,
    output: &Path,
) -> ExitCode {
    match fps {
        24 => run::<W, H, 24>(args, project, sizes, media, tmp, output),
        25 => run::<W, H, 25>(args, project, sizes, media, tmp, output),
        60 => run::<W, H, 60>(args, project, sizes, media, tmp, output),
        _ => run::<W, H, 30>(args, project, sizes, media, tmp, output),
    }
}

fn main() -> ExitCode {
    let mut args = cli::parse::<EngineArgs>();
    let directory;
    let (project, media, tmp, output) = if let Some(edl_id) = args.app.edl.clone() {
        let mut settings = autovid_core::config::Settings::load();
        if let Some(dir) = &args.app.data_dir {
            settings.data_dir.clone_from(dir);
        }
        let (project, media) = match catalog::load(&settings, &edl_id) {
            Ok(loaded) => loaded,
            Err(e) => {
                eprintln!("autovid-engine: EDL {edl_id}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let output = catalog::default_output(&settings.data_dir, &edl_id, &project.name);
        // render chunks go next to the file being written (the catalog stays untouched with -o)
        let written = match &args.command {
            Some(cli::Command::Render(r)) => r.output.clone(),
            _ => None,
        };
        let tmp = written.as_deref().unwrap_or(&output).parent().unwrap_or(Path::new("")).join(".render-tmp");
        (project, media, tmp, output)
    } else if let Some(folder) = args.app.project.clone() {
        let project = match Project::read(&folder) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("autovid-engine: {e}");
                return ExitCode::FAILURE;
            }
        };
        directory = match MediaDirectory::read_folder(&folder) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("autovid-engine: {}: {e}", folder.display());
                return ExitCode::FAILURE;
            }
        };
        let media = match directory.process_media_source() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("autovid-engine: media: {e}");
                return ExitCode::FAILURE;
            }
        };
        (project, media, folder.join(".render-tmp"), PathBuf::from("out.mp4"))
    } else {
        eprintln!(
            "autovid-engine: --edl <id> [--data-dir <catalog>] or --project <folder> (written by `autovid engine-export`) is required"
        );
        return ExitCode::FAILURE;
    };
    let sizes: Vec<_> = project.shots.iter().map(|s| shot_size(s, &media)).collect();
    let ((w, h), scale, fps) = match choose_output(&project, &sizes) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("autovid-engine: {e}");
            return ExitCode::FAILURE;
        }
    };
    #[expect(clippy::float_cmp, reason = "1.0 is the unscaled base size")]
    if scale != 1. {
        // --scale (and --draft's half size) stay relative to the project's size
        let draft = matches!(&args.command, Some(cli::Command::Render(r)) if r.draft);
        args.scale = Some(scale * args.scale.unwrap_or(if draft { 0.5 } else { 1. }));
    }
    eprintln!(
        "autovid-engine: {} â€” {} shots, {}x{} at {fps} fps",
        project.name,
        project.shots.len(),
        (w as f64 * scale).round(),
        (h as f64 * scale).round()
    );
    match (w, h) {
        (1080, 1920) => run_shape::<1080, 1920>(fps, args, project, &sizes, &media, &tmp, &output),
        (1920, 1080) => run_shape::<1920, 1080>(fps, args, project, &sizes, &media, &tmp, &output),
        (1080, 1080) => run_shape::<1080, 1080>(fps, args, project, &sizes, &media, &tmp, &output),
        (1440, 1080) => run_shape::<1440, 1080>(fps, args, project, &sizes, &media, &tmp, &output),
        _ => run_shape::<1080, 1440>(fps, args, project, &sizes, &media, &tmp, &output),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(seconds: f64, speed: f32) -> Shot {
        serde_json::from_value(serde_json::json!({
            "file": "a.mp4", "seconds": seconds, "audio": "music", "speed": speed
        }))
        .unwrap()
    }

    #[test]
    fn frames_follow_the_running_total() {
        let shots = [shot(1.01, 1.), shot(1.01, 1.), shot(1.01, 1.), shot(4., 2.)];
        // 30.3, 60.6, 90.9 -> 30, 61, 91; then 2 s at double speed
        assert_eq!(shot_frames(&shots, 30), vec![30, 31, 30, 60]);
    }

    #[test]
    fn fit_crops_close_shapes_and_letterboxes_far_ones() {
        assert!(!letterbox(Some((2160, 3840)), (1080, 1440))); // 9:16 into 3:4: crop
        assert!(letterbox(Some((3840, 2160)), (1080, 1440))); // landscape into portrait: letterbox
        assert!(!letterbox(None, (1080, 1440)));
    }

    #[test]
    fn output_defaults_to_the_majority_shape() {
        let mut project: Project = serde_json::from_value(serde_json::json!({
            "name": "x",
            "shots": [
                {"file": "a.mp4", "seconds": 2.0, "audio": "music"},
                {"file": "b.mp4", "seconds": 5.0, "audio": "music"}
            ]
        }))
        .unwrap();
        let sizes = [Some((2880, 3840)), Some((3840, 2160))];
        assert_eq!(choose_output(&project, &sizes).unwrap(), ((1920, 1080), 1., 30));
        assert_eq!(choose_output(&project, &[None, None]).unwrap(), ((1080, 1440), 1., 30));
        project.output = Some(project::Output { width: 2160, height: 2880, fps: 60 });
        assert_eq!(choose_output(&project, &sizes).unwrap(), ((1080, 1440), 2., 60));
        project.output = Some(project::Output { width: 1080, height: 1350, fps: 30 });
        assert!(choose_output(&project, &sizes).is_err());
    }

    #[test]
    fn song_stops_for_clip_shots() {
        let parts = song_parts(2., 10., &[0.0..1.0, 5.0..6.0, 6.0..8.0]);
        assert_eq!(
            parts,
            vec![
                SongPart { start: 2., end: Some(5.), offset: 10., fade_in: 1.5, fade_out: SONG_GAP_FADE_S },
                SongPart { start: 8., end: None, offset: 16., fade_in: SONG_GAP_FADE_S, fade_out: 2. },
            ]
        );
        // a clip shot over the song's entry pushes it back
        let parts = song_parts(0., 0., &[0.0..3.0]);
        assert_eq!((parts.len(), parts[0].start, parts[0].offset, parts[0].fade_in), (1, 3., 3., 1.5));
    }
}
