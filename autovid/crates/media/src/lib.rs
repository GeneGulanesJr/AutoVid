//! Media stages of `AutoVid`, ported from the Python app:
//!
//! - [`probe`], [`clips`], [`frames`], [`scenes`]: the ffprobe/ffmpeg wrappers (`ffmpeg_io`).
//!   Every timestamp is seconds on the source timeline, read back from ffmpeg (`pts_time`).
//! - [`media`]: frames → base64 JPEG for model calls.
//! - [`kinds`]: footage kinds (speech, timelapse, other camera, no audio) without model calls.
//! - [`ingest`], [`sampling`]: folder → catalog assets, thumbnails, grid frames, scene changes.
//! - [`transcribe`]: speech-to-text with whisper.cpp.
//! - [`stage`]: one clip file per EDL item, for the render engine.

pub mod clips;
pub mod frames;
pub mod ingest;
pub mod kinds;
pub mod media;
pub mod probe;
mod run;
pub mod sampling;
pub mod scenes;
pub mod stage;
pub mod transcribe;

pub use run::hwaccel_args;

#[cfg(test)]
mod testutil;
