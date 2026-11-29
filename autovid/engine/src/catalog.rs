//! `--edl <id>`: the cut read straight from the AutoVid catalog, no project folder. Builds the same
//! [`Project`] `autovid engine-export` wrote (render.py `export_project`), with everything the EDL
//! and the staged clips know filled in, and serves the clips and the song to fframes from where
//! they are.

use std::path::{Path, PathBuf};

use autovid_core::config::Settings;
use autovid_core::{db, edl};
use autovid_media::probe::{MediaInfo, probe};
use autovid_media::stage::stage_clips;
use fframes::media::{PreloadedAudioData, VideoMedia};
use fframes::{AudioData, DynamicMediaProvider};

use crate::project::{Music, Project, Shot};

const SONG: &str = "song";

/// The EDL `edl_id` of `settings.data_dir`'s catalog as a project, and its media.
pub fn load(settings: &Settings, edl_id: &str) -> Result<(Project, DynamicMediaProvider<'static>), String> {
    let db_path = settings.db_path();
    // connect() would create an empty catalog at a mistyped --data-dir
    if !db_path.is_file() {
        return Err(format!("no catalog at {} (set --data-dir)", db_path.display()));
    }
    let conn = db::connect(&db_path).map_err(|e| e.to_string())?;
    let edl = edl::load(&conn, edl_id).map_err(|e| e.to_string())?;
    let clips = stage_clips(&conn, settings, &edl).map_err(|e| e.to_string())?;
    let infos = clips.iter().map(|c| probe(settings, c)).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let project = project_from_edl(&edl, &infos);
    project.check()?;
    let media = media(&project, &clips, edl.music_path.as_deref())?;
    Ok((project, media))
}

/// The project of `edl`, `infos` being the probes of its staged clips (in item order).
pub fn project_from_edl(edl: &edl::Edl, infos: &[MediaInfo]) -> Project {
    let shots = edl
        .items
        .iter()
        .zip(infos)
        .enumerate()
        .map(|(n, (item, info))| Shot {
            file: format!("shot_{n:03}.mp4"),
            seconds: info.duration_s,
            audio: item.audio.clone(),
            look: item.look.clone(),
            exposure: item.exposure.clamp(0, 2) as u8,
            has_audio: info.has_audio,
            transition_in: item.transition_in.clone(),
            transition_out: item.transition_out.clone(),
            speed: item.speed as f32,
            width: info.width.and_then(|w| u32::try_from(w).ok()),
            height: info.height.and_then(|h| u32::try_from(h).ok()),
        })
        .collect();
    let music = edl.music_path.as_deref().filter(|p| !p.is_empty()).map(|_| Music {
        file: SONG.to_owned(),
        start: edl.music_start_s as f32,
        offset: edl.music_offset_s as f32,
    });
    Project { name: edl.name.clone(), shots, music, output: None }
}

fn decode(path: &Path) -> Result<AudioData<'static>, String> {
    PreloadedAudioData::decode_raw_file_stereo(None, &path.to_path_buf())
        .map(AudioData::Preloaded)
        .map_err(|e| format!("{}: {e:?}", path.display()))
}

/// Each shot's clip under its project name, the sound of the shots that play theirs, the song.
fn media(project: &Project, clips: &[PathBuf], song: Option<&str>) -> Result<DynamicMediaProvider<'static>, String> {
    let mut media = DynamicMediaProvider::default();
    for (shot, clip) in project.shots.iter().zip(clips) {
        media = media.with_video(&shot.file, VideoMedia { path: clip.clone(), metadata: None });
        // music-mode shots never play their sound: skip decoding it
        if shot.has_audio && shot.audio != "music" {
            media = media.with_audio(&shot.file, decode(clip)?);
        }
    }
    if let (Some(music), Some(song)) = (&project.music, song) {
        media = media.with_audio(&music.file, decode(Path::new(song))?);
    }
    Ok(media)
}

/// Where `render` writes without `-o`: `<data_dir>/renders/<edl id>/<slug of the name>.mp4`, as the
/// Python render did.
pub fn default_output(data_dir: &Path, edl_id: &str, name: &str) -> PathBuf {
    data_dir.join("renders").join(edl_id).join(format!("{}.mp4", slugify(name)))
}

/// organize.py `slugify`: lowercase ASCII words joined by `-`, at most six, `clip` when none.
// shortcut: non-ASCII letters are dropped, not folded (Python NFKD turns "é" into "e"); add
// unicode-normalization if accented EDL names matter.
fn slugify(text: &str) -> String {
    let ascii: String = text.chars().filter(char::is_ascii).collect::<String>().to_ascii_lowercase();
    let words: Vec<&str> = ascii.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).take(6).collect();
    if words.is_empty() { "clip".to_owned() } else { words.join("-") }
}

#[cfg(test)]
mod tests {
    use super::*;
    use autovid_core::edl::{Edl, EdlItem};
    use autovid_core::ffmpeg::ffmpeg_path;
    use std::process::Command;

    fn lavfi(settings: &Settings, out: &Path, inputs: &[&str]) {
        let mut cmd = Command::new(ffmpeg_path(settings).unwrap());
        cmd.args(["-y", "-v", "error"]);
        for i in inputs {
            cmd.args(["-f", "lavfi", "-i", i]);
        }
        let out = cmd.args(["-pix_fmt", "yuv420p", "-shortest"]).arg(out).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }

    #[test]
    fn slug_matches_the_python_one() {
        assert_eq!(slugify("tarlac-vlog-music1"), "tarlac-vlog-music1");
        assert_eq!(slugify("  Tarlac: River / Camping!! "), "tarlac-river-camping");
        assert_eq!(slugify("a b c d e f g"), "a-b-c-d-e-f");
        assert_eq!(slugify("../..\\"), "clip");
        assert_eq!(
            default_output(Path::new("cat"), "e1", "My Cut"),
            Path::new("cat").join("renders").join("e1").join("my-cut.mp4")
        );
    }

    #[test]
    fn edl_maps_to_a_project_with_its_media() {
        let dir = std::env::temp_dir().join(format!("autovid-engine-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let settings = Settings { data_dir: dir.join("catalog"), ..Settings::default() };
        let talk = dir.join("talk.mp4");
        let drone = dir.join("drone.mp4");
        let song = dir.join("song.wav");
        lavfi(&settings, &talk, &["testsrc2=duration=6:size=160x120:rate=12", "sine=frequency=440:duration=6"]);
        lavfi(&settings, &drone, &["testsrc2=duration=4:size=320x180:rate=12"]);
        lavfi(&settings, &song, &["sine=frequency=220:duration=8"]);

        let conn = db::connect(&settings.db_path()).unwrap();
        for (id, path) in [("a_1", &talk), ("a_2", &drone)] {
            let path = path.to_string_lossy();
            conn.execute(
                "INSERT INTO assets (id, sha256, path, original_path, original_name) VALUES (?1, ?1, ?2, ?2, 'x.mp4')",
                [id, path.as_ref()],
            )
            .unwrap();
        }
        conn.execute("INSERT INTO segments (id, asset_id, start_s, end_s) VALUES (1, 'a_1', 0, 6), (2, 'a_2', 0, 4)", [])
            .unwrap();
        let mut talking = EdlItem::new(1, "a_1", 1.0, 3.0);
        (talking.audio, talking.look, talking.exposure, talking.transition_in) =
            ("duck".into(), Some("lush".into()), 0, "fade".into());
        let mut fast = EdlItem::new(2, "a_2", 0.0, 2.0);
        (fast.speed, fast.exposure, fast.transition_out) = (2.0, 7, "fade".into());
        let mut cut = Edl {
            id: "e1".into(),
            name: "Test Cut".into(),
            items: vec![talking, fast],
            music_path: Some(song.to_string_lossy().into_owned()),
            music_start_s: 1.5,
            music_offset_s: 0.5,
            ..Edl::default()
        };
        edl::save(&conn, &mut cut).unwrap();
        drop(conn);

        let (project, media) = load(&settings, "e1").unwrap();
        assert_eq!(project.name, "Test Cut");
        let [a, b] = &project.shots[..] else { panic!("{:?}", project.shots) };
        assert_eq!((a.file.as_str(), a.audio.as_str(), a.look.as_deref(), a.exposure), ("shot_000.mp4", "duck", Some("lush"), 0));
        assert_eq!((a.has_audio, a.width, a.height, a.speed), (true, Some(160), Some(120), 1.));
        assert_eq!((a.transition_in.as_str(), a.transition_out.as_str()), ("fade", "cut"));
        assert_eq!((b.has_audio, b.width, b.height, b.speed, b.exposure), (false, Some(320), Some(180), 2., 2));
        assert_eq!((b.audio.as_str(), b.look.as_deref(), b.transition_out.as_str()), ("music", None, "fade"));
        for s in [a, b] {
            assert!((s.seconds - 2.0).abs() < 0.25, "{}", s.seconds);
        }
        let m = project.music.as_ref().unwrap();
        assert_eq!((m.file.as_str(), m.start, m.offset), (SONG, 1.5, 0.5));
        let staged = settings.data_dir.join("renders").join("e1");
        assert_eq!(media.videos["shot_000.mp4"].path, staged.join("item_1_1.000-3.000.mp4"));
        assert_eq!(media.videos["shot_001.mp4"].path, staged.join("item_2_0.000-2.000.mp4"));
        assert!(media.audio.contains_key("shot_000.mp4") && !media.audio.contains_key("shot_001.mp4"));
        assert!(matches!(&media.audio[SONG], AudioData::Preloaded(s) if s.samples.len() > s.sample_rate as usize * 7));

        assert!(load(&settings, "nope").unwrap_err().contains("nope"));
        let missing = Settings { data_dir: dir.join("elsewhere"), ..Settings::default() };
        assert!(load(&missing, "e1").unwrap_err().contains("no catalog"));
        assert!(!missing.data_dir.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
