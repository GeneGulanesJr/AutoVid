//! `project.json`: the cut AutoVid exports for the engine (`autovid engine-export`); `--edl` builds
//! the same `Project` from the catalog (`catalog.rs`).

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Project {
    pub name: String,
    pub shots: Vec<Shot>,
    #[serde(default)]
    pub music: Option<Music>,
    /// Output frame; missing = the shape most of the footage has (see `main`).
    #[serde(default)]
    pub output: Option<Output>,
}

/// One shot: a file of the project folder played whole, in timeline order.
#[derive(Debug, Deserialize)]
pub struct Shot {
    pub file: String,
    pub seconds: f64,
    /// `music`: only the song plays; `duck`: the shot's own sound plays and the song ducks under
    /// it; `clip`: only the shot's own sound plays (the song is silent).
    pub audio: String,
    /// Colour look picked by d1 (`overcast`, `lush`, ...); missing = `overcast`.
    #[serde(default)]
    pub look: Option<String>,
    /// 0 too dark, 1 fine, 2 too bright.
    #[serde(default = "fine")]
    pub exposure: u8,
    /// False for footage without a sound track (drones): nothing to play or duck under.
    #[serde(default = "yes")]
    pub has_audio: bool,
    /// `fade` (from black) or `cut`.
    #[serde(default = "cut")]
    pub transition_in: String,
    /// `fade` (to black) or `cut`.
    #[serde(default = "cut")]
    pub transition_out: String,
    /// Playback rate, 1.0 = untouched footage (the shot lasts `seconds / speed` on the timeline).
    #[serde(default = "normal")]
    pub speed: f32,
    /// Frame size of the file; missing = read from the file.
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
}

fn fine() -> u8 {
    1
}

fn yes() -> bool {
    true
}

fn cut() -> String {
    "cut".to_owned()
}

fn normal() -> f32 {
    1.
}

fn thirty() -> usize {
    30
}

#[derive(Debug, Deserialize)]
pub struct Music {
    pub file: String,
    /// Timeline second where the song comes in.
    pub start: f32,
    /// Second of the song it starts playing from.
    pub offset: f32,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Output {
    pub width: usize,
    pub height: usize,
    #[serde(default = "thirty")]
    pub fps: usize,
}

impl Project {
    pub fn read(folder: &std::path::Path) -> Result<Self, String> {
        let path = folder.join("project.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let project: Self = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        project.check().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(project)
    }

    pub fn check(&self) -> Result<(), String> {
        if self.shots.is_empty() {
            return Err("no shots".to_owned());
        }
        for (n, shot) in self.shots.iter().enumerate() {
            for t in [&shot.transition_in, &shot.transition_out] {
                if t != "cut" && t != "fade" {
                    return Err(format!("shot {n}: transition {t:?} (use cut or fade)"));
                }
            }
            if !(shot.speed.is_finite() && shot.speed > 0.) {
                return Err(format!("shot {n}: speed must be positive"));
            }
            if !(shot.seconds.is_finite() && shot.seconds > 0.) {
                return Err(format!("shot {n}: seconds must be positive"));
            }
        }
        if let Some(o) = self.output
            && (o.width == 0 || o.height == 0)
        {
            return Err("output width and height must be positive".to_owned());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_project_json_reads_with_defaults() {
        let p: Project = serde_json::from_str(
            r#"{"name":"x","shots":[{"file":"a.mp4","seconds":2.0,"audio":"music"}],"music":null}"#,
        )
        .unwrap();
        p.check().unwrap();
        let s = &p.shots[0];
        assert_eq!((s.transition_in.as_str(), s.transition_out.as_str()), ("cut", "cut"));
        assert_eq!((s.speed, s.width, p.output.is_none()), (1., None, true));
    }

    #[test]
    fn bad_values_are_rejected() {
        let p: Project = serde_json::from_str(
            r#"{"name":"x","shots":[{"file":"a.mp4","seconds":2.0,"audio":"music","transition_in":"wipe"}],
                "output":{"width":2160,"height":2880}}"#,
        )
        .unwrap();
        assert_eq!(p.output.unwrap().fps, 30);
        assert!(p.check().is_err());
    }
}
