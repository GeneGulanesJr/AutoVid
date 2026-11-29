//! Where the ffmpeg/ffprobe programs are: `AUTOVID_FFMPEG_DIR` (settings), then the `FFmpeg` 9.0
//! build in the repo's `.deps` (the one the engine links), then PATH.

use std::path::{Path, PathBuf};

use crate::config::{Settings, repo_root};
use crate::{Error, Result};

pub fn ffmpeg_path(settings: &Settings) -> Result<PathBuf> {
    find("ffmpeg", settings.ffmpeg_dir.as_deref())
}

pub fn ffprobe_path(settings: &Settings) -> Result<PathBuf> {
    find("ffprobe", settings.ffmpeg_dir.as_deref())
}

fn find(name: &str, explicit: Option<&Path>) -> Result<PathBuf> {
    let bundled = repo_root().join(".deps").join("ffmpeg-9.0").join("bin");
    let path_dirs = std::env::var_os("PATH").map_or_default(|p| std::env::split_paths(&p).collect::<Vec<_>>());
    explicit
        .into_iter()
        .map(Path::to_path_buf)
        .chain(std::iter::once(bundled))
        .chain(path_dirs)
        .find_map(|dir| exe_in(&dir, name))
        .ok_or_else(|| {
            Error::new(format!(
                "{name} not found. Set AUTOVID_FFMPEG_DIR to a folder containing {name}.exe, keep the \
                 FFmpeg build in .deps/ffmpeg-9.0, or install ffmpeg on PATH."
            ))
        })
}

fn exe_in(dir: &Path, name: &str) -> Option<PathBuf> {
    [dir.join(format!("{name}.exe")), dir.join(name)].into_iter().find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_folder_wins_and_missing_names_error() {
        let dir = std::env::temp_dir().join(format!("autovid-ff-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ffmpeg.exe"), b"").unwrap();
        assert_eq!(find("ffmpeg", Some(&dir)).unwrap(), dir.join("ffmpeg.exe"));
        assert!(find("no-such-tool-xyz", Some(&dir)).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
