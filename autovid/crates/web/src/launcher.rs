//! Desktop shell: the server on a localhost port in a background thread, the UI in the default
//! browser (Rust has no pywebview; the page and API are the same either way).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use autovid_core::config::Settings;

use crate::{App, http};

pub(crate) fn launch(settings: Settings, port: u16, open_browser: bool) -> autovid_core::Result<()> {
    let server = http::bind(port)?;
    let app = Arc::new(App::new(settings));
    let serving = std::thread::spawn(move || http::run(server, app));
    let url = format!("http://127.0.0.1:{port}/");
    if wait_ready(port, Duration::from_secs(20)) {
        eprintln!("AutoVid app ready at {url}");
    }
    if open_browser {
        open_url(&url);
    }
    println!("AutoVid is running at {url} — close this window to stop.");
    let _ = serving.join();
    Ok(())
}

/// Poll `GET /` until it answers 200.
fn wait_ready(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(1)));
            let mut status = [0u8; 12];
            if s.write_all(b"GET / HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_ok()
                && s.read_exact(&mut status).is_ok()
                && &status[9..12] == b"200"
            {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    eprintln!("warning: server did not answer within {}s", timeout.as_secs());
    false
}

fn open_url(url: &str) {
    // url.dll opens the default browser without cmd.exe re-parsing the URL
    let opened = if cfg!(windows) {
        Command::new("rundll32").args(["url.dll,FileProtocolHandler", url]).status()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg(url).status()
    } else {
        Command::new("xdg-open").arg(url).status()
    };
    if !opened.is_ok_and(|s| s.success()) {
        eprintln!("could not open a browser — open {url} yourself");
    }
}

/// A double-clickable Windows launcher (`AutoVid.bat` in `dir`) for non-technical use: runs
/// `autovid.exe app` — the running executable — from its own folder.
pub fn write_launcher_script(dir: &Path) -> autovid_core::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let folder = exe.parent().unwrap_or(Path::new("."));
    let script = dir.join("AutoVid.bat");
    // chcp 65001: cmd.exe reads the rest of the file as UTF-8, so non-ASCII paths survive
    std::fs::write(
        &script,
        format!("@echo off\r\nchcp 65001 >nul\r\ncd /d \"{}\"\r\nstart \"AutoVid\" \"{}\" app\r\n", folder.display(), exe.display()),
    )?;
    Ok(script)
}
