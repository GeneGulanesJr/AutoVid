# Porting AutoVid (Python) to Rust — rules for every porting agent

The whole Python app in `C:\Users\GeneGulanesJr\Desktop\AutoVid\autovid\` (package) is being
moved into Rust crates here, under `autovid/crates/<name>/`. The Python app is the
**reference**: port its behaviour faithfully (same prompts, thresholds, fallbacks, SQL, file
names), not a redesign. Read the Python module(s) you port completely before writing Rust.
Python tests live in `C:\Users\GeneGulanesJr\Desktop\AutoVid\tests\` — port the ones for your
modules as Rust tests.

## Shared contract — `autovid/crates/core` (`autovid-core`), DO NOT EDIT

- `autovid_core::config::Settings` — every `AUTOVID_*` setting (`Settings::load()`; tests use
  `Settings::from_values(&HashMap)` or `Settings { data_dir: tmp, ..Default::default() }`).
- `autovid_core::db::{connect, job_done, job_start, job_finish}` — the catalog DB, the Python
  schema verbatim (`schema.sql`), so existing catalogs open unchanged. Use `rusqlite` directly.
- `autovid_core::edl::{Edl, EdlItem, load, save, list, settle_ends, round3, MIN_SHOT_S, LINE_PAD_S}`.
- `autovid_core::ffmpeg::{ffmpeg_path, ffprobe_path}` — always use these to find the programs.
- `autovid_core::{Error, Result}` — one error type (`Error::new("message")`); convert others.
- `autovid_core::AskJson` — `fn ask_json(&self, system, prompt) -> Result<serde_json::Value>`:
  any stage that needs a model takes `&dyn AskJson` (tests pass a fake).

If you need something core lacks, put it in your own crate and say so in your report. Never
edit `autovid/crates/core`, `autovid/engine` (unless that is your task), another agent's crate,
the root `Cargo.toml`, or anything in the Python app. Do not commit, push or delete files you did
not create. Do not run anything against the paid APIs (Liquid d1, the VLM) — tests use fakes.

## Your crate

- Create `autovid/crates/<name>/` with its own `Cargo.toml` (`edition = "2024"`,
  `publish = false`, `[lints] workspace = true`) — the workspace already includes
  `autovid/crates/*`, so do not touch the root `Cargo.toml`.
- Depend on core with `autovid-core = { path = "../core" }`; on another agent's crate the same way
  only if your task says so.
- Prefer few dependencies; no new dependency for a few lines of code. Usual picks: `rusqlite`
  (same version as core: 0.37, features `bundled`), `serde`/`serde_json`, `ureq` (blocking HTTP,
  with `json` feature), `base64`, `image` (only if you decode images), `rustfft` (audio).
- Library crates expose plain functions; the CLI wiring (`autovid` binary) is a later task.
- Comments only for the *why* the code cannot show, one line. Keep the Python docstrings' intent.

## Building and testing (Windows)

Run every cargo command through the environment script, with **your own target dir** so
parallel agents do not block on cargo's lock:

```powershell
Set-Location C:\Users\GeneGulanesJr\Desktop\AutoVid-Engine
$env:CARGO_TARGET_DIR = "target-<name>"
cmd /c "autovid\dev-env.cmd cargo test -p autovid-<name> 2>&1"
```

`dev-env.cmd` sets MSVC, FFmpeg 9.0 (`.deps/ffmpeg-9.0/bin` on PATH) and LLVM. ffmpeg/ffprobe
from that folder work in tests (generate tiny test media with lavfi, like the Python tests do).

The Python reference can be run to compare results:
`C:\Users\GeneGulanesJr\Desktop\AutoVid\.venv\Scripts\python.exe` (run it with the working
directory set to `C:\Users\GeneGulanesJr\Desktop\AutoVid`).

Real catalogs (read-only for you — open copies if you need to write):
`C:\Users\GeneGulanesJr\Desktop\AutoVid\catalog\<name>\autovid.db` (tarlac-camping,
pancakehouse, baguio, ...). Source videos are referenced from there; never modify or delete them.

## Tooling quirks in this environment

- A hook blocks `grep`/`find`/`rg` inside Bash/PowerShell commands, and broad regex searches with
  the Grep tool. Use the Glob tool, the Read tool, and Grep with a plain single-symbol pattern
  scoped to one file or folder.
- The Read tool on files of the Python repo may first ask for a `memory-code outline`; if it
  does, call the `mcp__lapis__memory-code` tool with `mode: "outline"`, `repo: "autovid"`, then
  read. Files under AutoVid-Engine can be read directly.

## Report back

End with: what you ported (Python module → Rust file), the public API (signatures), tests and
their result (paste the `test result:` lines), anything you did not port or changed and why,
and anything the CLI/integration task must know.
