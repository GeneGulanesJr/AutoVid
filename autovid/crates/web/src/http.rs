//! HTTP plumbing: the `tiny_http` server loop, URL decoding, the localhost guard, file replies with
//! byte ranges (so `<video>` can seek).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;

use autovid_core::Error;
use serde_json::{Value, json};
use tiny_http::{Header, Response, Server, StatusCode};

use crate::{App, Conns};

/// Request workers; long requests (the script endpoint, video streams) hold one each.
const WORKERS: usize = 8;

/// What a handler answers.
#[derive(Debug)]
pub(crate) enum Reply {
    Json(u16, Value),
    Html(&'static str),
    /// A video file, sent as `video/mp4` attachment `name`.
    File { path: PathBuf, name: String },
}

/// One request, server-independent (tests build these directly).
pub(crate) struct Incoming<'a> {
    pub method: &'a str,
    /// Path and query, still percent-encoded.
    pub url: &'a str,
    pub host: Option<&'a str>,
    pub content_type: Option<&'a str>,
    pub body: &'a [u8],
}

// The API is unauthenticated; anything answering a non-loopback Host header is reachable by DNS
// rebinding from a random web page in the user's browser.
const ALLOWED_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "::1"];

pub(crate) fn host_allowed(header: &str) -> bool {
    let host = if let Some(rest) = header.strip_prefix('[') {
        // bracketed IPv6, e.g. [::1]:8766
        rest.split(']').next().unwrap_or(rest)
    } else if header.matches(':').count() == 1 {
        header.rsplit_once(':').map_or(header, |(h, _)| h)
    } else {
        header
    };
    ALLOWED_HOSTS.contains(&host.to_ascii_lowercase().as_str())
}

/// `%XX` decoding (invalid escapes stay as they are); `+` is a space only in query strings.
pub(crate) fn percent_decode(s: &str, plus_is_space: bool) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = &bytes[i + 1..i + 3];
                let decoded = std::str::from_utf8(hex)
                    .ok()
                    .filter(|_| hex.iter().all(u8::is_ascii_hexdigit))
                    .and_then(|h| u8::from_str_radix(h, 16).ok());
                match decoded {
                    Some(b) => {
                        out.push(b);
                        i += 3;
                        continue;
                    }
                    None => out.push(b'%'),
                }
            }
            b'+' if plus_is_space => out.push(b' '),
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decoded path segments (empty ones dropped) and query parameters (the last value wins).
pub(crate) fn split_url(url: &str) -> (Vec<String>, HashMap<String, String>) {
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    let segments = path.split('/').filter(|s| !s.is_empty()).map(|s| percent_decode(s, false)).collect();
    let params = query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (percent_decode(k, true), percent_decode(v, true))
        })
        .collect();
    (segments, params)
}

/// The first satisfiable range of a `Range: bytes=…` header as inclusive (start, end).
/// Anything else is ignored and the whole file is sent, which HTTP allows.
pub(crate) fn parse_range(header: &str, len: u64) -> Option<(u64, u64)> {
    let spec = header.trim().strip_prefix("bytes=")?.split(',').next()?.trim();
    let (a, b) = spec.split_once('-')?;
    let (start, end) = if a.is_empty() {
        let n: u64 = b.parse().ok()?;
        (len.checked_sub(n.min(len))?, len.checked_sub(1)?)
    } else {
        let start: u64 = a.parse().ok()?;
        let end = if b.is_empty() { len.checked_sub(1)? } else { b.parse::<u64>().ok()?.min(len.checked_sub(1)?) };
        (start, end)
    };
    (start <= end && end < len).then_some((start, end))
}

pub(crate) fn bind(port: u16) -> autovid_core::Result<Server> {
    Server::http(("127.0.0.1", port)).map_err(|e| Error::new(format!("could not listen on 127.0.0.1:{port}: {e}")))
}

/// Serve until the server is dropped (never, in practice).
pub(crate) fn run(server: Server, app: Arc<App>) {
    let server = Arc::new(server);
    let workers: Vec<_> = (0..WORKERS)
        .map(|_| {
            let (server, app) = (server.clone(), app.clone());
            std::thread::spawn(move || worker(&server, &app))
        })
        .collect();
    for w in workers {
        let _ = w.join();
    }
}

fn header(fields: &[Header], name: &'static str) -> Option<String> {
    fields.iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str().to_string())
}

fn worker(server: &Server, app: &Arc<App>) {
    let mut conns = Conns::default();
    while let Ok(mut rq) = server.recv() {
        let mut body = Vec::new();
        if rq.as_reader().read_to_end(&mut body).is_err() {
            continue;
        }
        let (host, content_type, range) =
            (header(rq.headers(), "Host"), header(rq.headers(), "Content-Type"), header(rq.headers(), "Range"));
        let incoming = Incoming {
            method: rq.method().as_str(),
            url: rq.url(),
            host: host.as_deref(),
            content_type: content_type.as_deref(),
            body: &body,
        };
        // A handler panic answers 500 instead of killing this worker.
        let reply = catch_unwind(AssertUnwindSafe(|| app.handle(&mut conns, &incoming)))
            .unwrap_or_else(|_| Reply::Json(500, json!({"detail": "Internal Server Error"})));
        if let Err(e) = respond(rq, reply, range.as_deref()) {
            eprintln!("warning: response failed: {e}");
        }
    }
}

fn content_type(value: &str) -> Header {
    Header::from_bytes("Content-Type", value).expect("ASCII header")
}

fn respond(rq: tiny_http::Request, reply: Reply, range: Option<&str>) -> std::io::Result<()> {
    match reply {
        Reply::Json(status, value) => rq.respond(
            Response::from_data(serde_json::to_vec(&value)?)
                .with_status_code(status)
                .with_header(content_type("application/json")),
        ),
        Reply::Html(page) => rq.respond(Response::from_string(page).with_header(content_type("text/html; charset=utf-8"))),
        Reply::File { path, name } => {
            let mut file = File::open(&path)?;
            let len = file.metadata()?.len();
            let mut headers = vec![content_type("video/mp4"), Header::from_bytes("Accept-Ranges", "bytes").expect("ASCII header")];
            if name.is_ascii() && !name.contains('"') {
                headers.extend(Header::from_bytes("Content-Disposition", format!("attachment; filename=\"{name}\"")).ok());
            }
            let (status, start, n) = match range.and_then(|r| parse_range(r, len)) {
                Some((a, b)) => {
                    headers.extend(Header::from_bytes("Content-Range", format!("bytes {a}-{b}/{len}")).ok());
                    (206, a, b - a + 1)
                }
                None => (200, 0, len),
            };
            file.seek(SeekFrom::Start(start))?;
            rq.respond(Response::new(StatusCode(status), headers, file.take(n), usize::try_from(n).ok(), None))
        }
    }
}
