//! The HTTP seam: the clients only ever call [`Transport::send`], so tests swap in
//! [`FakeTransport`] and never reach a real API.

use std::sync::Mutex;
use std::time::Duration;

/// A response of any status (non-2xx is not an error at this level).
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub body: String,
}

impl HttpResponse {
    pub fn new(status: u16, body: impl Into<String>) -> Self {
        Self { status, body: body.into() }
    }

    pub fn json(status: u16, value: &serde_json::Value) -> Self {
        Self::new(status, value.to_string())
    }
}

/// One HTTP exchange. `Err` is a network failure (connect, timeout, TLS): its text is the reason.
pub trait Transport: Send + Sync {
    fn send(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<HttpResponse, String>;
}

/// The real transport: one pooled `ureq` agent (TCP+TLS setup paid once per client lifetime).
pub struct UreqTransport {
    agent: ureq::Agent,
}

impl Default for UreqTransport {
    fn default() -> Self {
        let agent = ureq::Agent::config_builder().http_status_as_error(false).build().into();
        Self { agent }
    }
}

impl Transport for UreqTransport {
    fn send(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<HttpResponse, String> {
        // shortcut: one overall deadline per request (httpx applies it per connect/read/write).
        let response = if method == "GET" {
            let mut req = self.agent.get(url);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            req.config().timeout_global(Some(timeout)).build().call()
        } else {
            let mut req = self.agent.post(url);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            req.config().timeout_global(Some(timeout)).build().send(body.unwrap_or_default())
        };
        let response = response.map_err(|e| e.to_string())?;
        let status = response.status().as_u16();
        let body = response.into_body().read_to_string().map_err(|e| e.to_string())?;
        Ok(HttpResponse { status, body })
    }
}

/// A request as the fake saw it.
#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub timeout: Duration,
}

impl Request {
    /// Header value by case-insensitive name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// The body parsed as JSON (`Null` when it is not JSON).
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap_or_default()
    }
}

type Responder = Box<dyn Fn(&Request) -> Result<HttpResponse, String> + Send + Sync>;

/// Offline transport for tests: answers with `responder` and records every request.
pub struct FakeTransport {
    responder: Responder,
    pub requests: Mutex<Vec<Request>>,
}

impl FakeTransport {
    pub fn new(responder: impl Fn(&Request) -> Result<HttpResponse, String> + Send + Sync + 'static) -> Self {
        Self { responder: Box::new(responder), requests: Mutex::new(Vec::new()) }
    }

    /// Every request so far, in order.
    pub fn seen(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}

impl Transport for FakeTransport {
    fn send(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<HttpResponse, String> {
        let request = Request {
            method: method.to_string(),
            url: url.to_string(),
            headers: headers.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
            body: body.unwrap_or_default().to_vec(),
            timeout,
        };
        let answer = (self.responder)(&request);
        self.requests.lock().unwrap().push(request);
        answer
    }
}

impl<T: Transport + ?Sized> Transport for std::sync::Arc<T> {
    fn send(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<HttpResponse, String> {
        (**self).send(method, url, headers, body, timeout)
    }
}

/// httpx's `HTTPStatusError` text, e.g. "Client error '400 Bad Request' for url '…'".
pub(crate) fn status_error(status: u16, url: &str) -> String {
    let kind = match status / 100 {
        1 => "Informational response",
        3 => "Redirect response",
        4 => "Client error",
        5 => "Server error",
        _ => "Invalid status code",
    };
    let reason = ureq::http::StatusCode::from_u16(status).ok().and_then(|s| s.canonical_reason()).unwrap_or("");
    format!(
        "{kind} '{status} {reason}' for url '{url}'\nFor more information check: \
         https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/{status}"
    )
}

/// First `n` characters (Python's `s[:n]`).
pub(crate) fn head(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}
