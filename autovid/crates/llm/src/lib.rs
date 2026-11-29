//! `AutoVid`'s model clients (port of the Python app's `vlm.py`, `d1.py`, `_tool_shapes.py`,
//! `decisions.py`):
//!
//! - [`vlm::VlmClient`]: the OpenAI-compatible chat API (window analysis, text completions,
//!   `ask_json`); implements [`autovid_core::AskJson`].
//! - [`d1`]: the seven decision tools answered by Liquid's hosted d1 `systemone` API.
//! - [`shapes`]: the tools' output shapes, range-checked.
//! - [`decisions::DecisionClient`]: every pipeline decision, in `auto` / `d1` / `heuristic` mode,
//!   logged to the `decisions` table.
//!
//! HTTP goes through [`http::Transport`] so tests run offline with [`http::FakeTransport`].

pub mod d1;
pub mod decisions;
pub mod http;
mod pyjson;
pub mod shapes;
pub mod vlm;

pub use decisions::{DecisionClient, DecisionError, ToolCaller};
pub use http::{FakeTransport, HttpResponse, Transport, UreqTransport};
pub use pyjson::dumps as py_json_dumps;
pub use vlm::{VlmClient, WindowAnalysis};
