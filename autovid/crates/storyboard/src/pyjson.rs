//! Indented JSON as the Python app writes it into prompts: `json.dumps(x, indent=1)` (ASCII-escaped,
//! Python float repr) and pydantic's `model_dump_json(indent=1)` (raw UTF-8). The compact
//! `json.dumps(x)` is [`autovid_llm::py_json_dumps`].

use std::io::{self, Write};

use serde::Serialize;
use serde_json::ser::{Formatter, PrettyFormatter};

struct PyIndent {
    level: usize,
    has_value: bool,
}

impl PyIndent {
    fn newline<W: ?Sized + Write>(&self, w: &mut W, sep: &[u8]) -> io::Result<()> {
        w.write_all(sep)?;
        w.write_all(&b" ".repeat(self.level))
    }
}

impl Formatter for PyIndent {
    fn begin_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.level += 1;
        self.has_value = false;
        w.write_all(b"[")
    }

    fn end_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.level -= 1;
        if self.has_value {
            self.newline(w, b"\n")?;
        }
        w.write_all(b"]")
    }

    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.newline(w, if first { b"\n" } else { b",\n" })
    }

    fn end_array_value<W: ?Sized + Write>(&mut self, _w: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.level += 1;
        self.has_value = false;
        w.write_all(b"{")
    }

    fn end_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.level -= 1;
        if self.has_value {
            self.newline(w, b"\n")?;
        }
        w.write_all(b"}")
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }

    fn end_object_value<W: ?Sized + Write>(&mut self, _w: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn write_string_fragment<W: ?Sized + Write>(&mut self, w: &mut W, fragment: &str) -> io::Result<()> {
        for c in fragment.chars() {
            if (' '..='~').contains(&c) {
                w.write_all(&[c as u8])?;
            } else {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    write!(w, "\\u{u:04x}")?;
                }
            }
        }
        Ok(())
    }

    fn write_f64<W: ?Sized + Write>(&mut self, w: &mut W, v: f64) -> io::Result<()> {
        w.write_all(py_float_repr(v).as_bytes())
    }
}

/// `repr(float)`: shortest round-trip digits; scientific below 1e-4 or from 1e16.
fn py_float_repr(v: f64) -> String {
    let sci = format!("{v:e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if (-4..16).contains(&exp) {
        let fixed = v.to_string();
        if fixed.contains('.') { fixed } else { fixed + ".0" }
    } else {
        format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// `json.dumps(value, indent=1)`.
pub(crate) fn dumps_indent<T: Serialize + ?Sized>(value: &T) -> String {
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, PyIndent { level: 0, has_value: false });
    value.serialize(&mut ser).expect("JSON serialization");
    String::from_utf8(out).expect("ASCII output")
}

/// pydantic `model_dump_json(indent=1)`.
pub(crate) fn model_dump_indent<T: Serialize + ?Sized>(value: &T) -> String {
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, PrettyFormatter::with_indent(b" "));
    value.serialize(&mut ser).expect("JSON serialization");
    String::from_utf8(out).expect("UTF-8 output")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_indent_1() {
        // json.dumps({"a": [1, 2.0, {}], "b": [], "c": {"d": "é"}}, indent=1)
        let v = serde_json::json!({"a": [1, 2.0, {}], "b": [], "c": {"d": "é"}});
        assert_eq!(dumps_indent(&v), "{\n \"a\": [\n  1,\n  2.0,\n  {}\n ],\n \"b\": [],\n \"c\": {\n  \"d\": \"\\u00e9\"\n }\n}");
    }
}
