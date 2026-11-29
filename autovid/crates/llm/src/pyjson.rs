//! Python's `json.dumps` text (ASCII-escaped, Python float repr), so audit rows and d1 state
//! strings read the same as the Python app's.

use std::io;

use serde::Serialize;
use serde_json::ser::Formatter;

struct PyFormatter {
    compact: bool,
}

impl Formatter for PyFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(if self.compact { b"," } else { b", " }) }
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(if self.compact { b":" } else { b": " })
    }

    fn write_string_fragment<W: ?Sized + io::Write>(&mut self, w: &mut W, fragment: &str) -> io::Result<()> {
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

    fn write_f64<W: ?Sized + io::Write>(&mut self, w: &mut W, v: f64) -> io::Result<()> {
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

/// `json.dumps(value)` (`compact` = `separators=(",", ":")`).
pub fn dumps<T: Serialize + ?Sized>(value: &T, compact: bool) -> String {
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, PyFormatter { compact });
    // Serializing plain data into a Vec cannot fail.
    value.serialize(&mut ser).expect("JSON serialization");
    String::from_utf8(out).expect("ASCII output")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_json_dumps() {
        let v = serde_json::json!({"a": [1, 2.0, 0.00001, 1e16, 1e15, -0.5], "b": "é\u{7f}\n\"", "c": null});
        assert_eq!(
            dumps(&v, false),
            r#"{"a": [1, 2.0, 1e-05, 1e+16, 1000000000000000.0, -0.5], "b": "BSu00e9\u007f\n\"", "c": null}"#.replace("BS", "\\")
        );
        assert_eq!(dumps(&serde_json::json!({"x": [1, 0.1]}), true), r#"{"x":[1,0.1]}"#);
        assert_eq!(dumps(&"\u{1f600}", false), r#""BSud83dBSude00""#.replace("BS", "\\"));
    }
}
