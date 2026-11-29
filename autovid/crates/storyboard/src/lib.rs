//! `AutoVid`'s planning stages (port of the Python app's `storyboard.py`, `storyboard_doc.py`,
//! `agent.py`, `planner.py` and the validation half of `edl.py`):
//!
//! - [`storyboard`]: deterministic selection from the accepted-segment catalog → EDL.
//! - [`doc`]: storyboard documents (versions, scenes, script beats, stale marking, compile → EDL).
//! - [`agent`]: the LLM storyboard agent with its catalog gate, one repair round and the
//!   deterministic planner fallback.
//! - [`planner`]: the music-driven planner (section roles, beat-aligned slots, d1 review/mood).
//! - [`validate`]: EDL validation (errors block rendering, warnings do not).

pub mod agent;
pub mod doc;
pub mod planner;
mod pyjson;
pub mod storyboard;
pub mod validate;

use serde_json::Value;

/// Python's `round(x, n)`: correctly rounded decimal, ties to even.
pub(crate) fn py_round(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

/// Python's `repr(str)`, as error messages quote ids.
pub(crate) fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// Python's `repr(list_of_str)`.
pub(crate) fn py_list_repr(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|s| py_repr(s)).collect::<Vec<_>>().join(", "))
}

/// Python's `str(x)` for a JSON value.
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_rounding_and_repr() {
        assert_eq!(py_round(0.125, 2), 0.12); // exact tie → even
        assert_eq!(py_round(2.675, 2), 2.67); // binary value is below the tie
        assert_eq!(py_round(1.0005, 3), 1.0);
        assert_eq!(py_repr("s1"), "'s1'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_list_repr(&["a".into(), "b".into()]), "['a', 'b']");
    }
}
