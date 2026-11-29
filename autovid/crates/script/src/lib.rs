//! The script stage of `AutoVid` (port of the Python app's `script.py` and `check.py`):
//!
//! - [`script`]: transcripts + scene descriptions → the continuity of a food vlog, as an EDL
//!   ([`script::write_script`]).
//! - [`check`]: the EDL lint ([`check::check_edl`]): footage that plays twice, look-alike shots,
//!   food share, timelapse overuse, mixed formats.

pub mod check;
pub mod script;

pub use check::{Finding, check_edl};
pub use script::{fingerprint, write_script};

/// Python's `round(x, ndigits)`: the exact binary value rounded half-to-even, as Rust's float
/// formatting does.
pub(crate) fn py_round(x: f64, ndigits: usize) -> f64 {
    format!("{x:.ndigits$}").parse().unwrap_or(x)
}

#[cfg(test)]
mod tests {
    use super::py_round;

    #[test]
    fn rounds_like_python() {
        // Python: round(0.5)=0, round(2.5)=2, round(0.25, 1)=0.2, round(2.675, 2)=2.67, round(1.0005, 3)=1.0
        assert_eq!(py_round(0.5, 0), 0.0);
        assert_eq!(py_round(2.5, 0), 2.0);
        assert_eq!(py_round(0.25, 1), 0.2);
        assert_eq!(py_round(2.675, 2), 2.67);
        assert_eq!(py_round(1.0005, 3), 1.0);
        assert_eq!(py_round(16.0004, 3), 16.0);
        assert_eq!(format!("{:.0}", 30.5), "30"); // Python f"{30.5:.0f}" == "30"
    }
}
