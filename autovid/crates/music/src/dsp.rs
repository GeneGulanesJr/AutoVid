//! The parts of librosa 1.0 that `music.py` uses, ported to match its numbers: the log-power mel
//! spectral-flux onset envelope (`onset.onset_strength`), the autocorrelation tempo estimate with
//! the log-normal prior around 120 BPM (`feature.tempo`), the Ellis (2007) dynamic-programming
//! beat tracker (`beat.beat_track`, tightness 100, trim on) and the RMS envelope (`feature.rms`).
//! Defaults throughout: `n_fft` 2048, hop 512, 128 Slaney mel bands up to sr/2, centred frames.

use std::f64::consts::PI;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

pub const HOP: usize = 512;
const N_FFT: usize = 2048;
const N_MELS: usize = 128;

/// Periodic Hann window (scipy `get_window("hann", n, fftbins=True)`).
fn hann(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()).collect()
}

const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;

fn logstep() -> f64 {
    6.4f64.ln() / 27.0
}

fn hz_to_mel(f: f64) -> f64 {
    if f >= MIN_LOG_HZ { MIN_LOG_MEL + (f / MIN_LOG_HZ).ln() / logstep() } else { f / F_SP }
}

fn mel_to_hz(m: f64) -> f64 {
    if m >= MIN_LOG_MEL { MIN_LOG_HZ * (logstep() * (m - MIN_LOG_MEL)).exp() } else { F_SP * m }
}

/// `filters.mel(sr, n_fft=2048, n_mels=128, fmax=sr/2)` with Slaney norm, each band kept as
/// (first FFT bin, weights) since the triangles are narrow.
fn mel_filters(sr: f64) -> Vec<(usize, Vec<f64>)> {
    let n_bins = N_FFT / 2 + 1;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr / 2.0));
    let mel_f: Vec<f64> =
        (0..N_MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64)).collect();
    (0..N_MELS)
        .map(|i| {
            let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
            let w: Vec<f64> = (0..n_bins)
                .map(|b| {
                    let f = b as f64 * sr / N_FFT as f64;
                    let lower = -(mel_f[i] - f) / (mel_f[i + 1] - mel_f[i]);
                    let upper = (mel_f[i + 2] - f) / (mel_f[i + 2] - mel_f[i + 1]);
                    lower.min(upper).max(0.0) * enorm
                })
                .collect();
            let first = w.iter().position(|&x| x > 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&x| x > 0.0).map_or(first, |l| l + 1);
            (first, w[first..last].to_vec())
        })
        .collect()
}

/// `power_to_db(melspectrogram(y))`: frames × 128 bands, ref 1.0, amin 1e-10, `top_db` 80.
pub fn log_mel(y: &[f32], sr: f64) -> Vec<Vec<f64>> {
    let n_frames = 1 + y.len() / HOP;
    let mut padded = vec![0.0f64; N_FFT / 2];
    padded.extend(y.iter().map(|&v| f64::from(v)));
    padded.resize(padded.len() + N_FFT / 2 + N_FFT, 0.0);
    let window = hann(N_FFT);
    let filters = mel_filters(sr);
    let fft = FftPlanner::new().plan_fft_forward(N_FFT);
    let mut buf = vec![Complex::new(0.0, 0.0); N_FFT];
    let mut power = vec![0.0f64; N_FFT / 2 + 1];
    let mut out = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let frame = &padded[t * HOP..t * HOP + N_FFT];
        for ((c, &x), &w) in buf.iter_mut().zip(frame).zip(&window) {
            *c = Complex::new(x * w, 0.0);
        }
        fft.process(&mut buf);
        for (p, c) in power.iter_mut().zip(&buf) {
            *p = c.norm_sqr();
        }
        out.push(
            filters
                .iter()
                .map(|(first, w)| {
                    let m: f64 = w.iter().zip(&power[*first..]).map(|(a, b)| a * b).sum();
                    10.0 * m.max(1e-10).log10()
                })
                .collect::<Vec<f64>>(),
        );
    }
    let top = out.iter().flatten().copied().fold(f64::MIN, f64::max) - 80.0;
    for v in out.iter_mut().flatten() {
        *v = v.max(top);
    }
    out
}

fn median(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    v.sort_unstable_by(f64::total_cmp);
    if n % 2 == 1 { v[n / 2] } else { f64::midpoint(v[n / 2 - 1], v[n / 2]) }
}

/// `onset_strength(S=log_mel)`: band-aggregated positive flux, lag 1, shifted 3 frames
/// (lag + `n_fft` / (2 hop)) for centring, same length as the spectrogram.
pub fn onset_strength(s: &[Vec<f64>], use_median: bool) -> Vec<f64> {
    let n = s.len();
    let mut out = vec![0.0; n];
    let mut diff = vec![0.0; N_MELS];
    for t in 3..n {
        let (cur, prev) = (&s[t - 2], &s[t - 3]);
        for ((d, a), b) in diff.iter_mut().zip(cur).zip(prev) {
            *d = (a - b).max(0.0);
        }
        out[t] = if use_median { median(&mut diff) } else { diff.iter().sum::<f64>() / N_MELS as f64 };
    }
    out
}

/// `feature.tempo(onset_envelope, sr)`: mean over time of the max-normalised, Hann-windowed local
/// autocorrelation (8 s window), weighted by a log2-normal prior at 120 BPM (σ 1 octave), < 320 BPM.
pub fn tempo(onset: &[f64], sr: f64) -> f64 {
    let win = (8.0 * sr).floor() as usize / HOP;
    let pad = win / 2;
    let n = onset.len();
    let (first, last) = (onset[0], onset[n - 1]);
    let mut padded: Vec<f64> = (0..pad).map(|i| first * i as f64 / pad as f64).collect();
    padded.extend_from_slice(onset);
    padded.extend((0..pad).map(|j| last * (pad - 1 - j) as f64 / pad as f64));
    padded.resize(n + win, 0.0);

    let window = hann(win);
    let size = (2 * win - 1).next_power_of_two();
    let mut planner = FftPlanner::new();
    let (fwd, inv) = (planner.plan_fft_forward(size), planner.plan_fft_inverse(size));
    let mut buf = vec![Complex::new(0.0, 0.0); size];
    let mut tg = vec![0.0f64; win];
    for t in 0..n {
        for (k, c) in buf.iter_mut().enumerate() {
            *c = Complex::new(if k < win { padded[t + k] * window[k] } else { 0.0 }, 0.0);
        }
        fwd.process(&mut buf);
        for c in &mut buf {
            *c = Complex::new(c.norm_sqr(), 0.0);
        }
        inv.process(&mut buf);
        let ac: Vec<f64> = buf[..win].iter().map(|c| c.re / size as f64).collect();
        let peak = ac.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = if peak < f64::MIN_POSITIVE { 1.0 } else { peak };
        for (g, a) in tg.iter_mut().zip(&ac) {
            *g += a / scale;
        }
    }
    let frame_rate = sr / HOP as f64;
    let mut best = (f64::NEG_INFINITY, 0usize);
    for (k, g) in tg.iter().enumerate().skip(1) {
        let bpm = 60.0 * frame_rate / k as f64;
        if bpm >= 320.0 {
            continue;
        }
        let score = (1e6 * g / n as f64).ln_1p() - 0.5 * (bpm.log2() - 120f64.log2()).powi(2);
        if score > best.0 {
            best = (score, k);
        }
    }
    if best.1 == 0 { 0.0 } else { 60.0 * frame_rate / best.1 as f64 }
}

/// `beat.beat_track(onset_envelope, sr)`: (tempo, beat frame indices). No onsets → (0, []).
pub fn beat_track(onset: &[f64], sr: f64) -> (f64, Vec<usize>) {
    if onset.iter().all(|&v| v == 0.0) {
        return (0.0, Vec::new());
    }
    let bpm = tempo(onset, sr);
    let fpb = (sr / HOP as f64 * 60.0 / bpm).round_ties_even();
    let n = onset.len();

    let mean = onset.iter().sum::<f64>() / n as f64;
    let std = (onset.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0).max(1.0)).sqrt();
    let norm: Vec<f64> = onset.iter().map(|v| v / (std + f64::from(f32::MIN_POSITIVE))).collect();

    // Same-mode convolution with a Gaussian of ±fpb; librosa's bounds skip onset[0] (kept as is).
    let f = fpb as isize;
    let window: Vec<f64> = (-f..=f).map(|j| (-0.5 * (j as f64 * 32.0 / fpb).powi(2)).exp()).collect();
    let kk = window.len() as isize;
    let half = kk / 2;
    let ni = n as isize;
    let localscore: Vec<f64> = (0..ni)
        .map(|i| {
            ((i + half - ni + 1).max(0)..(i + half).min(kk))
                .map(|k| window[k as usize] * norm[(i + half - k) as usize])
                .sum()
        })
        .collect();

    // Dynamic program.
    let tightness = 100.0;
    let thresh = 0.01 * localscore.iter().copied().fold(f64::MIN, f64::max);
    let mut backlink = vec![-1isize; n];
    let mut cumscore = vec![0.0f64; n];
    let mut first_beat = true;
    let reach = (fpb / 2.0).round_ties_even() as isize;
    let stop = -2 * f - 1;
    for i in 0..ni {
        let mut best_score = f64::NEG_INFINITY;
        let mut beat_location = -1isize;
        let mut loc = i - reach;
        while loc > i + stop && loc >= 0 {
            let score = cumscore[loc as usize] - tightness * (((i - loc) as f64).ln() - fpb.ln()).powi(2);
            if score > best_score {
                best_score = score;
                beat_location = loc;
            }
            loc -= 1;
        }
        let score_i = localscore[i as usize];
        cumscore[i as usize] = if beat_location >= 0 { score_i + best_score } else { score_i };
        if first_beat && score_i < thresh {
            backlink[i as usize] = -1;
        } else {
            backlink[i as usize] = beat_location;
            first_beat = false;
        }
    }

    // Last beat: the last local max of cumscore at least half the median local-max score.
    let is_max = |k: usize| {
        let left = if k == 0 { cumscore[0] } else { cumscore[k - 1] };
        let right = if k + 1 == n { cumscore[k] } else { cumscore[k + 1] };
        cumscore[k] > left && cumscore[k] >= right
    };
    let mut maxima: Vec<f64> = (0..n).filter(|&k| is_max(k)).map(|k| cumscore[k]).collect();
    let threshold = 0.5 * median(&mut maxima);
    let tail = (0..n).rev().find(|&k| is_max(k) && cumscore[k] >= threshold).unwrap_or(n - 1);
    let mut beats = vec![false; n];
    let mut k = tail as isize;
    while k >= 0 {
        beats[k as usize] = true;
        k = backlink[k as usize];
    }

    // Trim: drop frames at both ends whose local score is under half the RMS of the
    // Hann-smoothed beat scores.
    let on_beats: Vec<f64> = (0..n).filter(|&k| beats[k]).map(|k| localscore[k]).collect();
    let w = [0.0, 0.5, 1.0, 0.5, 0.0];
    let full: Vec<f64> = (0..on_beats.len() + w.len() - 1)
        .map(|m| (0..w.len()).filter(|&j| m >= j && m - j < on_beats.len()).map(|j| w[j] * on_beats[m - j]).sum())
        .collect();
    let smooth = &full[2..full.len().min(n + 2)];
    let trim = 0.5 * (smooth.iter().map(|v| v * v).sum::<f64>() / smooth.len() as f64).sqrt();
    let mut k = 0;
    while k < n && localscore[k] <= trim {
        beats[k] = false;
        k += 1;
    }
    let mut k = n;
    while k > 0 && localscore[k - 1] <= trim {
        beats[k - 1] = false;
        k -= 1;
    }
    (bpm, (0..n).filter(|&k| beats[k]).collect())
}

/// `feature.rms(y, frame_length=2048, hop_length=512)`, zero-padded and centred.
pub fn rms(y: &[f32]) -> Vec<f64> {
    let n_frames = 1 + y.len() / HOP;
    let half = N_FFT / 2;
    let mut cum = vec![0.0f64; half + y.len() + half + 1];
    for (i, v) in y.iter().enumerate() {
        cum[half + i + 1] = f64::from(*v).powi(2);
    }
    for i in 1..cum.len() {
        cum[i] += cum[i - 1];
    }
    (0..n_frames).map(|t| ((cum[t * HOP + N_FFT] - cum[t * HOP]) / N_FFT as f64).max(0.0).sqrt()).collect()
}
