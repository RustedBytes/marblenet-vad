//! Log-mel feature extraction: a Rust/ndarray port of NeMo's `AudioToMelSpectrogramPreprocessor` (inference mode),
//! matching `marblenet/features.py` from `speech-uk/vad-marblenet`.
//!
//! Configuration: 16 kHz mono audio, 25 ms symmetric Hann window (400 samples),
//! 10 ms hop (160 samples), 512-point FFT, 80 Slaney mel bands, pre-emphasis 0.97,
//! `ln(mel + 2^-24)`, no feature normalization, `pad_to = 2`.

use std::f64::consts::PI;
use std::sync::OnceLock;

use ndarray::Array2;
use realfft::RealFftPlanner;

/// Sample rate the model expects, in Hz. Resample other audio to this rate first.
pub const SAMPLE_RATE: usize = 16_000;
/// FFT size in samples (32 ms at 16 kHz), giving `N_FFT / 2 + 1 = 257` frequency bins.
pub const N_FFT: usize = 512;
/// Analysis window length in samples (25 ms at 16 kHz). The symmetric Hann window is
/// centered in the [`N_FFT`]-sample frame.
pub const WIN_LENGTH: usize = 400;
/// Hop between feature frames in samples (10 ms at 16 kHz). The model's output frames
/// are two hops long ([`FRAME_LENGTH_IN_SEC`](crate::FRAME_LENGTH_IN_SEC)).
pub const HOP_LENGTH: usize = 160;
/// Number of mel bands, i.e. rows of the feature matrix and the model's input channels.
pub const N_MELS: usize = 80;
/// Pre-emphasis coefficient: `y[n] = x[n] - PREEMPH * x[n - 1]`, which boosts high
/// frequencies before the spectrogram.
pub const PREEMPH: f32 = 0.97;
/// Value (`2^-24`) added to mel power before the natural log, so silence maps to
/// `ln(2^-24) ≈ -16.64` instead of negative infinity.
pub const LOG_GUARD: f32 = 1.0 / 16_777_216.0;
/// [`log_mel_spectrogram`] pads its time axis with zero columns to a multiple of this.
pub const PAD_TO: usize = 2;

const WINDOW_OFFSET: usize = (N_FFT - WIN_LENGTH) / 2;
const N_BINS: usize = N_FFT / 2 + 1;

fn hz_to_mel(freq: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if freq >= min_log_hz {
        min_log_mel + (freq.max(1e-10) / min_log_hz).ln() / logstep
    } else {
        freq / f_sp
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_sp * mel
    }
}

/// Computes a Slaney-style mel filterbank matrix of shape `[n_mels, n_fft / 2 + 1]`.
///
/// Row `m` holds the weights that sum FFT power bins into mel band `m`: triangular
/// filters on the Slaney mel scale (linear below 1 kHz, logarithmic above), each
/// normalized to unit area. This is the same matrix as
/// `librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, norm="slaney")`.
///
/// - `sr`: sample rate in Hz.
/// - `n_fft`: FFT size in samples.
/// - `n_mels`: number of bands.
/// - `fmin` / `fmax`: lowest and highest frequency in Hz; `fmax = None` means `sr / 2`.
///
/// [`log_mel_spectrogram`] uses `mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, 0.0, None)`
/// internally; you only need this function to build or inspect features yourself.
///
/// # Example
///
/// ```
/// use marblenet_vad::{mel_filterbank, N_FFT, N_MELS, SAMPLE_RATE};
///
/// let fb = mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, 0.0, None);
/// assert_eq!(fb.dim(), (80, 257));
/// assert!(fb.iter().all(|&w| w >= 0.0));
/// ```
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "sample rates, FFT sizes and band counts are far below 2^52; the matrix is f32 like librosa's"
)]
pub fn mel_filterbank(
    sr: usize,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
) -> Array2<f32> {
    let sr_f = sr as f64;
    let fmax = fmax.unwrap_or(sr_f / 2.0);
    let n_bins = n_fft / 2 + 1;

    let fftfreqs: Vec<f64> = (0..n_bins)
        .map(|k| (k as f64) * sr_f / (n_fft as f64))
        .collect();

    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let n_points = n_mels + 2;
    let mel_f: Vec<f64> = (0..n_points)
        .map(|i| {
            let t = (i as f64) / ((n_points - 1) as f64);
            mel_to_hz(mel_min + t * (mel_max - mel_min))
        })
        .collect();

    let mut weights = Array2::<f32>::zeros((n_mels, n_bins));
    for m in 0..n_mels {
        let f_left = mel_f[m];
        let f_center = mel_f[m + 1];
        let f_right = mel_f[m + 2];
        let d_lower = f_center - f_left;
        let d_upper = f_right - f_center;
        let enorm = 2.0 / (f_right - f_left);

        for (b, &freq) in fftfreqs.iter().enumerate() {
            let lower = (freq - f_left) / d_lower;
            let upper = (f_right - freq) / d_upper;
            let w = lower.min(upper).max(0.0) * enorm;
            weights[(m, b)] = w as f32;
        }
    }
    weights
}

struct CachedFilterbank {
    window: [f32; WIN_LENGTH],
    /// Sparse per-mel-filter non-zero bin range: `(lo_bin, weights_for_bins)`
    mel_sparse: Vec<(usize, Vec<f32>)>,
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "window indices are below 400; the window is f32 like NeMo's"
)]
fn cached_fb() -> &'static CachedFilterbank {
    static CACHE: OnceLock<CachedFilterbank> = OnceLock::new();
    CACHE.get_or_init(|| {
        // Symmetric Hann window matching `np.hanning(WIN_LENGTH)` / `torch.hann_window(400, periodic=False)`.
        let mut window = [0.0_f32; WIN_LENGTH];
        let denom = (WIN_LENGTH - 1) as f64;
        for (i, w) in window.iter_mut().enumerate() {
            *w = (0.5 - 0.5 * (2.0 * PI * (i as f64) / denom).cos()) as f32;
        }

        let fb = mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, 0.0, None);
        let mut mel_sparse = Vec::with_capacity(N_MELS);
        for m in 0..N_MELS {
            let row = fb.row(m);
            let mut lo = N_BINS;
            let mut hi = 0;
            for (b, &v) in row.iter().enumerate() {
                if v > 0.0 {
                    lo = lo.min(b);
                    hi = hi.max(b + 1);
                }
            }
            if lo < hi {
                mel_sparse.push((lo, row.slice(ndarray::s![lo..hi]).to_vec()));
            } else {
                mel_sparse.push((0, Vec::new()));
            }
        }

        CachedFilterbank { window, mel_sparse }
    })
}

/// Returns how many valid feature frames (columns) [`log_mel_spectrogram`] produces for
/// `num_samples` samples.
///
/// This is NeMo's sequence length, `num_samples / HOP_LENGTH` rounded down: one frame
/// fewer than a centered STFT would give. The model then outputs
/// `get_seq_len(n).div_ceil(2)` probabilities.
///
/// # Example
///
/// ```
/// use marblenet_vad::get_seq_len;
///
/// assert_eq!(get_seq_len(16_000), 100); // 1 s -> 100 frames of 10 ms
/// assert_eq!(get_seq_len(159), 0); // shorter than one hop
/// ```
#[inline]
#[must_use]
pub fn get_seq_len(num_samples: usize) -> usize {
    (num_samples + 2 * (N_FFT / 2) - N_FFT) / HOP_LENGTH
}

/// Computes the model's input features: an 80-band log-mel spectrogram of 16 kHz mono
/// audio, matching NVIDIA NeMo's `AudioToMelSpectrogramPreprocessor` in inference mode.
///
/// Steps: pre-emphasis ([`PREEMPH`]), zero-padding by `N_FFT / 2` on both sides
/// (centered frames), a 25 ms symmetric Hann window every 10 ms, a 512-point real FFT,
/// power spectrum, the [`mel_filterbank`], and `ln(mel + LOG_GUARD)`. No per-feature
/// normalization is applied.
///
/// Returns `(features, seq_len)`:
/// - `features` has shape `[N_MELS, T_padded]`, one column per 10 ms hop. `T_padded`
///   is rounded up to a multiple of [`PAD_TO`].
/// - `seq_len` ([`get_seq_len`]) is the number of valid columns. Columns `seq_len..`
///   are zero and must be sliced off before calling [`MarbleNetVad::forward`](crate::MarbleNetVad::forward).
///
/// [`MarbleNetVad::frame_probs`](crate::MarbleNetVad::frame_probs) calls this for you;
/// use it directly to cache, inspect or modify features.
///
/// # Panics
///
/// Never: the only check is that the FFT buffers match the FFT plan, and both are
/// created together inside this function.
///
/// # Example
///
/// ```
/// use marblenet_vad::{log_mel_spectrogram, N_MELS};
///
/// let audio = vec![0.0_f32; 16_000]; // 1 s
/// let (features, seq_len) = log_mel_spectrogram(&audio);
/// assert_eq!(seq_len, 100);
/// assert_eq!(features.nrows(), N_MELS);
///
/// // Valid part, ready for `MarbleNetVad::forward`:
/// let valid = features.slice(marblenet_vad::ndarray::s![.., ..seq_len]);
/// assert_eq!(valid.ncols(), 100);
/// ```
#[must_use]
pub fn log_mel_spectrogram(audio: &[f32]) -> (Array2<f32>, usize) {
    let seq_len = get_seq_len(audio.len());
    let pad = N_FFT / 2;

    // Pre-emphasis written directly into the zero-padded centered-STFT buffer.
    let mut xp = vec![0.0_f32; audio.len() + 2 * pad];
    if !audio.is_empty() {
        let y = &mut xp[pad..pad + audio.len()];
        y[0] = audio[0];
        for i in 1..audio.len() {
            y[i] = audio[i] - PREEMPH * audio[i - 1];
        }
    }

    let n_frames = 1 + (xp.len() - N_FFT) / HOP_LENGTH;
    let rem = n_frames % PAD_TO;
    let t_padded = if rem == 0 {
        n_frames
    } else {
        n_frames + (PAD_TO - rem)
    };

    let mut feats = Array2::<f32>::zeros((N_MELS, t_padded));
    let cache = cached_fb();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut power = [0.0_f32; N_BINS];

    // Only frames `< seq_len` are kept (columns `seq_len..` are zeroed out).
    let active_frames = n_frames.min(seq_len);
    for t in 0..active_frames {
        let start = WINDOW_OFFSET + t * HOP_LENGTH;
        let frame = &xp[start..start + WIN_LENGTH];

        // Place windowed 400 samples at the start of the 512-sample FFT buffer:
        // circular shift only affects phase, not power spectrum.
        for i in 0..WIN_LENGTH {
            fft_in[i] = frame[i] * cache.window[i];
        }
        fft_in[WIN_LENGTH..N_FFT].fill(0.0);

        r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut scratch)
            .expect("realfft buffer lengths match plan");

        for (p, c) in power.iter_mut().zip(fft_out.iter()) {
            *p = c.re * c.re + c.im * c.im;
        }

        for (m, (lo, weights)) in cache.mel_sparse.iter().enumerate() {
            let mut acc = 0.0_f32;
            let p_slice = &power[*lo..*lo + weights.len()];
            for (&pv, &wv) in p_slice.iter().zip(weights.iter()) {
                acc += pv * wv;
            }
            feats[(m, t)] = (acc + LOG_GUARD).ln();
        }
    }

    (feats, seq_len)
}
