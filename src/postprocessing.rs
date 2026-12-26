//! Turning frame probabilities into speech segments: a Rust port of NeMo's VAD
//! post-processing (`marblenet/postprocessing.py` from `speech-uk/vad-marblenet`).

use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::features::SAMPLE_RATE;

/// Duration in seconds (10 ms) that [`speech_segments`] adds to every segment's length,
/// reproducing how NeMo writes its RTTM segment table.
pub const UNIT_FRAME_LEN: f32 = 0.01;

/// Settings that control how [`speech_segments`] turns probabilities into segments.
///
/// [`Default::default()`] matches the reference Python implementation
/// (`speech-uk/vad-marblenet`):
///
/// | Field | Default | Raise it to... |
/// |---|---|---|
/// | [`onset`](Self::onset) | `0.3` | require more confidence before speech starts |
/// | [`offset`](Self::offset) | `0.3` | end speech sooner when confidence drops |
/// | [`pad_onset`](Self::pad_onset) | `0.2` s | keep more audio before each segment |
/// | [`pad_offset`](Self::pad_offset) | `0.2` s | keep more audio after each segment |
/// | [`min_duration_on`](Self::min_duration_on) | `0.2` s | drop longer short blips |
/// | [`min_duration_off`](Self::min_duration_off) | `0.3` s | bridge longer pauses |
/// | [`filter_speech_first`](Self::filter_speech_first) | `true` | (see field docs) |
///
/// Setting `offset` below `onset` gives hysteresis: speech starts only above `onset`
/// but continues until the probability falls below `offset`, which avoids flicker
/// around a single threshold.
///
/// The struct is `#[non_exhaustive]` so fields can be added without breaking changes:
/// start from [`Default::default()`] and adjust it with the `with_*` methods or by
/// assigning fields.
///
/// ```
/// use marblenet_vad::PostprocessingConfig;
///
/// let cfg = PostprocessingConfig::default()
///     .with_thresholds(0.5, 0.4)
///     .with_min_durations(0.25, 0.1);
/// assert_eq!(cfg.onset, 0.5);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PostprocessingConfig {
    /// A segment starts at the first frame whose probability is strictly above this.
    pub onset: f32,
    /// An ongoing segment ends at the first frame whose probability is strictly below
    /// this. Usually equal to or lower than [`onset`](Self::onset).
    pub offset: f32,
    /// Seconds added before each segment's start (never before 0). Overlapping padded
    /// segments are merged.
    pub pad_onset: f64,
    /// Seconds added after each segment's end. Overlapping padded segments are merged.
    pub pad_offset: f64,
    /// Segments shorter than this many seconds (after padding) are dropped. `0` keeps all.
    pub min_duration_on: f64,
    /// Pauses between segments shorter than this many seconds are filled, merging the
    /// neighbouring segments. `0` keeps all pauses.
    pub min_duration_off: f64,
    /// Order of the two duration filters. If `true`, short segments are dropped first and
    /// short pauses are filled afterwards, so a blip cannot bridge two segments. If
    /// `false`, pauses are filled first, so nearby blips can merge into a segment long
    /// enough to survive.
    pub filter_speech_first: bool,
}

impl Default for PostprocessingConfig {
    fn default() -> Self {
        Self {
            onset: 0.3,
            offset: 0.3,
            pad_onset: 0.2,
            pad_offset: 0.2,
            min_duration_on: 0.2,
            min_duration_off: 0.3,
            filter_speech_first: true,
        }
    }
}

impl PostprocessingConfig {
    /// Sets the [`onset`](Self::onset) and [`offset`](Self::offset) probability thresholds.
    #[must_use]
    pub const fn with_thresholds(mut self, onset: f32, offset: f32) -> Self {
        self.onset = onset;
        self.offset = offset;
        self
    }

    /// Sets [`pad_onset`](Self::pad_onset) and [`pad_offset`](Self::pad_offset), in seconds.
    #[must_use]
    pub const fn with_padding(mut self, pad_onset: f64, pad_offset: f64) -> Self {
        self.pad_onset = pad_onset;
        self.pad_offset = pad_offset;
        self
    }

    /// Sets [`min_duration_on`](Self::min_duration_on) and
    /// [`min_duration_off`](Self::min_duration_off), in seconds.
    #[must_use]
    pub const fn with_min_durations(mut self, min_duration_on: f64, min_duration_off: f64) -> Self {
        self.min_duration_on = min_duration_on;
        self.min_duration_off = min_duration_off;
        self
    }

    /// Sets [`filter_speech_first`](Self::filter_speech_first).
    #[must_use]
    pub const fn with_filter_speech_first(mut self, filter_speech_first: bool) -> Self {
        self.filter_speech_first = filter_speech_first;
        self
    }
}

/// A detected stretch of speech, in seconds from the start of the audio.
///
/// Produced by [`speech_segments`]. Times are rounded to 4 decimal places, matching the
/// reference implementation's RTTM output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpeechSegment {
    /// Segment start, in seconds from the beginning of the audio.
    pub start: f64,
    /// Segment end, in seconds (`start + duration`).
    pub end: f64,
    /// Segment length, in seconds.
    pub duration: f64,
}

impl SpeechSegment {
    /// The samples this segment covers, in audio of `num_samples` samples at
    /// [`SAMPLE_RATE`]: use it to slice the audio passed to
    /// [`frame_probs`](crate::MarbleNetVad::frame_probs).
    ///
    /// The range is clamped to `0..num_samples`. This matters at the end of the audio:
    /// [`speech_segments`] adds [`pad_offset`](PostprocessingConfig::pad_offset) and
    /// [`UNIT_FRAME_LEN`] after the last speech frame, so a segment of speech that runs to
    /// the end of the recording ends up to about 0.2 s after it, and slicing with the
    /// unclamped times would panic. Times are rounded to the nearest sample.
    ///
    /// # Example
    ///
    /// ```
    /// use marblenet_vad::{speech_segments, PostprocessingConfig, FRAME_LENGTH_IN_SEC};
    ///
    /// // 1 s of audio (50 frames of 20 ms) with speech in the last 0.4 s.
    /// let audio = vec![0.0_f32; 16_000];
    /// let mut probs = vec![0.05_f32; 50];
    /// probs[30..].fill(0.95);
    ///
    /// let segments = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &PostprocessingConfig::default());
    /// assert!(segments[0].end > 1.0); // padded past the end of the audio
    ///
    /// let range = segments[0].sample_range(audio.len());
    /// assert_eq!(range, 6_400..16_000); // 0.6 s - 0.2 s padding, clamped to the end
    /// let speech = &audio[range];
    /// # assert_eq!(speech.len(), 9_600);
    /// ```
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "SAMPLE_RATE is exact in f64; times are clamped to 0 before the cast, and \
                  `as usize` saturates and maps NaN to 0"
    )]
    pub fn sample_range(&self, num_samples: usize) -> Range<usize> {
        let to_sample = |seconds: f64| {
            ((seconds.max(0.0) * SAMPLE_RATE as f64).round() as usize).min(num_samples)
        };
        let start = to_sample(self.start);
        start..to_sample(self.end).max(start)
    }
}

/// Merge overlapping or touching `[start, end]` segments.
pub(crate) fn merge_overlap_segments(mut segments: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    if segments.len() < 2 {
        return segments;
    }
    segments.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let mut merged: Vec<[f32; 2]> = Vec::with_capacity(segments.len());
    merged.push(segments[0]);
    for seg in &segments[1..] {
        let last = merged.last_mut().unwrap();
        if seg[0] <= last[1] {
            if seg[1] > last[1] {
                last[1] = seg[1];
            }
        } else {
            merged.push(*seg);
        }
    }
    merged
}

/// Whether a `[start, end]` segment lasts at least `threshold` seconds.
fn lasts_at_least(seg: [f32; 2], threshold: f64) -> bool {
    f64::from(seg[1] - seg[0]) >= threshold
}

fn filter_short_segments(segments: &[[f32; 2]], threshold: f64) -> Vec<[f32; 2]> {
    segments
        .iter()
        .copied()
        .filter(|&seg| lasts_at_least(seg, threshold))
        .collect()
}

fn get_gap_segments(segments: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if segments.len() < 2 {
        return Vec::new();
    }
    let mut sorted = segments.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
    sorted.windows(2).map(|w| [w[0][1], w[1][0]]).collect()
}

/// First step of [`speech_segments`]: turns frame probabilities into raw `[start, end]`
/// segments in seconds, using hysteresis thresholds and padding.
///
/// - `probs`: probability per frame, e.g. from [`MarbleNetVad::frame_probs`](crate::MarbleNetVad::frame_probs).
/// - `frame_length_in_sec`: duration of one frame ([`FRAME_LENGTH_IN_SEC`](crate::FRAME_LENGTH_IN_SEC)).
/// - `onset`, `offset`, `pad_onset`, `pad_offset`: as in [`PostprocessingConfig`].
///
/// A segment starts at the first frame above `onset` and ends at the first later frame
/// below `offset` (or at the last frame). Padding is then applied and overlapping
/// segments are merged. The result is sorted by start time.
///
/// Most users should call [`speech_segments`]; use this to build a custom pipeline.
///
/// # Example
///
/// ```
/// use marblenet_vad::binarization;
///
/// let probs = [0.1, 0.9, 0.9, 0.1, 0.1];
/// let segments = binarization(&probs, 0.02, 0.5, 0.5, 0.0, 0.0);
/// assert_eq!(segments.len(), 1);
/// let [start, end] = segments[0];
/// assert!((start - 0.02).abs() < 1e-6 && (end - 0.06).abs() < 1e-6);
/// ```
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "frame indices are far below 2^52; segments are f32 to match the NeMo reference"
)]
pub fn binarization(
    probs: &[f32],
    frame_length_in_sec: f64,
    onset: f32,
    offset: f32,
    pad_onset: f64,
    pad_offset: f64,
) -> Vec<[f32; 2]> {
    let mut segments: Vec<[f32; 2]> = Vec::new();
    let mut speech = false;
    let mut start = 0.0_f64;
    let mut last_i = 0usize;

    for (i, &p) in probs.iter().enumerate() {
        last_i = i;
        if speech {
            if p < offset {
                let seg_start = (start - pad_onset).max(0.0);
                let seg_end = (i as f64) * frame_length_in_sec + pad_offset;
                if seg_end > seg_start {
                    segments.push([seg_start as f32, seg_end as f32]);
                }
                start = (i as f64) * frame_length_in_sec;
                speech = false;
            }
        } else if p > onset {
            start = (i as f64) * frame_length_in_sec;
            speech = true;
        }
    }

    if speech {
        let seg_start = (start - pad_onset).max(0.0);
        let seg_end = (last_i as f64) * frame_length_in_sec + pad_offset;
        segments.push([seg_start as f32, seg_end as f32]);
    }

    merge_overlap_segments(segments)
}

/// Second step of [`speech_segments`]: drops segments shorter than `min_duration_on`
/// seconds and fills pauses shorter than `min_duration_off` seconds.
///
/// `segments` are `[start, end]` pairs in seconds, as returned by [`binarization`]. A
/// duration of `0.0` disables that filter. `filter_speech_first` sets the order, as
/// described in [`PostprocessingConfig::filter_speech_first`]. The result is sorted by
/// start time.
///
/// # Example
///
/// ```
/// use marblenet_vad::filtering;
///
/// // Two segments with a 0.1 s pause, plus a 0.05 s blip.
/// let segments = vec![[0.0, 1.0], [1.1, 2.0], [3.0, 3.05]];
/// let filtered = filtering(segments, 0.2, 0.3, true);
/// assert_eq!(filtered, vec![[0.0, 2.0]]);
/// ```
#[must_use]
pub fn filtering(
    mut segments: Vec<[f32; 2]>,
    min_duration_on: f64,
    min_duration_off: f64,
    filter_speech_first: bool,
) -> Vec<[f32; 2]> {
    if segments.is_empty() {
        return segments;
    }

    let fill_short_gaps = |segs: Vec<[f32; 2]>| -> Vec<[f32; 2]> {
        // Gaps shorter than `min_duration_off` become speech. (The Python reference
        // computes this as "all gaps minus the long gaps", which is the same set.)
        let short_gaps: Vec<[f32; 2]> = get_gap_segments(&segs)
            .into_iter()
            .filter(|&gap| !lasts_at_least(gap, min_duration_off))
            .collect();
        let mut combined = segs;
        combined.extend(short_gaps);
        merge_overlap_segments(combined)
    };

    if filter_speech_first {
        if min_duration_on > 0.0 {
            segments = filter_short_segments(&segments, min_duration_on);
        }
        if min_duration_off > 0.0 {
            segments = fill_short_gaps(segments);
        }
    } else {
        if min_duration_off > 0.0 {
            segments = fill_short_gaps(segments);
        }
        if min_duration_on > 0.0 {
            segments = filter_short_segments(&segments, min_duration_on);
        }
    }

    segments
}

/// Turns frame probabilities into speech segments in seconds.
///
/// This is the usual last step after [`MarbleNetVad::frame_probs`](crate::MarbleNetVad::frame_probs):
///
/// 1. [`binarization`]: thresholds with `cfg.onset` / `cfg.offset` and adds padding.
/// 2. [`filtering`]: drops short segments and fills short pauses.
/// 3. Each segment is lengthened by [`UNIT_FRAME_LEN`] (10 ms) and its times are rounded
///    to 4 decimal places.
///
/// The result is sorted by start time and segments do not overlap. It matches
/// `marblenet.postprocessing.speech_segments` from the reference Python implementation,
/// which in turn reproduces NeMo's `generate_vad_segment_table` and RTTM output.
///
/// Pass [`FRAME_LENGTH_IN_SEC`](crate::FRAME_LENGTH_IN_SEC) as `frame_length_in_sec` for
/// probabilities from this crate's models.
///
/// # Example
///
/// ```
/// use marblenet_vad::{speech_segments, PostprocessingConfig, FRAME_LENGTH_IN_SEC};
///
/// // 0.4 s of speech between two silent stretches.
/// let mut probs = vec![0.05_f32; 50];
/// probs[10..30].fill(0.95);
///
/// let cfg = PostprocessingConfig::default().with_padding(0.0, 0.0);
/// let segments = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &cfg);
/// assert_eq!(segments.len(), 1);
/// assert!((segments[0].start - 0.2).abs() < 1e-9);
/// assert!((segments[0].duration - 0.41).abs() < 1e-9); // 0.4 s + 10 ms
/// ```
#[must_use]
pub fn speech_segments(
    probs: &[f32],
    frame_length_in_sec: f64,
    cfg: &PostprocessingConfig,
) -> Vec<SpeechSegment> {
    let segments = binarization(
        probs,
        frame_length_in_sec,
        cfg.onset,
        cfg.offset,
        cfg.pad_onset,
        cfg.pad_offset,
    );
    let mut segments = filtering(
        segments,
        cfg.min_duration_on,
        cfg.min_duration_off,
        cfg.filter_speech_first,
    );
    segments.sort_by(|a, b| a[0].total_cmp(&b[0]));

    segments
        .into_iter()
        .map(|seg| {
            let duration_f32 = seg[1] - seg[0] + UNIT_FRAME_LEN;
            let start = round4(f64::from(seg[0]));
            let duration = round4(f64::from(duration_f32));
            SpeechSegment {
                start,
                end: start + duration,
                duration,
            }
        })
        .collect()
}

fn round4(v: f64) -> f64 {
    format!("{v:.4}").parse::<f64>().unwrap_or(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(start: f64, end: f64) -> SpeechSegment {
        SpeechSegment {
            start,
            end,
            duration: end - start,
        }
    }

    #[test]
    fn sample_range_rounds_to_samples() {
        assert_eq!(segment(0.5, 1.25).sample_range(48_000), 8_000..20_000);
        // Times rounded to 4 decimals still land on the nearest sample.
        assert_eq!(segment(0.1234, 0.5678).sample_range(48_000), 1_974..9_085);
    }

    #[test]
    fn sample_range_is_clamped_to_the_audio() {
        // Ends past the audio: clamped.
        assert_eq!(segment(0.5, 1.21).sample_range(16_000), 8_000..16_000);
        // Starts past the audio: empty, at the end.
        assert_eq!(segment(2.0, 2.5).sample_range(16_000), 16_000..16_000);
        // Negative or NaN times count as 0; the range is never inverted.
        assert_eq!(segment(-1.0, 0.5).sample_range(16_000), 0..8_000);
        assert_eq!(segment(f64::NAN, f64::NAN).sample_range(16_000), 0..0);
        assert_eq!(segment(0.5, 0.25).sample_range(16_000), 8_000..8_000);
        // No audio.
        assert_eq!(segment(0.0, 1.0).sample_range(0), 0..0);
    }

    #[test]
    fn speech_segments_can_be_sliced_out_of_the_audio() {
        // Speech up to the last frame: the padded segment ends after the audio.
        let audio = vec![0.0_f32; 16_000];
        let mut probs = vec![0.05_f32; 50];
        probs[30..].fill(0.95);
        for seg in speech_segments(
            &probs,
            crate::FRAME_LENGTH_IN_SEC,
            &PostprocessingConfig::default(),
        ) {
            assert!(seg.end > 1.0, "{seg:?} ends inside the 1 s of audio");
            let range = seg.sample_range(audio.len());
            assert_eq!(audio[range].len(), 9_600);
        }
    }
}
