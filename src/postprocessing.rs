//! Rust port of NeMo's VAD post-processing (`marblenet/postprocessing.py` from
//! `speech-uk/vad-marblenet`).

use serde::{Deserialize, Serialize};

/// Duration NeMo adds to every segment when writing the RTTM table (10 ms).
pub const UNIT_FRAME_LEN: f32 = 0.01;

/// Post-processing thresholds and durations.
///
/// [`Default::default()`] matches the defaults used by the `speech-uk/vad-marblenet` Space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostprocessingConfig {
    /// Onset probability threshold for starting a speech segment.
    pub onset: f32,
    /// Offset probability threshold for ending a speech segment.
    pub offset: f32,
    /// Padding (seconds) added before each speech segment.
    pub pad_onset: f64,
    /// Padding (seconds) added after each speech segment.
    pub pad_offset: f64,
    /// Minimum speech segment duration (seconds); shorter segments are dropped.
    pub min_duration_on: f64,
    /// Minimum non-speech gap duration (seconds); shorter gaps are filled/merged.
    pub min_duration_off: f64,
    /// If `true`, drop short speech segments before filling short non-speech gaps.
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

/// Detected speech interval in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeechSegment {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

/// Merge overlapping or touching `[start, end]` segments.
pub fn merge_overlap_segments(mut segments: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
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

fn filter_short_segments(segments: &[[f32; 2]], threshold: f64) -> Vec<[f32; 2]> {
    segments
        .iter()
        .copied()
        .filter(|seg| ((seg[1] - seg[0]) as f64) >= threshold)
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

fn remove_segments(original: Vec<[f32; 2]>, to_remove: &[[f32; 2]]) -> Vec<[f32; 2]> {
    original
        .into_iter()
        .filter(|seg| !to_remove.iter().any(|r| r[0] == seg[0] && r[1] == seg[1]))
        .collect()
}

/// Hysteresis thresholding of frame probabilities into merged `[start, end]` segments.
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

/// Remove short speech segments and fill short non-speech gaps.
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
        let gaps = get_gap_segments(&segs);
        let long_gaps = filter_short_segments(&gaps, min_duration_off);
        let short_gaps = remove_segments(gaps, &long_gaps);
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

/// Convert frame probabilities into [`SpeechSegment`]s in seconds.
///
/// Mirrors `marblenet.postprocessing.speech_segments` (NeMo `generate_vad_segment_table`
/// + RTTM round-trip, extending each segment by [`UNIT_FRAME_LEN`] and rounding to 4 decimals).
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
            let start = round4(seg[0] as f64);
            let duration = round4(duration_f32 as f64);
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
