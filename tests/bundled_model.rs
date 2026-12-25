//! Tests for the embedded model (`bundled-model` feature, on by default).
#![cfg(feature = "bundled-model")]
#![expect(
    clippy::cast_precision_loss,
    reason = "test signals are generated from sample indices and PRNG bits"
)]

use marblenet_vad::{
    speech_segments, MarbleNetVad, PostprocessingConfig, FRAME_LENGTH_IN_SEC, N_MELS, SAMPLE_RATE,
};

#[test]
fn bundled_model_loads_with_expected_architecture() {
    let vad = MarbleNetVad::bundled();
    let cfg = vad.config();
    assert_eq!(cfg.feat_in, N_MELS);
    let first = &cfg.blocks[0];
    assert_eq!((first.filters, first.kernel, first.stride), (128, 11, 2));
    // `Default` is the bundled model.
    assert_eq!(MarbleNetVad::default().config(), cfg);
}

/// Deterministic 7.3 s test signal: one-second blocks alternating between loud
/// voiced-like tones with noise and near-silence.
fn synthetic_audio() -> Vec<f32> {
    let mut state = 12345u64;
    (0..SAMPLE_RATE * 73 / 10)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let t = i as f32 / SAMPLE_RATE as f32;
            // Loud in even seconds, near-silent in odd ones.
            let env = if (i / SAMPLE_RATE) % 2 == 0 {
                1.0
            } else {
                0.02
            };
            let tau = std::f32::consts::TAU;
            let glide = 150.0 + 80.0 * (3.0 * t).sin();
            env * (0.3 * (tau * 220.0 * t).sin() + 0.2 * (tau * glide * t).sin() + 0.1 * noise)
        })
        .collect()
}

/// End-to-end regression: segments recorded from the 0.1.0 implementation on the
/// same signal. Allows one frame of slack for floating-point differences across
/// platforms and BLAS-free matrix kernels.
#[test]
fn bundled_model_end_to_end_regression() {
    let vad = MarbleNetVad::bundled();
    let audio = synthetic_audio();
    let probs = vad.frame_probs(&audio).unwrap();
    assert_eq!(probs.len(), 365);

    let segs = speech_segments(
        &probs,
        FRAME_LENGTH_IN_SEC,
        &PostprocessingConfig::default(),
    );
    let got: Vec<(f64, f64)> = segs.iter().map(|s| (s.start, s.end)).collect();
    let expected = [(1.62, 5.23), (6.34, 6.81)];
    assert_eq!(got.len(), expected.len(), "segments: {got:?}");
    for ((gs, ge), (es, ee)) in got.iter().zip(expected) {
        assert!(
            (gs - es).abs() <= FRAME_LENGTH_IN_SEC + 1e-9
                && (ge - ee).abs() <= FRAME_LENGTH_IN_SEC + 1e-9,
            "segments: {got:?}"
        );
    }
}
