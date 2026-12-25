use marblenet_vad::{
    binarization, get_seq_len, log_mel_spectrogram, mel_filterbank, speech_segments, MarbleNetVad,
    PostprocessingConfig, FRAME_LENGTH_IN_SEC, N_FFT, N_MELS, SAMPLE_RATE,
};

#[test]
fn mel_filterbank_shape_and_non_negative() {
    let fb = mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, 0.0, None);
    assert_eq!(fb.dim(), (N_MELS, N_FFT / 2 + 1));
    assert!(fb.iter().all(|&v| v >= 0.0 && v.is_finite()));
    for m in 0..N_MELS {
        assert!(fb.row(m).sum() > 0.0, "mel band {m} should be non-zero");
    }
}

#[test]
fn log_mel_silence_matches_log_guard() {
    let audio = vec![0.0_f32; SAMPLE_RATE]; // 1.0 s
    let (feats, seq_len) = log_mel_spectrogram(&audio);
    assert_eq!(seq_len, get_seq_len(audio.len()));
    assert_eq!(seq_len, 100);
    assert_eq!(feats.nrows(), N_MELS);
    assert_eq!(feats.ncols() % 2, 0);

    let expected = (2.0_f32.powi(-24)).ln();
    for m in 0..N_MELS {
        assert!(
            (feats[(m, 0)] - expected).abs() < 1e-5,
            "mismatch at mel {m}: {} vs {}",
            feats[(m, 0)],
            expected
        );
    }
    // Padding columns after seq_len must be zeroed out.
    for t in seq_len..feats.ncols() {
        for m in 0..N_MELS {
            assert_eq!(feats[(m, t)], 0.0);
        }
    }
}

#[test]
fn postprocessing_hysteresis_and_gap_filling() {
    // 50 frames = 1.0s at 20 ms per frame
    let mut probs = vec![0.05_f32; 50];
    // Speech burst 1: frames 10..20 (0.20s..0.40s)
    for p in &mut probs[10..20] {
        *p = 0.9;
    }
    // Short gap: frames 20..25 (0.10s)
    // Speech burst 2: frames 25..35 (0.50s..0.70s)
    for p in &mut probs[25..35] {
        *p = 0.85;
    }

    let raw = binarization(&probs, FRAME_LENGTH_IN_SEC, 0.3, 0.3, 0.0, 0.0);
    assert_eq!(raw.len(), 2);

    let cfg = PostprocessingConfig::default()
        .with_thresholds(0.3, 0.3)
        .with_padding(0.0, 0.0)
        .with_min_durations(0.1, 0.15) // 0.15 s minimum gap merges the 0.10 s gap
        .with_filter_speech_first(true);
    let segs = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &cfg);
    assert_eq!(segs.len(), 1);
    assert!((segs[0].start - 0.2).abs() < 1e-4);
    assert!((segs[0].duration - 0.51).abs() < 1e-4); // 0.70 - 0.20 + 0.01 UNIT_FRAME_LEN
}

/// Optional parity test against a real `.npz` model file and Python reference vectors.
///
/// Run with:
/// ```bash
/// MARBLENET_REF_NPZ=/path/to/ref_test_vectors.npz cargo test -- --ignored --nocapture
/// ```
///
/// Uses the model in `models/` unless `MARBLENET_NPZ` points to another `.npz`.
#[test]
#[ignore = "needs Python reference vectors: set MARBLENET_REF_NPZ"]
fn parity_with_python_reference() {
    use ndarray::{Array1, Array2};
    use ndarray_npy::ReadNpyExt;
    use std::fs::File;
    use zip::ZipArchive;

    let model_path = std::env::var("MARBLENET_NPZ").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/models/frame_vad_marblenet_v2.0_ft_uk_ru_en.npz"
        )
        .to_string()
    });
    let ref_path =
        std::env::var("MARBLENET_REF_NPZ").expect("set MARBLENET_REF_NPZ to reference .npz path");

    let mut zf = ZipArchive::new(File::open(&ref_path).unwrap()).unwrap();
    let audio = Array1::<f32>::read_npy(&mut zf.by_name("audio.npy").unwrap()).unwrap();
    let ref_feats = Array2::<f32>::read_npy(&mut zf.by_name("feats.npy").unwrap()).unwrap();
    let ref_seq_len = usize::try_from(
        Array1::<i64>::read_npy(&mut zf.by_name("seq_len.npy").unwrap()).unwrap()[0],
    )
    .unwrap();
    let ref_probs = Array1::<f32>::read_npy(&mut zf.by_name("probs.npy").unwrap()).unwrap();

    let (feats, seq_len) = log_mel_spectrogram(audio.as_slice().unwrap());
    assert_eq!(seq_len, ref_seq_len);
    assert_eq!(feats.dim(), ref_feats.dim());

    let max_feat_diff = feats
        .iter()
        .zip(ref_feats.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("max_feat_diff = {max_feat_diff:.3e}");
    assert!(
        max_feat_diff < 1e-4,
        "log-mel spectrogram diff too large: {max_feat_diff}"
    );

    let vad = MarbleNetVad::from_npz_file(&model_path).unwrap();
    let probs = vad.frame_probs(audio.as_slice().unwrap()).unwrap();
    assert_eq!(probs.len(), ref_probs.len());

    let max_prob_diff = probs
        .iter()
        .zip(ref_probs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("max_prob_diff = {max_prob_diff:.3e}");
    assert!(
        max_prob_diff < 1e-5,
        "frame_probs diff too large: {max_prob_diff}"
    );

    let segs = speech_segments(
        &probs,
        FRAME_LENGTH_IN_SEC,
        &PostprocessingConfig::default(),
    );
    println!("detected segments: {segs:?}");
    assert_ne!(segs, Vec::new(), "expected speech in the reference audio");
}
