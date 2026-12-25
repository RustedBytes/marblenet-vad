//! Loader robustness tests on small synthetic `.npz` models built in memory.
//!
//! A malformed archive must produce a `VadError`, never a panic or an
//! unbounded allocation, and a model that loads must run without panicking.

#![expect(
    clippy::cast_precision_loss,
    reason = "test signals and weights are generated from indices and PRNG bits"
)]

use std::io::{Cursor, Write};

use marblenet_vad::{MarbleNetVad, VadError, N_MELS};
use zip::write::SimpleFileOptions;

/// Builds `.npy` v1 bytes with the given header dictionary and payload.
fn npy(header_dict: &str, payload: &[u8]) -> Vec<u8> {
    let mut header = header_dict.to_string();
    while (10 + header.len() + 1) & 63 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&u16::try_from(header.len()).unwrap().to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn shape_str(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Deterministic pseudo-random weights in roughly [-0.25, 0.25].
fn weights(shape: &[usize], seed: u64) -> Vec<u8> {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let v = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_npy(shape: &[usize], seed: u64) -> Vec<u8> {
    npy(
        &format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}",
            shape_str(shape)
        ),
        &weights(shape, seed),
    )
}

fn string_npy(s: &str) -> Vec<u8> {
    npy(
        &format!(
            "{{'descr': '|S{}', 'fortran_order': False, 'shape': (), }}",
            s.len()
        ),
        s.as_bytes(),
    )
}

/// A small model covering every layer kind: separable with stride 2, separable
/// dilated with a residual over two repeats, non-separable 1x1, and non-separable k=3.
struct TinyModel {
    config: String,
    entries: Vec<(String, Vec<u8>)>,
}

impl TinyModel {
    fn new() -> Self {
        let config = format!(
            r#"{{"feat_in": {N_MELS}, "blocks": [
                {{"filters": 6, "repeat": 1, "kernel": 3, "stride": 2, "dilation": 1, "residual": false, "separable": true}},
                {{"filters": 5, "repeat": 2, "kernel": 5, "stride": 1, "dilation": 2, "residual": true, "separable": true}},
                {{"filters": 4, "repeat": 1, "kernel": 1, "stride": 1, "dilation": 1, "residual": false, "separable": false}},
                {{"filters": 3, "repeat": 1, "kernel": 3, "stride": 1, "dilation": 1, "residual": false, "separable": false}}
            ]}}"#
        );
        let shapes: Vec<(&str, Vec<usize>)> = vec![
            ("b0.r0.dw", vec![N_MELS, 3]),
            ("b0.r0.pw", vec![6, N_MELS]),
            ("b0.r0.b", vec![6]),
            ("b1.res.w", vec![5, 6]),
            ("b1.res.b", vec![5]),
            ("b1.r0.dw", vec![6, 5]),
            ("b1.r0.pw", vec![5, 6]),
            ("b1.r0.b", vec![5]),
            ("b1.r1.dw", vec![5, 5]),
            ("b1.r1.pw", vec![5, 5]),
            ("b1.r1.b", vec![5]),
            ("b2.r0.conv", vec![4, 5, 1]),
            ("b2.r0.b", vec![4]),
            ("b3.r0.conv", vec![3, 4, 3]),
            ("b3.r0.b", vec![3]),
            ("dec.w", vec![2, 3]),
            ("dec.b", vec![2]),
        ];
        let entries = shapes
            .into_iter()
            .enumerate()
            .map(|(i, (name, shape))| (name.to_string(), f32_npy(&shape, i as u64 + 1)))
            .collect();
        Self { config, entries }
    }

    fn set(mut self, name: &str, bytes: Vec<u8>) -> Self {
        match self.entries.iter_mut().find(|(n, _)| n == name) {
            Some(entry) => entry.1 = bytes,
            None => self.entries.push((name.to_string(), bytes)),
        }
        self
    }

    fn remove(mut self, name: &str) -> Self {
        self.entries.retain(|(n, _)| n != name);
        self
    }

    fn config(mut self, from: &str, to: &str) -> Self {
        assert!(self.config.contains(from), "pattern {from:?} not in config");
        self.config = self.config.replacen(from, to, 1);
        self
    }

    fn zip(&self) -> Vec<u8> {
        self.zip_with(zip::CompressionMethod::Stored)
    }

    fn zip_with(&self, method: zip::CompressionMethod) -> Vec<u8> {
        let mut zw = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let opts = SimpleFileOptions::default().compression_method(method);
        zw.start_file("config.npy", opts).unwrap();
        zw.write_all(&string_npy(&self.config)).unwrap();
        for (name, bytes) in &self.entries {
            zw.start_file(format!("{name}.npy"), opts).unwrap();
            zw.write_all(bytes).unwrap();
        }
        zw.finish().unwrap().into_inner()
    }

    fn load(&self) -> Result<MarbleNetVad, VadError> {
        MarbleNetVad::from_npz_bytes(&self.zip())
    }
}

#[test]
fn model_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MarbleNetVad>();
    assert_send_sync::<VadError>();
}

#[test]
fn tiny_model_loads_and_runs_on_any_length() {
    let vad = TinyModel::new().load().expect("valid tiny model must load");
    assert_eq!(vad.config().blocks.len(), 4);

    // Includes lengths below one hop, below one window, and odd frame counts.
    for len in [
        0, 1, 159, 160, 161, 399, 400, 401, 512, 1_000, 16_000, 16_321,
    ] {
        let audio: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
        let probs = vad.frame_probs(&audio).unwrap();
        let seq_len = marblenet_vad::get_seq_len(len);
        assert_eq!(probs.len(), seq_len.div_ceil(2), "len {len}");
        assert!(probs.iter().all(|p| (0.0..=1.0).contains(p)), "len {len}");
    }
}

/// `np.savez_compressed` writes deflate-compressed entries; they must load too.
#[test]
fn deflate_compressed_archive_loads() {
    let model = TinyModel::new();
    let stored = MarbleNetVad::from_npz_bytes(&model.zip()).unwrap();
    let deflated =
        MarbleNetVad::from_npz_bytes(&model.zip_with(zip::CompressionMethod::Deflated)).unwrap();
    let audio: Vec<f32> = (0..4_000).map(|i| ((i as f32) * 0.02).sin()).collect();
    assert_eq!(
        stored.frame_probs(&audio).unwrap(),
        deflated.frame_probs(&audio).unwrap()
    );
}

#[test]
fn forward_rejects_wrong_feature_count() {
    let vad = TinyModel::new().load().unwrap();
    let feats = ndarray::Array2::<f32>::zeros((N_MELS - 1, 10));
    assert!(matches!(
        vad.forward(feats.view()),
        Err(VadError::ShapeMismatch { .. })
    ));
}

fn assert_invalid_config(model: &TinyModel) {
    match model.load() {
        Err(VadError::InvalidConfig(_)) => {}
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

fn assert_shape_mismatch(model: &TinyModel, expected_name: &str) {
    match model.load() {
        Err(VadError::ShapeMismatch { name, .. }) => assert_eq!(name, expected_name),
        other => panic!("expected ShapeMismatch for {expected_name}, got {other:?}"),
    }
}

fn assert_invalid_archive(model: &TinyModel) {
    match model.load() {
        Err(VadError::InvalidArchive { .. }) => {}
        other => panic!("expected InvalidArchive, got {other:?}"),
    }
}

#[test]
fn invalid_config_values_are_rejected() {
    assert_invalid_config(&TinyModel::new().config(r#""repeat": 2"#, r#""repeat": 0"#));
    assert_invalid_config(&TinyModel::new().config(r#""kernel": 5"#, r#""kernel": 4"#));
    assert_invalid_config(&TinyModel::new().config(r#""stride": 2"#, r#""stride": 0"#));
    assert_invalid_config(&TinyModel::new().config(r#""stride": 2"#, r#""stride": 1000"#));
    assert_invalid_config(&TinyModel::new().config(r#""dilation": 2"#, r#""dilation": 0"#));
    assert_invalid_config(
        &TinyModel::new().config(r#""dilation": 2"#, r#""dilation": 4611686018427387904"#),
    );
    assert_invalid_config(&TinyModel::new().config(r#""filters": 6"#, r#""filters": 0"#));
    assert_invalid_config(
        &TinyModel::new().config(&format!(r#""feat_in": {N_MELS}"#), r#""feat_in": 0"#),
    );

    let mut empty = TinyModel::new();
    empty.config = r#"{"feat_in": 80, "blocks": []}"#.into();
    assert_invalid_config(&empty);
}

#[test]
fn huge_repeat_fails_on_missing_weight_without_allocating() {
    let model = TinyModel::new().config(r#""repeat": 2"#, r#""repeat": 1000000000000000000"#);
    assert!(matches!(model.load(), Err(VadError::MissingWeight(_))));
}

#[test]
fn weight_shapes_are_checked_against_config() {
    assert_shape_mismatch(
        &TinyModel::new().set("b0.r0.pw", f32_npy(&[6, 79], 9)),
        "b0.r0.pw",
    );
    assert_shape_mismatch(
        &TinyModel::new().set("b0.r0.dw", f32_npy(&[N_MELS, 5], 9)),
        "b0.r0.dw",
    );
    assert_shape_mismatch(
        &TinyModel::new().set("b0.r0.b", f32_npy(&[7], 9)),
        "b0.r0.b",
    );
    // Channel count must chain from one layer to the next.
    assert_shape_mismatch(
        &TinyModel::new().set("b1.r0.dw", f32_npy(&[5, 5], 9)),
        "b1.r0.dw",
    );
    assert_shape_mismatch(
        &TinyModel::new().set("b1.res.w", f32_npy(&[5, 5], 9)),
        "b1.res.w",
    );
    assert_shape_mismatch(
        &TinyModel::new().set("b1.res.b", f32_npy(&[4], 9)),
        "b1.res.b",
    );
    assert_shape_mismatch(
        &TinyModel::new().set("b2.r0.conv", f32_npy(&[4, 5, 3], 9)),
        "b2.r0.conv",
    );
    assert_shape_mismatch(
        &TinyModel::new().set("b3.r0.conv", f32_npy(&[3, 5, 3], 9)),
        "b3.r0.conv",
    );
    assert_shape_mismatch(&TinyModel::new().set("dec.w", f32_npy(&[3, 3], 9)), "dec.w");
    assert_shape_mismatch(&TinyModel::new().set("dec.w", f32_npy(&[2, 4], 9)), "dec.w");
    assert_shape_mismatch(&TinyModel::new().set("dec.b", f32_npy(&[3], 9)), "dec.b");
}

#[test]
fn missing_weight_is_reported_by_name() {
    match TinyModel::new().remove("b1.r1.pw").load() {
        Err(VadError::MissingWeight(name)) => assert_eq!(name, "b1.r1.pw.npy"),
        other => panic!("expected MissingWeight, got {other:?}"),
    }
}

#[test]
fn corrupt_archives_are_rejected() {
    // Declared shape larger than the payload (would otherwise allocate 4 GB).
    let lying = npy(
        "{'descr': '<f4', 'fortran_order': False, 'shape': (1000000000,), }",
        &weights(&[6], 1),
    );
    assert_invalid_archive(&TinyModel::new().set("b0.r0.b", lying));

    // Truncated payload.
    let mut short = f32_npy(&[6], 1);
    short.truncate(short.len() - 4);
    assert_invalid_archive(&TinyModel::new().set("b0.r0.b", short));

    // Wrong dtype.
    let f64_entry = npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (6,), }",
        &[0; 48],
    );
    assert_invalid_archive(&TinyModel::new().set("b0.r0.b", f64_entry));

    // Not an NPY file at all.
    assert_invalid_archive(&TinyModel::new().set("b0.r0.b", b"hello".to_vec()));

    // Config that is not JSON.
    let mut bad_json = TinyModel::new();
    bad_json.config = "{not json".into();
    assert_invalid_archive(&bad_json);

    // Not a ZIP file.
    assert!(matches!(
        MarbleNetVad::from_npz_bytes(b"definitely not a zip"),
        Err(VadError::InvalidArchive { .. })
    ));
}

#[test]
fn archive_errors_keep_their_source() {
    let err = MarbleNetVad::from_npz_bytes(b"definitely not a zip").unwrap_err();
    assert!(std::error::Error::source(&err).is_some());
}

/// Regression: 1.0.0 panicked ("w is standard C-contiguous") on weights saved with
/// `fortran_order: True`. They must load and give the same output as C order.
#[test]
fn fortran_order_weights_match_c_order() {
    // Same values as the C-order dw entry, stored column-major.
    let shape = [N_MELS, 3];
    let c_bytes = weights(&shape, 1);
    let vals: Vec<[u8; 4]> = c_bytes
        .chunks(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    let mut f_bytes = Vec::new();
    for col in 0..3 {
        for row in 0..N_MELS {
            f_bytes.extend_from_slice(&vals[row * 3 + col]);
        }
    }
    let f = npy(
        &format!("{{'descr': '<f4', 'fortran_order': True, 'shape': ({N_MELS}, 3), }}"),
        &f_bytes,
    );
    let a = TinyModel::new().load().unwrap();
    let b = TinyModel::new().set("b0.r0.dw", f).load().unwrap();
    let audio: Vec<f32> = (0..8000).map(|i| ((i as f32) * 0.01).sin()).collect();
    assert_eq!(
        a.frame_probs(&audio).unwrap(),
        b.frame_probs(&audio).unwrap()
    );
}
