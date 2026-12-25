//! MarbleNet frame-level VAD forward pass in pure Rust using [`ndarray`],
//! matching `marblenet/numpy_model.py` and `marblenet/model.py`.
//!
//! BatchNorm is folded into the preceding pointwise/1x1 convolution at export time,
//! so each sub-layer is: depthwise conv -> pointwise conv + bias (+ optional 1x1 residual) -> ReLU.

use std::fs::File;
use std::io::{Cursor, Read, Seek};
use std::path::Path;

use ndarray::{s, Array1, Array2, Array3, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

use crate::error::VadError;
use crate::features::log_mel_spectrogram;
use crate::npz::NpzArchive;

/// Duration of one model output frame in seconds: 20 ms, i.e. the 10 ms feature hop
/// times the encoder's stride of 2.
///
/// Probability `i` from [`MarbleNetVad::frame_probs`] covers the audio from
/// `i * FRAME_LENGTH_IN_SEC` seconds onward. Pass this as `frame_length_in_sec` to
/// [`speech_segments`](crate::speech_segments) for models with the standard stride-2
/// encoder, including the bundled one.
pub const FRAME_LENGTH_IN_SEC: f64 = 0.02;

/// Number of output frames processed per cache-friendly block.
const BLOCK: usize = 4096;

/// Architecture of a loaded model, read from the JSON string stored in the archive's
/// `config.npy` entry.
///
/// The `.npz` archive holds this config plus one `float32` array per weight, with
/// BatchNorm already folded into the convolutions:
///
/// | Entry | Shape | Present when |
/// |---|---|---|
/// | `b{i}.r{j}.dw` | `[C_in, kernel]` | block `i` is `separable` |
/// | `b{i}.r{j}.pw` | `[filters, C_in]` | block `i` is `separable` |
/// | `b{i}.r{j}.conv` | `[filters, C_in, kernel]` | block `i` is not `separable` |
/// | `b{i}.r{j}.b` | `[filters]` | always |
/// | `b{i}.res.w`, `b{i}.res.b` | `[filters, C_block_in]`, `[filters]` | block `i` is `residual` |
/// | `dec.w`, `dec.b` | `[2, C_last]`, `[2]` | always (non-speech / speech classifier) |
///
/// Here `i` is the block index, `j` the sub-layer index within the block (`0..repeat`),
/// and `C_in` the channel count entering the sub-layer (`feat_in` for the first one,
/// otherwise the previous sub-layer's `filters`). Loading checks every entry against
/// this table.
///
/// # Example
///
/// ```
/// # #[cfg(feature = "bundled-model")] {
/// let vad = marblenet_vad::MarbleNetVad::bundled();
/// let config = vad.config();
/// assert_eq!(config.feat_in, 80);
/// for block in &config.blocks {
///     println!("{} x {} filters, kernel {}", block.repeat, block.filters, block.kernel);
/// }
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[non_exhaustive]
pub struct ModelConfig {
    /// Number of input feature channels (mel bands); 80 for the reference model.
    pub feat_in: usize,
    /// Encoder blocks, in order.
    pub blocks: Vec<BlockConfig>,
}

/// Configuration of one MarbleNet (Jasper-style) block: `repeat` sub-layers of
/// convolution and ReLU, with an optional residual connection around the block.
///
/// Each sub-layer is a depthwise convolution followed by a pointwise (1x1) convolution
/// when `separable` is true, or a single full convolution otherwise, then bias and ReLU.
/// Padding keeps the length ("same" padding), so only `stride` changes the time
/// resolution.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[non_exhaustive]
pub struct BlockConfig {
    /// Output channels of every sub-layer in the block.
    pub filters: usize,
    /// Number of sub-layers (depthwise + pointwise + ReLU) in the block.
    pub repeat: usize,
    /// Convolution kernel size (odd).
    pub kernel: usize,
    /// Time stride of the first sub-layer; later sub-layers use stride 1.
    pub stride: usize,
    /// Dilation of every sub-layer.
    pub dilation: usize,
    /// Whether the block input is added (through a 1x1 projection) before the last ReLU.
    pub residual: bool,
    /// Whether sub-layers use depthwise-separable convolutions.
    pub separable: bool,
}

/// Largest stride accepted in a model config. MarbleNet uses 1 and 2.
const MAX_STRIDE: usize = 16;
/// Largest dilated kernel span, `dilation * (kernel - 1)`, accepted in a model config.
/// The reference model's largest is 56. Bounding it bounds the padding allocated per layer.
const MAX_DILATED_SPAN: usize = 4096;

impl ModelConfig {
    /// Checks value ranges that the inference code relies on. Weight shapes are checked
    /// separately, against these values, while the archive is loaded.
    fn validate(&self) -> Result<(), VadError> {
        let bad = |msg: String| Err(VadError::InvalidConfig(msg));
        if self.feat_in == 0 {
            return bad("feat_in must be at least 1".into());
        }
        if self.blocks.is_empty() {
            return bad("model has no blocks".into());
        }
        for (i, b) in self.blocks.iter().enumerate() {
            if b.filters == 0 || b.repeat == 0 || b.stride == 0 || b.dilation == 0 {
                return bad(format!(
                    "block {i}: filters, repeat, stride and dilation must be at least 1"
                ));
            }
            if b.kernel % 2 == 0 {
                return bad(format!(
                    "block {i}: kernel {} is not odd; only odd \"same\"-padded kernels are supported",
                    b.kernel
                ));
            }
            if b.stride > MAX_STRIDE {
                return bad(format!(
                    "block {i}: stride {} exceeds the supported maximum {MAX_STRIDE}",
                    b.stride
                ));
            }
            match b.dilation.checked_mul(b.kernel - 1) {
                Some(span) if span <= MAX_DILATED_SPAN => {}
                _ => {
                    return bad(format!(
                        "block {i}: dilation {} x (kernel {} - 1) exceeds the supported maximum {MAX_DILATED_SPAN}",
                        b.dilation, b.kernel
                    ))
                }
            }
        }
        Ok(())
    }
}

/// Returns an error unless `got` equals `expected`.
fn expect_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<(), VadError> {
    if got == expected {
        Ok(())
    } else {
        Err(VadError::shape(name, format!("{expected:?}"), got))
    }
}

enum ConvWeights {
    Separable {
        /// Depthwise kernel of shape `[C_in, K]`.
        dw: Array2<f32>,
        /// Pointwise 1x1 kernel of shape `[C_out, C_in]`.
        pw: Array2<f32>,
    },
    /// Non-separable 1x1 convolution of shape `[C_out, C_in]`.
    PointwiseOnly { w: Array2<f32> },
    /// General non-separable 1D convolution of shape `[C_out, C_in, K]`.
    Full { w: Array3<f32> },
}

struct SubLayer {
    conv: ConvWeights,
    /// Pre-folded bias `[C_out]` (includes residual bias on the final repeat when `residual == true`).
    bias: Array1<f32>,
    stride: usize,
    dilation: usize,
}

struct Block {
    layers: Vec<SubLayer>,
    /// Optional 1x1 residual projection `[C_out, C_block_in]` added before the final ReLU.
    res_w: Option<Array2<f32>>,
}

/// A loaded MarbleNet frame-level VAD model.
///
/// Create it with [`bundled`](MarbleNetVad#method.bundled) for the embedded model, or with
/// [`from_npz_file`](Self::from_npz_file), [`from_npz_bytes`](Self::from_npz_bytes) or
/// [`from_npz_reader`](Self::from_npz_reader) for your own weights. Then call
/// [`frame_probs`](Self::frame_probs) on 16 kHz mono audio, and pass the result to
/// [`speech_segments`](crate::speech_segments) to get speech segments.
///
/// The model is immutable after loading and is `Send + Sync`: load it once and share it
/// across threads, for example in an [`Arc`](std::sync::Arc). Loading parses the whole
/// archive, so avoid doing it per request.
///
/// # Example
///
/// ```
/// # #[cfg(feature = "bundled-model")] {
/// use marblenet_vad::MarbleNetVad;
///
/// let vad = MarbleNetVad::bundled();
/// let probs = vad.frame_probs(&vec![0.0; 32_000]).unwrap(); // 2 s of silence
/// assert_eq!(probs.len(), 100);
/// assert!(probs.iter().all(|&p| p < 0.5));
/// # }
/// ```
pub struct MarbleNetVad {
    config: ModelConfig,
    blocks: Vec<Block>,
    /// Folded 2-class decoder weight: `dec.w[1] - dec.w[0]`, shape `[C_last]`.
    head_w: Array1<f32>,
    /// Folded 2-class decoder bias: `dec.b[1] - dec.b[0]`.
    head_b: f32,
}

impl std::fmt::Debug for MarbleNetVad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MarbleNetVad")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Weights of [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en),
/// licensed by NVIDIA Corporation under the NVIDIA Open Model License (see `models/NOTICE`).
#[cfg(feature = "bundled-model")]
const BUNDLED_MODEL_NPZ: &[u8] =
    include_bytes!("../models/frame_vad_marblenet_v2.0_ft_uk_ru_en.npz");

#[cfg(feature = "bundled-model")]
#[cfg_attr(docsrs, doc(cfg(feature = "bundled-model")))]
impl Default for MarbleNetVad {
    /// Same as [`MarbleNetVad::bundled`].
    fn default() -> Self {
        Self::bundled()
    }
}

impl MarbleNetVad {
    /// Loads the [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en)
    /// model embedded in the crate. No file or network access is needed.
    ///
    /// The model was fine-tuned on Ukrainian, Russian and English speech with music and
    /// noise as non-speech, and has 80 input features, so it works with
    /// [`frame_probs`](Self::frame_probs).
    ///
    /// Requires the `bundled-model` feature (on by default). The weights are licensed by
    /// NVIDIA Corporation under the NVIDIA Open Model License, separately from this
    /// crate's source code; see the crate-level [model license](crate#model-license) notes.
    ///
    /// Each call parses the embedded archive again, so load the model once and reuse it.
    /// [`MarbleNetVad::default()`] is the same as this function.
    ///
    /// # Panics
    ///
    /// Never in practice: the embedded file is fixed at compile time and covered by the
    /// crate's tests.
    ///
    /// # Example
    ///
    /// ```
    /// let vad = marblenet_vad::MarbleNetVad::bundled();
    /// assert_eq!(vad.config().feat_in, 80);
    /// ```
    #[cfg(feature = "bundled-model")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bundled-model")))]
    #[must_use]
    pub fn bundled() -> Self {
        // The embedded archive is fixed at compile time and covered by tests, so a
        // failure here is a build defect, not a runtime condition.
        Self::from_npz_bytes(BUNDLED_MODEL_NPZ).expect("bundled MarbleNet model is valid")
    }

    /// Loads a MarbleNet `.npz` model from a file.
    ///
    /// See [`ModelConfig`] for the expected archive layout and
    /// [`from_npz_reader`](Self::from_npz_reader) for the checks performed.
    ///
    /// # Errors
    ///
    /// [`VadError::Io`] if the file cannot be opened or read, and any error from
    /// [`from_npz_reader`](Self::from_npz_reader).
    ///
    /// # Example
    ///
    /// ```no_run
    /// let vad = marblenet_vad::MarbleNetVad::from_npz_file("my_model.npz")?;
    /// # Ok::<(), marblenet_vad::VadError>(())
    /// ```
    pub fn from_npz_file(path: impl AsRef<Path>) -> Result<Self, VadError> {
        let file = File::open(path)?;
        Self::from_npz_reader(file)
    }

    /// Loads a MarbleNet `.npz` model from bytes in memory.
    ///
    /// Use this with [`include_bytes!`] to compile your own weights into your binary, or
    /// with weights downloaded at runtime. The bytes are parsed and copied, so they do
    /// not need to outlive the model.
    ///
    /// # Errors
    ///
    /// Same as [`from_npz_reader`](Self::from_npz_reader).
    ///
    /// # Example
    ///
    /// ```ignore
    /// static WEIGHTS: &[u8] = include_bytes!("../models/my_model.npz");
    /// let vad = marblenet_vad::MarbleNetVad::from_npz_bytes(WEIGHTS)?;
    /// ```
    pub fn from_npz_bytes(bytes: &[u8]) -> Result<Self, VadError> {
        Self::from_npz_reader(Cursor::new(bytes))
    }

    /// Loads a MarbleNet `.npz` model from any `Read + Seek` source.
    ///
    /// The archive is a NumPy `.npz` (ZIP) file laid out as described in [`ModelConfig`].
    /// It is treated as untrusted input:
    ///
    /// - the config must have at least one block, non-zero sizes, odd kernels, a stride
    ///   of at most 16, and `dilation * (kernel - 1)` of at most 4096;
    /// - every weight must be `float32` and have exactly the shape the config implies;
    /// - each entry may decompress to at most 64 MiB.
    ///
    /// A model that loads successfully cannot make [`forward`](Self::forward) panic.
    ///
    /// # Errors
    ///
    /// - [`VadError::InvalidArchive`]: not a ZIP file, an unreadable or oversized entry,
    ///   a non-`float32` array, or a `config` entry that is not valid JSON.
    /// - [`VadError::MissingWeight`]: a weight the config requires is absent.
    /// - [`VadError::ShapeMismatch`]: a weight has the wrong shape.
    /// - [`VadError::InvalidConfig`]: the config is outside the limits above.
    /// - [`VadError::Io`]: reading from `reader` failed.
    #[expect(
        clippy::similar_names,
        reason = "`dw`/`pw` are the standard depthwise/pointwise names"
    )]
    pub fn from_npz_reader<R: Read + Seek>(reader: R) -> Result<Self, VadError> {
        let mut npz = NpzArchive::new(reader)?;
        let config_json = npz.read_string("config")?;
        let config: ModelConfig = serde_json::from_str(&config_json)
            .map_err(|e| VadError::archive("cannot parse 'config' JSON", e))?;
        config.validate()?;

        let mut blocks = Vec::with_capacity(config.blocks.len());
        // Channel count flowing into the current layer.
        let mut c_in = config.feat_in;
        for (i, b) in config.blocks.iter().enumerate() {
            let block_in = c_in;
            let c_out = b.filters;
            // `repeat` is range-checked only from below; every sub-layer must have weights
            // in the archive, so loading fails on a missing entry long before this grows large.
            let mut layers = Vec::new();
            let (res_w, res_b) = if b.residual {
                let name_w = format!("b{i}.res.w");
                let name_b = format!("b{i}.res.b");
                let w = npz.read_array2(&name_w)?;
                expect_shape(&name_w, w.shape(), &[c_out, block_in])?;
                let rb = npz.read_array1(&name_b)?;
                expect_shape(&name_b, rb.shape(), &[c_out])?;
                (Some(w), Some(rb))
            } else {
                (None, None)
            };

            for j in 0..b.repeat {
                let prefix = format!("b{i}.r{j}");
                let stride = if j == 0 { b.stride } else { 1 };
                let is_last = j == b.repeat - 1;

                let name_b = format!("{prefix}.b");
                let mut bias = npz.read_array1(&name_b)?;
                expect_shape(&name_b, bias.shape(), &[c_out])?;
                if is_last {
                    if let Some(ref rb) = res_b {
                        bias += rb;
                    }
                }

                let conv = if b.separable {
                    let name_dw = format!("{prefix}.dw");
                    let name_pw = format!("{prefix}.pw");
                    let dw = npz.read_array2(&name_dw)?;
                    expect_shape(&name_dw, dw.shape(), &[c_in, b.kernel])?;
                    let pw = npz.read_array2(&name_pw)?;
                    expect_shape(&name_pw, pw.shape(), &[c_out, c_in])?;
                    ConvWeights::Separable { dw, pw }
                } else {
                    let name_conv = format!("{prefix}.conv");
                    let w3 = npz.read_array3(&name_conv)?;
                    expect_shape(&name_conv, w3.shape(), &[c_out, c_in, b.kernel])?;
                    if b.kernel == 1 && stride == 1 {
                        let w2 = w3.index_axis(Axis(2), 0).to_owned();
                        ConvWeights::PointwiseOnly { w: w2 }
                    } else {
                        ConvWeights::Full { w: w3 }
                    }
                };

                layers.push(SubLayer {
                    conv,
                    bias,
                    stride,
                    dilation: b.dilation,
                });
                c_in = c_out;
            }

            blocks.push(Block { layers, res_w });
        }

        let dec_w = npz.read_array2("dec.w")?;
        expect_shape("dec.w", dec_w.shape(), &[2, c_in])?;
        let dec_b = npz.read_array1("dec.b")?;
        expect_shape("dec.b", dec_b.shape(), &[2])?;

        // Softmax over 2 classes reduces to P(speech) = sigmoid(logit_1 - logit_0).
        let head_w = (&dec_w.row(1) - &dec_w.row(0)).to_owned();
        let head_b = dec_b[1] - dec_b[0];

        Ok(Self {
            config,
            blocks,
            head_w,
            head_b,
        })
    }

    /// Returns the model's architecture, as read from its `config` entry.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Computes the probability of speech for each 20 ms frame of `audio`.
    ///
    /// `audio` must be 16 kHz mono samples in `[-1.0, 1.0]` (see the crate docs on
    /// [preparing audio](crate#preparing-audio)). Element `i` of the result is
    /// `P(speech)` in `[0, 1]` for the audio starting at `i * FRAME_LENGTH_IN_SEC`
    /// seconds. There are `get_seq_len(audio.len()).div_ceil(2)` elements, about
    /// `audio.len() / 320`; input shorter than one 10 ms hop gives an empty vector.
    ///
    /// This runs [`log_mel_spectrogram`] followed by [`forward`](Self::forward). Pass the
    /// result to [`speech_segments`](crate::speech_segments) for segments, or compare it
    /// with a threshold for per-frame decisions. The whole input is processed at once; see
    /// the crate docs on [long recordings](crate#threads-and-performance).
    ///
    /// # Errors
    ///
    /// [`VadError::ShapeMismatch`] if the model does not take [`N_MELS`](crate::N_MELS)
    /// (80) input features. This cannot happen with the bundled model.
    ///
    /// # Example
    ///
    /// ```
    /// # #[cfg(feature = "bundled-model")] {
    /// use marblenet_vad::{MarbleNetVad, FRAME_LENGTH_IN_SEC};
    ///
    /// let vad = MarbleNetVad::bundled();
    /// let audio = vec![0.0_f32; 16_000]; // 1 s
    /// let probs = vad.frame_probs(&audio)?;
    /// assert_eq!(probs.len(), 50);
    ///
    /// // Per-frame decisions with a fixed threshold:
    /// for (i, p) in probs.iter().enumerate() {
    ///     if *p > 0.5 {
    ///         println!("speech at {:.2}s", i as f64 * FRAME_LENGTH_IN_SEC);
    ///     }
    /// }
    /// # }
    /// # Ok::<(), marblenet_vad::VadError>(())
    /// ```
    pub fn frame_probs(&self, audio: &[f32]) -> Result<Vec<f32>, VadError> {
        let (feats, seq_len) = log_mel_spectrogram(audio);
        Ok(self.forward(feats.slice(s![.., ..seq_len]))?.to_vec())
    }

    /// Runs the network on precomputed log-mel features and returns `P(speech)` per frame.
    ///
    /// `features` must have shape `[feat_in, T]` (`[80, T]` for the bundled model), with
    /// only the valid columns: slice [`log_mel_spectrogram`]'s output to its `seq_len`
    /// first. The result has `T.div_ceil(2)` elements for the standard stride-2 encoder.
    /// `T = 0` gives an empty array.
    ///
    /// Use this instead of [`frame_probs`](Self::frame_probs) when you compute, cache or
    /// modify features yourself.
    ///
    /// # Errors
    ///
    /// [`VadError::ShapeMismatch`] if `features.nrows()` differs from the model's
    /// [`feat_in`](ModelConfig::feat_in).
    ///
    /// # Example
    ///
    /// ```
    /// # #[cfg(feature = "bundled-model")] {
    /// use marblenet_vad::{log_mel_spectrogram, ndarray::s, MarbleNetVad};
    ///
    /// let vad = MarbleNetVad::bundled();
    /// let (features, seq_len) = log_mel_spectrogram(&vec![0.0_f32; 16_000]);
    /// let probs = vad.forward(features.slice(s![.., ..seq_len]))?;
    /// assert_eq!(probs.len(), 50);
    /// # }
    /// # Ok::<(), marblenet_vad::VadError>(())
    /// ```
    #[expect(
        clippy::needless_pass_by_value,
        reason = "array views are cheap handles; taking them by value is the ndarray convention"
    )]
    pub fn forward(&self, features: ArrayView2<'_, f32>) -> Result<Array1<f32>, VadError> {
        if features.nrows() != self.config.feat_in {
            return Err(VadError::shape(
                "features",
                format!("[{}, T]", self.config.feat_in),
                features.shape(),
            ));
        }
        if features.ncols() == 0 {
            return Ok(Array1::zeros(0));
        }

        let mut x = features.to_owned();
        for block in &self.blocks {
            let inp = block.res_w.as_ref().map(|_| x.clone());
            let last_idx = block.layers.len() - 1;
            for (j, layer) in block.layers.iter().enumerate() {
                let res = if j == last_idx {
                    block.res_w.as_ref().zip(inp.as_ref())
                } else {
                    None
                };
                x = run_layer(&x, layer, res);
            }
        }

        let t_out = x.ncols();
        let mut probs = Array1::<f32>::zeros(t_out);
        let mut t0 = 0;
        while t0 < t_out {
            let n = BLOCK.min(t_out - t0);
            let x_blk = x.slice(s![.., t0..t0 + n]);
            let logits = self.head_w.dot(&x_blk);
            let dst = probs.slice_mut(s![t0..t0 + n]);
            ndarray::Zip::from(dst).and(&logits).for_each(|p, &l| {
                *p = 1.0 / (1.0 + (-(l + self.head_b)).exp());
            });
            t0 += n;
        }

        Ok(probs)
    }
}

/// Depthwise 1D convolution of `x` `[C, T]` with `w` `[C, K]` using "same" zero padding.
/// Writes output block `[t0 .. t0 + n]` into `out` `[C, n]`.
fn depthwise_block(
    xp: &Array2<f32>,
    w: &Array2<f32>,
    stride: usize,
    dilation: usize,
    t0: usize,
    n: usize,
    out: &mut Array2<f32>,
) {
    let c_in = xp.nrows();
    let k_len = w.ncols();
    let xp_slice = xp.as_slice().expect("xp is standard C-contiguous");
    let xp_cols = xp.ncols();
    let w_slice = w.as_slice().expect("w is standard C-contiguous");
    let out_slice = out.as_slice_mut().expect("out is standard C-contiguous");

    if stride == 1 {
        for c in 0..c_in {
            let x_row = &xp_slice[c * xp_cols..(c + 1) * xp_cols];
            let w_row = &w_slice[c * k_len..(c + 1) * k_len];
            let o_row = &mut out_slice[c * n..(c + 1) * n];
            o_row.fill(0.0);
            for (k, &wk) in w_row.iter().enumerate() {
                let offset = t0 + k * dilation;
                let src = &x_row[offset..offset + n];
                for (o, &v) in o_row.iter_mut().zip(src.iter()) {
                    *o += wk * v;
                }
            }
        }
    } else {
        for c in 0..c_in {
            let x_row = &xp_slice[c * xp_cols..(c + 1) * xp_cols];
            let w_row = &w_slice[c * k_len..(c + 1) * k_len];
            let o_row = &mut out_slice[c * n..(c + 1) * n];
            o_row.fill(0.0);
            for (k, &wk) in w_row.iter().enumerate() {
                let base = t0 * stride + k * dilation;
                for (t, o) in o_row.iter_mut().enumerate() {
                    *o += wk * x_row[base + t * stride];
                }
            }
        }
    }
}

fn full_conv1d(x: &Array2<f32>, w: &Array3<f32>, stride: usize, dilation: usize) -> Array2<f32> {
    let (c_in, t_in) = x.dim();
    let (c_out, _, k_len) = w.dim();
    if t_in == 0 {
        return Array2::zeros((c_out, 0));
    }
    let pad = dilation * (k_len - 1) / 2;
    let t_out = (t_in + 2 * pad - dilation * (k_len - 1) - 1) / stride + 1;

    let mut xp = Array2::<f32>::zeros((c_in, t_in + 2 * pad));
    xp.slice_mut(s![.., pad..pad + t_in]).assign(x);

    let mut out = Array2::<f32>::zeros((c_out, t_out));
    let span = stride * (t_out - 1) + 1;
    for k in 0..k_len {
        let s_idx = k * dilation;
        let x_k = xp.slice(s![.., s_idx..s_idx + span;stride]).to_owned();
        let w_k = w.index_axis(Axis(2), k);
        out += &w_k.dot(&x_k);
    }
    out
}

fn run_layer(
    x: &Array2<f32>,
    layer: &SubLayer,
    residual: Option<(&Array2<f32>, &Array2<f32>)>,
) -> Array2<f32> {
    let c_out = layer.bias.len();
    let bias_col = layer.bias.view().insert_axis(Axis(1));

    match &layer.conv {
        ConvWeights::Separable { dw, pw } => {
            let (c_in, t_in) = x.dim();
            let k_len = dw.ncols();
            let pad = layer.dilation * (k_len - 1) / 2;
            let num = t_in + 2 * pad;
            let eff_k = layer.dilation * (k_len - 1) + 1;
            if num < eff_k {
                return Array2::zeros((c_out, 0));
            }
            let t_out = (num - eff_k) / layer.stride + 1;

            let mut xp = Array2::<f32>::zeros((c_in, t_in + 2 * pad + layer.stride));
            xp.slice_mut(s![.., pad..pad + t_in]).assign(x);

            let mut out = Array2::<f32>::zeros((c_out, t_out));
            let mut dw_buf = Array2::<f32>::zeros((c_in, BLOCK.min(t_out)));

            let mut t0 = 0;
            while t0 < t_out {
                let n = BLOCK.min(t_out - t0);
                if dw_buf.ncols() != n {
                    dw_buf = Array2::<f32>::zeros((c_in, n));
                }
                depthwise_block(&xp, dw, layer.stride, layer.dilation, t0, n, &mut dw_buf);

                let mut o = pw.dot(&dw_buf);
                o += &bias_col;
                if let Some((res_w, inp)) = residual {
                    o += &res_w.dot(&inp.slice(s![.., t0..t0 + n]));
                }
                o.mapv_inplace(|v| v.max(0.0));
                out.slice_mut(s![.., t0..t0 + n]).assign(&o);
                t0 += n;
            }
            out
        }
        ConvWeights::PointwiseOnly { w } => {
            let t_out = x.ncols();
            let mut out = Array2::<f32>::zeros((c_out, t_out));
            let mut t0 = 0;
            while t0 < t_out {
                let n = BLOCK.min(t_out - t0);
                let mut o = w.dot(&x.slice(s![.., t0..t0 + n]));
                o += &bias_col;
                if let Some((res_w, inp)) = residual {
                    o += &res_w.dot(&inp.slice(s![.., t0..t0 + n]));
                }
                o.mapv_inplace(|v| v.max(0.0));
                out.slice_mut(s![.., t0..t0 + n]).assign(&o);
                t0 += n;
            }
            out
        }
        ConvWeights::Full { w } => {
            let conv_out = full_conv1d(x, w, layer.stride, layer.dilation);
            let t_out = conv_out.ncols();
            let mut out = Array2::<f32>::zeros((c_out, t_out));
            let mut t0 = 0;
            while t0 < t_out {
                let n = BLOCK.min(t_out - t0);
                let mut o = conv_out.slice(s![.., t0..t0 + n]).to_owned();
                o += &bias_col;
                if let Some((res_w, inp)) = residual {
                    o += &res_w.dot(&inp.slice(s![.., t0..t0 + n]));
                }
                o.mapv_inplace(|v| v.max(0.0));
                out.slice_mut(s![.., t0..t0 + n]).assign(&o);
                t0 += n;
            }
            out
        }
    }
}
