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

/// Output frame stride in seconds (10 ms spectrogram hop × encoder stride 2 = 20 ms).
pub const FRAME_LENGTH_IN_SEC: f64 = 0.02;

/// Number of output frames processed per cache-friendly block.
const BLOCK: usize = 4096;

/// Top-level architecture configuration stored in the `.npz` archive under `"config"`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    pub feat_in: usize,
    pub blocks: Vec<BlockConfig>,
}

/// Configuration of a single Jasper/MarbleNet residual block.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BlockConfig {
    pub filters: usize,
    pub repeat: usize,
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub residual: bool,
    pub separable: bool,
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

/// Frame-level MarbleNet VAD model backed by [`ndarray`].
pub struct MarbleNetVad {
    config: ModelConfig,
    blocks: Vec<Block>,
    /// Folded 2-class decoder weight: `dec.w[1] - dec.w[0]`, shape `[C_last]`.
    head_w: Array1<f32>,
    /// Folded 2-class decoder bias: `dec.b[1] - dec.b[0]`.
    head_b: f32,
}

impl MarbleNetVad {
    /// Load a MarbleNet `.npz` checkpoint from a file path.
    pub fn from_npz_file(path: impl AsRef<Path>) -> Result<Self, VadError> {
        let file = File::open(path)?;
        Self::from_npz_reader(file)
    }

    /// Load a MarbleNet `.npz` checkpoint from an in-memory byte slice.
    pub fn from_npz_bytes(bytes: &[u8]) -> Result<Self, VadError> {
        Self::from_npz_reader(Cursor::new(bytes))
    }

    /// Load a MarbleNet `.npz` checkpoint from any `Read + Seek` stream.
    pub fn from_npz_reader<R: Read + Seek>(reader: R) -> Result<Self, VadError> {
        let mut npz = NpzArchive::new(reader)?;
        let config_json = npz.read_string("config")?;
        let config: ModelConfig = serde_json::from_str(&config_json)?;

        let mut blocks = Vec::with_capacity(config.blocks.len());
        for (i, b) in config.blocks.iter().enumerate() {
            let mut layers = Vec::with_capacity(b.repeat);
            let res_b = if b.residual {
                Some(npz.read_array1(&format!("b{i}.res.b"))?)
            } else {
                None
            };
            let res_w = if b.residual {
                Some(npz.read_array2(&format!("b{i}.res.w"))?)
            } else {
                None
            };

            for j in 0..b.repeat {
                let prefix = format!("b{i}.r{j}");
                let stride = if j == 0 { b.stride } else { 1 };
                let is_last = j == b.repeat - 1;

                let mut bias = npz.read_array1(&format!("{prefix}.b"))?;
                if is_last {
                    if let Some(ref rb) = res_b {
                        bias += rb;
                    }
                }

                let conv = if b.separable {
                    let dw = npz.read_array2(&format!("{prefix}.dw"))?;
                    let pw = npz.read_array2(&format!("{prefix}.pw"))?;
                    ConvWeights::Separable { dw, pw }
                } else {
                    let w3 = npz.read_array3(&format!("{prefix}.conv"))?;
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
            }

            blocks.push(Block { layers, res_w });
        }

        let dec_w = npz.read_array2("dec.w")?;
        let dec_b = npz.read_array1("dec.b")?;
        if dec_w.nrows() < 2 {
            return Err(VadError::ShapeMismatch {
                name: "dec.w".into(),
                expected: "[2, C]".into(),
                got: dec_w.shape().to_vec(),
            });
        }
        if dec_b.len() < 2 {
            return Err(VadError::ShapeMismatch {
                name: "dec.b".into(),
                expected: "[2]".into(),
                got: vec![dec_b.len()],
            });
        }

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

    /// Returns the parsed model architecture configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Compute speech probability for each 20 ms frame of a mono 16 kHz `f32` audio signal.
    pub fn frame_probs(&self, audio: &[f32]) -> Result<Array1<f32>, VadError> {
        let (feats, seq_len) = log_mel_spectrogram(audio);
        self.forward(feats.slice(s![.., ..seq_len]))
    }

    /// Run MarbleNet directly on unpadded log-mel features of shape `[80, T]`.
    ///
    /// Returns an `Array1<f32>` of speech probabilities with length `(T + 1) / 2`
    /// (for the standard stride-2 encoder).
    pub fn forward(&self, features: ArrayView2<'_, f32>) -> Result<Array1<f32>, VadError> {
        if features.nrows() != self.config.feat_in {
            return Err(VadError::ShapeMismatch {
                name: "features".into(),
                expected: format!("[{}, T]", self.config.feat_in),
                got: features.shape().to_vec(),
            });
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
                x = run_layer(&x, layer, res)?;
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
    let pad = dilation * (k_len - 1) / 2;
    let t_out = (t_in + 2 * pad - dilation * (k_len - 1) - 1) / stride + 1;

    let mut xp = Array2::<f32>::zeros((c_in, t_in + 2 * pad));
    xp.slice_mut(s![.., pad..pad + t_in]).assign(x);

    let mut out = Array2::<f32>::zeros((c_out, t_out));
    let span = stride * (t_out - 1) + 1;
    for k in 0..k_len {
        let s_idx = k * dilation;
        let x_k = xp
            .slice(s![.., s_idx..s_idx + span;stride])
            .to_owned();
        let w_k = w.index_axis(Axis(2), k);
        out += &w_k.dot(&x_k);
    }
    out
}

fn run_layer(
    x: &Array2<f32>,
    layer: &SubLayer,
    residual: Option<(&Array2<f32>, &Array2<f32>)>,
) -> Result<Array2<f32>, VadError> {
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
                return Ok(Array2::zeros((c_out, 0)));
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
            Ok(out)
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
            Ok(out)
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
            Ok(out)
        }
    }
}
