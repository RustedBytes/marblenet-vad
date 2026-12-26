//! Voice activity detection (VAD) in pure Rust with the MarbleNet v2.0 frame-level model.
//!
//! The crate tells you *where speech is* in a recording. It runs the
//! [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en)
//! model (a fine-tune of NVIDIA's multilingual
//! [Frame VAD MarbleNet v2.0](https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0)
//! on Ukrainian, Russian and English) and other MarbleNet v2.0 exports in the same `.npz`
//! format. It is a direct port of the Python reference in
//! [`speech-uk/vad-marblenet`](https://huggingface.co/spaces/speech-uk/vad-marblenet),
//! with no ONNX Runtime, PyTorch or native libraries: inference is plain Rust on
//! [`ndarray`].
//!
//! # Quick start
//!
//! ```
//! use marblenet_vad::{speech_segments, MarbleNetVad, PostprocessingConfig, FRAME_LENGTH_IN_SEC};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # #[cfg(feature = "bundled-model")] {
//! // Load the embedded model once and reuse it.
//! let vad = MarbleNetVad::bundled();
//!
//! // 16 kHz mono samples in [-1.0, 1.0]; here, one second of silence.
//! let audio = vec![0.0_f32; 16_000];
//!
//! // One speech probability per 20 ms frame...
//! let probs = vad.frame_probs(&audio)?;
//!
//! // ...turned into speech segments in seconds.
//! let segments = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &PostprocessingConfig::default());
//! for seg in &segments {
//!     println!("speech from {:.2}s to {:.2}s", seg.start, seg.end);
//! }
//! assert!(segments.is_empty()); // silence has no speech
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! # How it works
//!
//! Detection runs in three stages. Most users only call the first and last functions in
//! the table; the middle stages are public for custom pipelines.
//!
//! | Stage | Function | Output |
//! |---|---|---|
//! | Audio to probabilities (all stages below) | [`MarbleNetVad::frame_probs`] | `Vec<f32>`, one value per 20 ms |
//! | 1. Log-mel features | [`log_mel_spectrogram`] | `[80, T]` matrix, one column per 10 ms |
//! | 2. Neural network | [`MarbleNetVad::forward`] | one probability per 2 feature columns (20 ms) |
//! | 3. Post-processing | [`speech_segments`] | [`SpeechSegment`]s in seconds |
//!
//! 1. **Features.** The audio is pre-emphasized and turned into an 80-band log-mel
//!    spectrogram with a 25 ms window and 10 ms hop, matching NVIDIA NeMo's
//!    `AudioToMelSpectrogramPreprocessor` (see [`log_mel_spectrogram`]).
//! 2. **Model.** MarbleNet, a small (~91K parameters) stack of 1D depthwise-separable
//!    convolutions, halves the time resolution and outputs `P(speech)` per 20 ms frame.
//! 3. **Post-processing.** [`speech_segments`] applies hysteresis thresholds, padding,
//!    removal of short blips and filling of short pauses, matching NeMo's VAD
//!    post-processing. [`PostprocessingConfig`] controls each step.
//!
//! # Preparing audio
//!
//! The model expects **16 kHz, mono, `f32` samples in `[-1.0, 1.0]`** ([`SAMPLE_RATE`]).
//! The crate does not decode files or resample; use a crate such as `hound`
//! (WAV), `symphonia` (many formats) or `rubato` (resampling) first. Typical conversions:
//!
//! ```
//! // 16-bit PCM to f32
//! let pcm: Vec<i16> = vec![0, 16_384, -32_768];
//! let audio: Vec<f32> = pcm.iter().map(|&s| s as f32 / 32_768.0).collect();
//!
//! // Interleaved stereo to mono
//! let stereo: Vec<f32> = vec![0.1, 0.3, -0.2, 0.0];
//! let mono: Vec<f32> = stereo.chunks_exact(2).map(|lr| (lr[0] + lr[1]) / 2.0).collect();
//! # assert_eq!(audio[1], 0.5);
//! # assert_eq!(mono.len(), 2);
//! ```
//!
//! Audio at another sample rate will run but give wrong results, because the model
//! only saw 16 kHz features in training.
//!
//! # Timing
//!
//! Element `i` of [`frame_probs`](MarbleNetVad::frame_probs) describes the 20 ms of
//! audio starting at `i * FRAME_LENGTH_IN_SEC` seconds. For `n` samples there are
//! `ceil(get_seq_len(n) / 2)` frames, about `n / 320`. [`SpeechSegment`] times are in
//! seconds from the start of the audio passed in; to process a long stream in pieces,
//! add each piece's start offset yourself.
//!
//! To cut the speech out of the audio, use [`SpeechSegment::sample_range`]: padding can put
//! a segment's end after the end of the audio, and `sample_range` clamps it.
//!
//! # Tuning the output
//!
//! The defaults ([`PostprocessingConfig::default`]) match the reference Python
//! implementation. Common adjustments:
//!
//! - **Too many false detections (noise, music):** raise the thresholds, e.g.
//!   [`with_thresholds(0.5, 0.4)`](PostprocessingConfig::with_thresholds), or raise
//!   `min_duration_on` so short bursts are dropped.
//! - **Speech is cut off at the edges:** raise the padding with
//!   [`with_padding`](PostprocessingConfig::with_padding).
//! - **One utterance split into many segments:** raise `min_duration_off` so longer
//!   pauses are bridged.
//! - **Need per-frame decisions instead of segments:** compare the probabilities from
//!   [`frame_probs`](MarbleNetVad::frame_probs) with a threshold directly.
//!
//! # Using your own weights
//!
//! Any MarbleNet v2.0 export in the same `.npz` layout (BatchNorm folded, a JSON
//! `config` entry, see [`ModelConfig`]) can be loaded:
//!
//! ```no_run
//! use marblenet_vad::MarbleNetVad;
//!
//! # fn main() -> Result<(), marblenet_vad::VadError> {
//! let from_disk = MarbleNetVad::from_npz_file("my_model.npz")?;
//! // or compiled into your binary:
//! // let embedded = MarbleNetVad::from_npz_bytes(include_bytes!("my_model.npz"))?;
//! # Ok(())
//! # }
//! ```
//!
//! Loading treats the file as untrusted input: the config and every weight shape are
//! checked, so a corrupt or hostile file returns a [`VadError`] rather than panicking or
//! exhausting memory.
//!
//! # Threads and performance
//!
//! [`MarbleNetVad`] is immutable after loading and is `Send + Sync`. Load it once and
//! share it, for example in an [`Arc`](std::sync::Arc), to process many files in parallel:
//!
//! ```
//! # #[cfg(feature = "bundled-model")] {
//! use std::sync::Arc;
//! use std::thread;
//!
//! let vad = Arc::new(marblenet_vad::MarbleNetVad::bundled());
//! let handles: Vec<_> = (0..4)
//!     .map(|_| {
//!         let vad = Arc::clone(&vad);
//!         thread::spawn(move || vad.frame_probs(&vec![0.0; 16_000]).unwrap().len())
//!     })
//!     .collect();
//! for h in handles {
//!     assert_eq!(h.join().unwrap(), 50);
//! }
//! # }
//! ```
//!
//! [`frame_probs`](MarbleNetVad::frame_probs) processes the whole input at once, and
//! memory use grows with its length. For very long recordings, split the audio into
//! chunks of a few minutes and offset each chunk's segment times. Each output frame of
//! the bundled model depends on about 1.5 s of audio on either side (a 2.91 s receptive
//! field), so give each chunk 1.5 s of extra audio at both ends and discard the frames
//! from that margin if you need results identical to a single pass.
//!
//! # Errors
//!
//! Fallible functions return [`VadError`]. Loading can fail on I/O, a malformed archive,
//! a missing weight or an invalid config. Inference only fails when the input feature
//! count does not match the model ([`VadError::ShapeMismatch`]), which cannot happen with
//! [`frame_probs`](MarbleNetVad::frame_probs) on a model with 80 input features, such as
//! the bundled one.
//!
//! # Cargo features
//!
//! | Feature | Default | Effect |
//! |---|---|---|
//! | `bundled-model` | yes | Embeds the ~373 KB reference weights and enables [`MarbleNetVad::bundled`](MarbleNetVad#method.bundled) and [`Default`] for [`MarbleNetVad`]. |
//!
//! If you only load your own weights, leave the embedded file out of your binary:
//!
//! ```toml
//! [dependencies]
//! marblenet-vad = { version = "2", default-features = false }
//! ```
//!
//! # Model license
//!
//! The crate's source code is MIT OR Apache-2.0. The embedded weights are not: they
//! are licensed by NVIDIA Corporation under the NVIDIA Open Model License. The crate
//! ships the license and the required notice in its `models/` directory. If you
//! distribute a binary built with `bundled-model`, you distribute the model too, so pass
//! those two files on to your users.
//!
//! # Lower-level API and `ndarray`
//!
//! [`log_mel_spectrogram`], [`mel_filterbank`] and [`MarbleNetVad::forward`] take and
//! return [`ndarray`] types. The matching `ndarray` version is re-exported as
//! [`marblenet_vad::ndarray`](ndarray), so you do not need to keep your own dependency
//! in sync with this crate's.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

mod error;
mod features;
mod model;
mod npz;
mod postprocessing;

/// Re-export of the [`ndarray`](https://docs.rs/ndarray) version used by the lower-level API.
pub use ndarray;

pub use error::VadError;
pub use features::{
    get_seq_len, log_mel_spectrogram, mel_filterbank, HOP_LENGTH, LOG_GUARD, N_FFT, N_MELS, PAD_TO,
    PREEMPH, SAMPLE_RATE, WIN_LENGTH,
};
pub use model::{BlockConfig, MarbleNetVad, ModelConfig, FRAME_LENGTH_IN_SEC};
pub use postprocessing::{
    binarization, filtering, speech_segments, PostprocessingConfig, SpeechSegment, UNIT_FRAME_LEN,
};
