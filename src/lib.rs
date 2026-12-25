//! Pure-Rust [`ndarray`] inference for Frame VAD MarbleNet v2.0 (`.npz` NumPy weights),
//! targeting [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en)
//! and compatible MarbleNet `.npz` exports from [`speech-uk/vad-marblenet`](https://huggingface.co/spaces/speech-uk/vad-marblenet).
//!
//! # Quick start
//!
//! ```no_run
//! use marblenet_vad::{
//!     MarbleNetVad, PostprocessingConfig, FRAME_LENGTH_IN_SEC, speech_segments,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let vad = MarbleNetVad::from_npz_file("frame_vad_marblenet_v2.0_ft_uk_ru_en.npz")?;
//!
//! // Mono 16 kHz f32 audio in [-1.0, 1.0]
//! let audio = vec![0.0_f32; 16_000];
//! let probs = vad.frame_probs(&audio)?; // one speech probability per 20 ms frame
//!
//! let segments = speech_segments(
//!     probs.as_slice().unwrap(),
//!     FRAME_LENGTH_IN_SEC,
//!     &PostprocessingConfig::default(),
//! );
//! for seg in segments {
//!     println!("{:.4}s -> {:.4}s ({:.4}s)", seg.start, seg.end, seg.duration);
//! }
//! # Ok(())
//! # }
//! ```

pub mod error;
pub mod features;
pub mod model;
pub mod npz;
pub mod postprocessing;

pub use error::VadError;
pub use features::{
    get_seq_len, log_mel_spectrogram, mel_filterbank, HOP_LENGTH, LOG_GUARD, N_FFT, N_MELS, PAD_TO,
    PREEMPH, SAMPLE_RATE, WIN_LENGTH,
};
pub use model::{BlockConfig, MarbleNetVad, ModelConfig, FRAME_LENGTH_IN_SEC};
pub use postprocessing::{
    binarization, filtering, speech_segments, PostprocessingConfig, SpeechSegment, UNIT_FRAME_LEN,
};
