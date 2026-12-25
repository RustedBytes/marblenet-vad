//! Minimal CLI example: run MarbleNet VAD on a 16 kHz mono WAV file.
//!
//! Usage:
//! ```bash
//! # bundled model
//! cargo run --release --example vad -- audio.wav
//! # your own weights
//! cargo run --release --example vad -- audio.wav path/to/model.npz
//! ```

use std::env;
use std::error::Error;

use marblenet_vad::{
    speech_segments, MarbleNetVad, PostprocessingConfig, FRAME_LENGTH_IN_SEC, SAMPLE_RATE,
};

#[expect(
    clippy::cast_precision_loss,
    reason = "PCM samples and channel counts fit f32, the model's sample type"
)]
fn read_wav_mono_f32(path: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate as usize != SAMPLE_RATE {
        return Err(format!(
            "expected {} Hz WAV, got {} Hz (resample first)",
            SAMPLE_RATE, spec.sample_rate
        )
        .into());
    }
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f32) / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    if channels == 1 {
        Ok(interleaved)
    } else {
        Ok(interleaved
            .chunks_exact(channels)
            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
            .collect())
    }
}

#[cfg(feature = "bundled-model")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "same signature as the variant built without `bundled-model`"
)]
fn load_bundled() -> Result<MarbleNetVad, Box<dyn Error>> {
    Ok(MarbleNetVad::bundled())
}

#[cfg(not(feature = "bundled-model"))]
fn load_bundled() -> Result<MarbleNetVad, Box<dyn Error>> {
    Err("built without the `bundled-model` feature: pass a model path".into())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts are far below 2^52; only used for display"
)]
fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: vad <audio_16khz.wav> [model.npz]";
    let mut args = env::args().skip(1);
    let wav_path = args.next().ok_or(USAGE)?;
    let vad = match args.next() {
        Some(model_path) => MarbleNetVad::from_npz_file(&model_path)?,
        None => load_bundled()?,
    };
    let audio = read_wav_mono_f32(&wav_path)?;
    let probs = vad.frame_probs(&audio)?;

    let cfg = PostprocessingConfig::default();
    let segments = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &cfg);

    println!(
        "Audio: {:.2}s ({} frames @ 20 ms), detected {} speech segment(s):",
        audio.len() as f64 / SAMPLE_RATE as f64,
        probs.len(),
        segments.len()
    );
    for (idx, seg) in segments.iter().enumerate() {
        println!(
            "  [{idx}] {:8.4}s -> {:8.4}s (duration {:.4}s)",
            seg.start, seg.end, seg.duration
        );
    }
    Ok(())
}
