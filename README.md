# marblenet-vad

Pure-Rust [`ndarray`](https://docs.rs/ndarray) inference crate for the NumPy (`.npz`) variant of [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en) (and compatible MarbleNet v2.0 `.npz` exports), ported directly from the Python reference in [`speech-uk/vad-marblenet`](https://huggingface.co/spaces/speech-uk/vad-marblenet/tree/main).

## Features

- **No ONNX Runtime or PyTorch dependency** — runs directly on the BatchNorm-folded `.npz` weights using `ndarray`.
- **NeMo-exact log-mel spectrogram** (`features.rs`) — 16 kHz mono, 25 ms symmetric Hann window (`400`), 10 ms hop (`160`), 512-point real FFT (`realfft`), 80 Slaney mel bands, pre-emphasis `0.97`, `ln(x + 2^-24)`, `pad_to = 2`.
- **Cache-blocked MarbleNet encoder + folded binary head** (`model.rs`) — depthwise + pointwise separable 1D convolutions, dilated convolutions, 1x1 residual branches, and folded `sigmoid(l1 - l0)` output (1 speech probability per 20 ms frame).
- **NeMo-compatible VAD post-processing** (`postprocessing.rs`) — hysteresis binarization (`onset`/`offset`), padding, short speech removal, short gap filling, and RTTM-matching segment rounding.

## Downloading the Model Weights

Download the NumPy `.npz` weights (`~373 KB`) from Hugging Face:

```bash
curl -L -o frame_vad_marblenet_v2.0_ft_uk_ru_en.npz \
  https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en/resolve/main/frame_vad_marblenet_v2.0_ft_uk_ru_en.npz
```

## Library Usage

Add `marblenet-vad` to your `Cargo.toml` and run inference on 16 kHz mono `f32` audio samples:

```rust
use marblenet_vad::{
    speech_segments, MarbleNetVad, PostprocessingConfig, FRAME_LENGTH_IN_SEC,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vad = MarbleNetVad::from_npz_file("frame_vad_marblenet_v2.0_ft_uk_ru_en.npz")?;

    // Mono 16 kHz float32 waveform in [-1.0, 1.0]
    let audio = vec![0.0_f32; 16_000];
    let probs = vad.frame_probs(&audio)?; // shape: [T / 2], 20 ms per frame

    let cfg = PostprocessingConfig::default();
    let segments = speech_segments(probs.as_slice().unwrap(), FRAME_LENGTH_IN_SEC, &cfg);

    for seg in segments {
        println!("{:.4}s -> {:.4}s ({:.4}s)", seg.start, seg.end, seg.duration);
    }
    Ok(())
}
```

You can also load weights from an embedded byte slice via `MarbleNetVad::from_npz_bytes(include_bytes!(...))` or run directly on precomputed `[80, T]` log-mel features via `vad.forward(features.view())`.

## CLI Example

```bash
cargo run --release --example vad -- frame_vad_marblenet_v2.0_ft_uk_ru_en.npz audio_16khz.wav
```

## Testing

```bash
cargo test
```

## License

Crate source code is dual-licensed under MIT or Apache-2.0. The `speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en` model weights are distributed under the NVIDIA Open Model License.
