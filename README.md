# marblenet-vad

[![Crates.io](https://img.shields.io/crates/v/marblenet-vad.svg)](https://crates.io/crates/marblenet-vad)
[![Docs.rs](https://docs.rs/marblenet-vad/badge.svg)](https://docs.rs/marblenet-vad)
[![License](https://img.shields.io/crates/l/marblenet-vad.svg)](#license)

Pure-Rust voice activity detection (VAD) built on [`ndarray`](https://docs.rs/ndarray). It runs the NumPy (`.npz`) build of [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en) and compatible MarbleNet v2.0 `.npz` exports. The code is a direct port of the Python reference in [`speech-uk/vad-marblenet`](https://huggingface.co/spaces/speech-uk/vad-marblenet/tree/main).

The crate is published on [crates.io](https://crates.io/crates/marblenet-vad). API docs are on [docs.rs](https://docs.rs/marblenet-vad).

## Features

- **No ONNX Runtime, PyTorch or native libraries.** Inference runs on the BatchNorm-folded `.npz` weights with plain `ndarray`.
- **NeMo-exact log-mel features:** 16 kHz mono, 25 ms symmetric Hann window (400 samples), 10 ms hop (160), 512-point real FFT (`realfft`), 80 Slaney mel bands, pre-emphasis `0.97`, `ln(x + 2^-24)`, `pad_to = 2`.
- **MarbleNet encoder with a folded binary head:** depthwise and pointwise separable 1D convolutions, dilated convolutions, 1x1 residual branches, and a folded `sigmoid(l1 - l0)` output. It produces one speech probability per 20 ms frame.
- **NeMo-compatible post-processing:** hysteresis binarization (`onset`/`offset`), padding, short-segment removal, short-gap filling, and segment rounding that matches the RTTM output.
- **Safe on untrusted model files.** The loader checks the config and every weight shape, and caps entry sizes. A corrupt or malicious `.npz` returns an error instead of panicking or exhausting memory.
- **Thread-safe.** `MarbleNetVad` is `Send + Sync`; load it once and share it across threads.

## Installation

Requires Rust 1.101 or newer.

```bash
cargo add marblenet-vad
```

Or add it to `Cargo.toml` yourself:

```toml
[dependencies]
marblenet-vad = "2"
```

## Model weights

The crate embeds the [`speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en) weights (`.npz`, about 373 KB), so it works without downloading anything. `MarbleNetVad::bundled()` (or `MarbleNetVad::default()`) loads them.

To use different MarbleNet v2.0 `.npz` weights, load them with `MarbleNetVad::from_npz_file`, `from_npz_bytes` or `from_npz_reader`. If you never use the embedded model, turn off the default `bundled-model` feature to leave the weights out of your binary:

```toml
[dependencies]
marblenet-vad = { version = "2", default-features = false }
```

## Usage

Input must be 16 kHz mono `f32` samples in `[-1.0, 1.0]`. Resample and downmix before calling the model.

```rust
use marblenet_vad::{speech_segments, MarbleNetVad, PostprocessingConfig, FRAME_LENGTH_IN_SEC};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vad = MarbleNetVad::bundled(); // or MarbleNetVad::from_npz_file("my_model.npz")?

    let audio = vec![0.0_f32; 16_000]; // 1 s of 16 kHz mono audio
    let probs = vad.frame_probs(&audio)?; // one speech probability per 20 ms frame

    let cfg = PostprocessingConfig::default();
    let segments = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &cfg);

    for seg in segments {
        println!("{:.4}s -> {:.4}s ({:.4}s)", seg.start, seg.end, seg.duration);
    }
    Ok(())
}
```

Other entry points:

- `MarbleNetVad::from_npz_file(path)` loads your own weights from disk.
- `MarbleNetVad::from_npz_bytes(include_bytes!("my_model.npz"))` embeds your own weights in your binary.
- `MarbleNetVad::from_npz_reader(reader)` loads from any `Read + Seek` source.
- `vad.forward(features.view())` runs the model on precomputed `[80, T]` log-mel features, for example from `log_mel_spectrogram`. These lower-level functions use `ndarray` types; the matching version is re-exported as `marblenet_vad::ndarray`.
- `binarization` and `filtering` expose the post-processing steps one at a time.
- `seg.sample_range(audio.len())` gives a segment as a range of samples, clamped to the audio, for example to pass
  the speech to a recognizer: `&audio[seg.sample_range(audio.len())]`. Padding can put a segment's `end` after the
  end of the audio, so do not slice with the raw times.

### Post-processing settings

`PostprocessingConfig::default()` uses the same values as the `speech-uk/vad-marblenet` Space. Adjust them with the `with_*` methods:

```rust
let cfg = PostprocessingConfig::default()
    .with_thresholds(0.5, 0.4)      // onset, offset
    .with_padding(0.1, 0.1)         // pad_onset, pad_offset (s)
    .with_min_durations(0.25, 0.1); // min_duration_on, min_duration_off (s)
```

| Field                 | Default | Meaning                                                 |
| --------------------- | ------- | ------------------------------------------------------- |
| `onset`               | `0.3`   | Probability that starts a speech segment                |
| `offset`              | `0.3`   | Probability that ends a speech segment                  |
| `pad_onset`           | `0.2`   | Seconds of padding added before each segment            |
| `pad_offset`          | `0.2`   | Seconds of padding added after each segment             |
| `min_duration_on`     | `0.2`   | Speech segments shorter than this (s) are dropped       |
| `min_duration_off`    | `0.3`   | Gaps shorter than this (s) are filled                   |
| `filter_speech_first` | `true`  | Drop short speech before filling short gaps             |

## Command-line example

The repository includes a small CLI that reads a 16 kHz WAV file (multi-channel input is downmixed to mono) and prints the detected segments. It uses the embedded model unless you pass a model path:

```bash
git clone https://github.com/RustedBytes/marblenet-vad
cd marblenet-vad
cargo run --release --example vad -- audio_16khz.wav
cargo run --release --example vad -- audio_16khz.wav path/to/model.npz
```

## Android and JVM (JNI)

The [`marblenet-vad-jni`](marblenet-vad-jni/) crate in this repository wraps the library
for Java and Kotlin. Every tagged release on GitHub has prebuilt Android libraries
(`arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`) and the Java wrapper class in
`marblenet-vad-jni-android-<tag>.zip`. See [its README](marblenet-vad-jni/README.md).

## Testing

```bash
cargo test
```

An ignored parity test compares features and probabilities against reference vectors exported from the Python implementation. It uses the embedded model unless `MARBLENET_NPZ` points to another file:

```bash
MARBLENET_REF_NPZ=/path/to/ref_test_vectors.npz cargo test -- --ignored --nocapture
```

## License

The crate's source code is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The embedded model weights in [`models/`](models) are not covered by that license. They are a fine-tune of [`nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0`](https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0), licensed by NVIDIA Corporation under the NVIDIA Open Model License. The crate includes a copy of that license ([`models/LICENSE-NVIDIA-OPEN-MODEL.txt`](models/LICENSE-NVIDIA-OPEN-MODEL.txt)) and the required notice ([`models/NOTICE`](models/NOTICE)). If you ship a binary built with the default `bundled-model` feature, you redistribute the model, so pass both files on to your users as well.
