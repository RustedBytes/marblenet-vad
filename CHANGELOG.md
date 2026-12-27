# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.2.0]

### Added

- `marblenet-vad-jni`: JNI bindings for Android and other JVMs, with a Java wrapper class
  (`com.rustedbytes.marblenetvad.MarbleNetVad`). Its `bundled-model` feature (default)
  embeds the reference weights.
- Release workflow: on every pushed tag, builds `libmarblenet_vad_jni.so` for the four
  Android ABIs and attaches `marblenet-vad-jni-android-<tag>.zip` to the GitHub release.

## [2.1.0]

### Added

- `SpeechSegment::sample_range(num_samples)`: the segment as a range of samples, clamped
  to the audio. Segments that reach the end of the recording are padded past it (by
  `pad_offset` plus 10 ms), so slicing the audio with their unclamped times panicked.

## [2.0.0]

Model outputs are bit-identical to 1.0.1.

### Changed (breaking)

- Upgraded `ndarray` from 0.16 to 0.17. It appears in the public API
  (`MarbleNetVad::forward`, `log_mel_spectrogram`, `mel_filterbank` and the
  `marblenet_vad::ndarray` re-export), so callers of those functions must use
  `ndarray` 0.17, for example through `marblenet_vad::ndarray`. Code that only uses
  `frame_probs` and `speech_segments` needs no changes.
- Minimum supported Rust version is now 1.101 (`rust-version` is set in `Cargo.toml`).

### Changed

- Upgraded `zip` from 2.6 to 9.10 (internal; its errors stay wrapped in `VadError`).
  Deflate-compressed archives are decoded with the pure-Rust `zlib-rs` backend.
- Pure functions (`speech_segments`, `binarization`, `filtering`,
  `log_mel_spectrogram`, `mel_filterbank`, `get_seq_len`, `MarbleNetVad::config`)
  are `#[must_use]`.
- Gap filling in `filtering` runs in linear instead of quadratic time, with the same
  results.
- The crate is checked with `clippy::pedantic`; the release profile of this
  repository uses `trim-paths = "object"` (Rust 1.101) so built binaries do not
  contain local paths.

### Migrating from 1.x

- Update `ndarray` to 0.17 if you call `forward`, `log_mel_spectrogram` or
  `mel_filterbank` with your own `ndarray` types, or use `marblenet_vad::ndarray`.

## [1.0.1]

No API changes. Model outputs are bit-identical to 1.0.0.

### Changed

- Removed the `ndarray-npy` dependency. The crate now decodes the `float32` `.npy`
  entries itself, which drops 15 crates from the dependency tree, including a parser
  generator with proc-macros (`pest`) and `psm`, whose build script compiles assembly
  and can complicate cross-compilation.

### Fixed

- Models whose weights were saved with `fortran_order: True` no longer panic during
  inference ("w is standard C-contiguous"); they load and give the same results as
  C-ordered weights.

## [1.0.0]

First stable release. Model outputs are unchanged from 0.1.0 (verified bit-for-bit
on the reference model).

### Changed (breaking)

- `MarbleNetVad::frame_probs` returns `Vec<f32>` instead of `ndarray::Array1<f32>`.
- `VadError` is `#[non_exhaustive]` and no longer exposes dependency error types.
  The `Zip`, `Npy`, `Json` and `InvalidNpyString` variants are merged into
  `InvalidArchive`, which keeps the underlying error as its `source()`.
  `UnsupportedConv` is replaced by `InvalidConfig`.
- `PostprocessingConfig`, `SpeechSegment`, `ModelConfig` and `BlockConfig` are
  `#[non_exhaustive]`, so they can no longer be built with struct literals.
- Modules (`error`, `features`, `model`, `npz`, `postprocessing`) are private.
  Everything public is re-exported from the crate root.
- `merge_overlap_segments` is no longer public.

### Added

- The `speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en` weights are embedded in the
  crate behind the default `bundled-model` feature. Load them with
  `MarbleNetVad::bundled()` or `MarbleNetVad::default()`; no download is needed.
  The weights are licensed by NVIDIA Corporation under the NVIDIA Open Model
  License, shipped in `models/` with its notice.
- Builder methods on `PostprocessingConfig`: `with_thresholds`, `with_padding`,
  `with_min_durations`, `with_filter_speech_first`.
- Re-export of the `ndarray` version used by the lower-level API as
  `marblenet_vad::ndarray`.
- `Debug` for `MarbleNetVad`; `PartialEq` and `Eq` for `ModelConfig` and `BlockConfig`.
- `repository`, `documentation` and `readme` metadata, and `LICENSE-MIT` /
  `LICENSE-APACHE` files.
- The package `license` is now `(MIT OR Apache-2.0) AND LicenseRef-NVIDIA-Open-Model-License`:
  the source code is MIT OR Apache-2.0, and the embedded weights are under the
  NVIDIA Open Model License.

### Fixed

- Loading an untrusted or corrupt `.npz` now returns an error instead of panicking
  or exhausting memory:
  - The config is range-checked (non-zero sizes, odd kernels, bounded stride and
    dilation).
  - Every weight shape is checked against the config, so a model that loads cannot
    make `forward` panic.
  - Entries are capped at 64 MiB, and an `.npy` header's declared shape must match
    its payload size before any array is allocated.
  - Crafted string headers in `config.npy` can no longer overflow.

### Migrating from 0.1

- **Model loading:** you can drop the download step and use
  `MarbleNetVad::bundled()`. If you keep loading your own file, consider
  `default-features = false` to leave the embedded weights out of your binary.
- **Frame probabilities:** pass the result straight to `speech_segments`:

  ```rust
  // 0.1
  let segments = speech_segments(probs.as_slice().unwrap(), FRAME_LENGTH_IN_SEC, &cfg);
  // 1.0
  let segments = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &cfg);
  ```

- **Custom post-processing config:** replace struct literals with the builders:

  ```rust
  // 0.1
  let cfg = PostprocessingConfig { onset: 0.5, offset: 0.4, ..Default::default() };
  // 1.0
  let cfg = PostprocessingConfig::default().with_thresholds(0.5, 0.4);
  ```

  Assigning a field (`cfg.onset = 0.5;`) still works.

- **Matching on `VadError`:** add a wildcard arm, and match `InvalidArchive { .. }`
  where you previously matched `Zip`, `Npy`, `Json` or `InvalidNpyString`.
- **Module paths:** replace `marblenet_vad::model::MarbleNetVad` (and similar)
  with `marblenet_vad::MarbleNetVad`.
- **`ndarray` users** of `forward` or `log_mel_spectrogram` can use
  `marblenet_vad::ndarray` to get the matching version.

## [0.1.0]

Initial release.

[2.2.0]: https://github.com/RustedBytes/marblenet-vad/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/RustedBytes/marblenet-vad/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/RustedBytes/marblenet-vad/compare/v1.0.1...v2.0.0
[1.0.1]: https://github.com/RustedBytes/marblenet-vad/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/RustedBytes/marblenet-vad/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/RustedBytes/marblenet-vad/releases/tag/v0.1.0
