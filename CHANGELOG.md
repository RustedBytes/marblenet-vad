# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[1.0.1]: https://github.com/RustedBytes/marblenet-vad/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/RustedBytes/marblenet-vad/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/RustedBytes/marblenet-vad/releases/tag/v0.1.0
