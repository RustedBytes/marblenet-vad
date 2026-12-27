# marblenet-vad-jni

JNI bindings for [`marblenet-vad`](https://crates.io/crates/marblenet-vad), for Android
apps (and any other JVM program). The library is `libmarblenet_vad_jni.so`. You use it
through the Java class `com.rustedbytes.marblenetvad.MarbleNetVad` in `java/`.

## Prebuilt Android libraries

Each tagged release on GitHub has a `marblenet-vad-jni-android-<tag>.zip` asset with:

```
jniLibs/arm64-v8a/libmarblenet_vad_jni.so
jniLibs/armeabi-v7a/libmarblenet_vad_jni.so
jniLibs/x86_64/libmarblenet_vad_jni.so
jniLibs/x86/libmarblenet_vad_jni.so
java/com/rustedbytes/marblenetvad/MarbleNetVad.java
licenses/            MIT, Apache-2.0, NVIDIA Open Model License + NOTICE
```

The libraries are built for Android API 21 and newer, with 16 KB page alignment, and
include the bundled model.

To add them to an app:

1. Copy `jniLibs/` to `app/src/main/jniLibs/`.
2. Copy `java/com/...` to `app/src/main/java/com/...`. Keep the package name: the native
   symbols are bound to `com.rustedbytes.marblenetvad.MarbleNetVad`.
3. The default R8/ProGuard rules (`proguard-android-optimize.txt`) already keep the names
   of native methods. If you use custom rules, add:
   ```
   -keepclasseswithmembernames class com.rustedbytes.marblenetvad.MarbleNetVad { native <methods>; }
   ```

## Usage

Audio must be **16 kHz mono**, as floats in `[-1, 1]` or as 16-bit PCM (`short[]`, the
format of `AudioRecord` with `ENCODING_PCM_16BIT`).

```kotlin
import com.rustedbytes.marblenetvad.MarbleNetVad

// Load once and reuse; the model is thread-safe.
val vad = MarbleNetVad.bundled()

val pcm: ShortArray = /* 16 kHz mono recording */
for (seg in vad.detect(pcm)) {
    Log.d("vad", "speech from ${seg.start}s to ${seg.end}s")
    val speech = pcm.copyOfRange(seg.startSample(pcm.size), seg.endSample(pcm.size))
}

// Per-frame probabilities (one per 20 ms) and custom post-processing:
val probs = vad.frameProbs(pcm)
val config = MarbleNetVad.Config().apply { onset = 0.5f; offset = 0.4f }
val segments = MarbleNetVad.speechSegments(probs, config)

vad.close() // frees the native memory
```

Other weights in the MarbleNet v2.0 `.npz` format can be loaded with
`MarbleNetVad.fromNpzBytes(assets.open("model.npz").readBytes())` or
`MarbleNetVad.fromNpzFile(path)`.

Errors become Java exceptions: `IOException` (model file cannot be read),
`IllegalArgumentException` (invalid model), `IllegalStateException` (instance closed),
`NullPointerException` (null input).

`MarbleNetVad` instances can be shared between threads. Do not call `close()` while
another thread is still using the instance.

## Building yourself

```bash
rustup target add aarch64-linux-android
# with the NDK's clang as the linker, e.g. through cargo-ndk:
cargo ndk -t arm64-v8a build -p marblenet-vad-jni --profile release-jni
```

| Feature | Default | Effect |
|---|---|---|
| `bundled-model` | yes | Embeds the ~373 KB reference weights and enables `MarbleNetVad.bundled()`. Build with `--no-default-features` to leave them out; `bundled()` then throws `UnsupportedOperationException`. |

The same library builds for desktop JVMs (`cargo build -p marblenet-vad-jni --profile
release-jni`, then run Java with `-Djava.library.path=target/release-jni`).

## License

The code is MIT OR Apache-2.0. The bundled weights are licensed by NVIDIA Corporation
under the NVIDIA Open Model License. If you ship an app with the bundled model, include
the files from `licenses/`.
