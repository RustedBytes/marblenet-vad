//! JNI bindings for [`marblenet_vad`], for Android apps and other JVM programs.
//!
//! This crate builds `libmarblenet_vad_jni.so`. It is used through the Java class
//! `com.rustedbytes.marblenetvad.MarbleNetVad` in this crate's `java/` directory; the
//! functions here are its `native` methods and are not meant to be called from Rust.
//!
//! A model is held on the Java side as an opaque `long` handle: a pointer to a boxed
//! [`MarbleNetVad`], created by one of the `native*` constructors and released by
//! `nativeFree`. Errors and panics never cross the FFI boundary: they become Java
//! exceptions (`IOException` for unreadable model files, `IllegalArgumentException` for
//! invalid models or arguments, `RuntimeException` for anything unexpected).

use jni::errors::{Error, Result, ThrowRuntimeExAndDefault};
use jni::objects::{JByteArray, JClass, JDoubleArray, JFloatArray, JString};
use jni::strings::JNIString;
use jni::sys::{jboolean, jdouble, jfloat, jlong};
use jni::{Env, EnvUnowned};
use marblenet_vad::{
    speech_segments, MarbleNetVad, PostprocessingConfig, VadError, FRAME_LENGTH_IN_SEC,
};

/// Throws `class` with `message` and returns the error that makes the caller bail out.
fn throw<T>(env: &mut Env<'_>, class: &str, message: impl AsRef<str>) -> Result<T> {
    env.throw_new(JNIString::new(class), JNIString::new(message))?;
    Err(Error::JavaException)
}

fn throw_vad_error<T>(env: &mut Env<'_>, err: &VadError) -> Result<T> {
    let class = match err {
        VadError::Io(_) => "java/io/IOException",
        _ => "java/lang/IllegalArgumentException",
    };
    throw(env, class, err.to_string())
}

fn into_handle(
    env: &mut Env<'_>,
    loaded: std::result::Result<MarbleNetVad, VadError>,
) -> Result<jlong> {
    match loaded {
        Ok(vad) => Ok(Box::into_raw(Box::new(vad)) as jlong),
        Err(err) => throw_vad_error(env, &err),
    }
}

/// Borrows the model behind a handle.
///
/// # Safety
///
/// `handle` must be 0 or a value returned by a `native*` constructor that has not been
/// passed to `nativeFree`. The Java class guarantees this.
unsafe fn model<'a>(env: &mut Env<'_>, handle: jlong) -> Result<&'a MarbleNetVad> {
    if handle == 0 {
        return throw(
            env,
            "java/lang/IllegalStateException",
            "MarbleNetVad is closed",
        );
    }
    // SAFETY: per this function's contract, a non-zero handle is a live Box<MarbleNetVad>.
    Ok(unsafe { &*(handle as *const MarbleNetVad) })
}

fn read_floats(env: &mut Env<'_>, array: &JFloatArray<'_>, name: &str) -> Result<Vec<f32>> {
    if array.is_null() {
        return throw(
            env,
            "java/lang/NullPointerException",
            format!("{name} is null"),
        );
    }
    let mut buf = vec![0.0_f32; array.len(env)?];
    array.get_region(env, 0, &mut buf)?;
    Ok(buf)
}

/// Loads the model embedded in the library (the `bundled-model` feature).
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_marblenetvad_MarbleNetVad_nativeBundled<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong> {
            #[cfg(feature = "bundled-model")]
            {
                into_handle(env, Ok(MarbleNetVad::bundled()))
            }
            #[cfg(not(feature = "bundled-model"))]
            {
                throw(
                    env,
                    "java/lang/UnsupportedOperationException",
                    "library built without the `bundled-model` feature: \
                     load weights with fromNpzBytes or fromNpzFile",
                )
            }
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Loads a MarbleNet v2.0 `.npz` model from bytes (for example an Android asset).
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_marblenetvad_MarbleNetVad_nativeFromNpzBytes<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    bytes: JByteArray<'local>,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong> {
            if bytes.is_null() {
                return throw(env, "java/lang/NullPointerException", "bytes is null");
            }
            let bytes = env.convert_byte_array(&bytes)?;
            into_handle(env, MarbleNetVad::from_npz_bytes(&bytes))
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Loads a MarbleNet v2.0 `.npz` model from a file path.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_marblenetvad_MarbleNetVad_nativeFromNpzFile<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    path: JString<'local>,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong> {
            if path.is_null() {
                return throw(env, "java/lang/NullPointerException", "path is null");
            }
            let path = path.try_to_string(env)?;
            into_handle(env, MarbleNetVad::from_npz_file(path))
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Releases a model. A zero handle is ignored.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_marblenetvad_MarbleNetVad_nativeFree<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    unowned_env
        .with_env(|_env| -> Result<()> {
            if handle != 0 {
                // SAFETY: the Java class passes each handle from a constructor here once,
                // after which it no longer uses it.
                drop(unsafe { Box::from_raw(handle as *mut MarbleNetVad) });
            }
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>();
}

/// Speech probability per 20 ms frame for 16 kHz mono audio in `[-1, 1]`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_marblenetvad_MarbleNetVad_nativeFrameProbs<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    audio: JFloatArray<'local>,
) -> JFloatArray<'local> {
    unowned_env
        .with_env(|env| -> Result<JFloatArray<'local>> {
            // SAFETY: see `model`; the Java class only passes live handles.
            let vad = unsafe { model(env, handle)? };
            let audio = read_floats(env, &audio, "audio")?;
            let probs = match vad.frame_probs(&audio) {
                Ok(probs) => probs,
                Err(err) => return throw_vad_error(env, &err),
            };
            let out = JFloatArray::new(env, probs.len())?;
            out.set_region(env, 0, &probs)?;
            Ok(out)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Turns frame probabilities into speech segments, returned flat as
/// `[start0, end0, start1, end1, ...]` in seconds.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_marblenetvad_MarbleNetVad_nativeSpeechSegments<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    probs: JFloatArray<'local>,
    onset: jfloat,
    offset: jfloat,
    pad_onset: jdouble,
    pad_offset: jdouble,
    min_duration_on: jdouble,
    min_duration_off: jdouble,
    filter_speech_first: jboolean,
) -> JDoubleArray<'local> {
    unowned_env
        .with_env(|env| -> Result<JDoubleArray<'local>> {
            let probs = read_floats(env, &probs, "probs")?;
            let cfg = PostprocessingConfig::default()
                .with_thresholds(onset, offset)
                .with_padding(pad_onset, pad_offset)
                .with_min_durations(min_duration_on, min_duration_off)
                .with_filter_speech_first(filter_speech_first);
            let flat: Vec<f64> = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &cfg)
                .iter()
                .flat_map(|seg| [seg.start, seg.end])
                .collect();
            let out = JDoubleArray::new(env, flat.len())?;
            out.set_region(env, 0, &flat)?;
            Ok(out)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}
