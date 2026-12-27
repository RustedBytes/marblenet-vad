package com.rustedbytes.marblenetvad;

import java.io.IOException;
import java.util.Locale;

/**
 * Voice activity detection with MarbleNet v2.0, backed by the native library
 * {@code libmarblenet_vad_jni.so}.
 *
 * <p>Input audio must be 16 kHz, mono, with float samples in {@code [-1, 1]} (or 16-bit PCM,
 * see {@link #frameProbs(short[])}).
 *
 * <pre>{@code
 * try (MarbleNetVad vad = MarbleNetVad.bundled()) {
 *     for (MarbleNetVad.Segment s : vad.detect(audio)) {
 *         Log.d("vad", "speech " + s.start + "s .. " + s.end + "s");
 *     }
 * }
 * }</pre>
 *
 * <p>A loaded model is immutable: one instance may be shared by many threads. Load it once
 * and reuse it. Call {@link #close()} to free the native memory, and do not close an
 * instance while another thread is still using it.
 */
public final class MarbleNetVad implements AutoCloseable {
    /** Sample rate the model expects, in Hz. */
    public static final int SAMPLE_RATE = 16_000;
    /** Duration of one output frame of {@link #frameProbs(float[])}, in seconds. */
    public static final double FRAME_LENGTH_SEC = 0.02;

    static {
        System.loadLibrary("marblenet_vad_jni");
    }

    private long handle;

    private MarbleNetVad(long handle) {
        this.handle = handle;
    }

    /**
     * Loads the model embedded in the native library.
     *
     * @throws UnsupportedOperationException if the library was built without the
     *     {@code bundled-model} feature
     */
    public static MarbleNetVad bundled() {
        return new MarbleNetVad(nativeBundled());
    }

    /**
     * Loads a MarbleNet v2.0 {@code .npz} model from memory, for example read from an
     * Android asset.
     *
     * @throws IllegalArgumentException if the bytes are not a valid model
     */
    public static MarbleNetVad fromNpzBytes(byte[] npz) {
        return new MarbleNetVad(nativeFromNpzBytes(npz));
    }

    /**
     * Loads a MarbleNet v2.0 {@code .npz} model from a file.
     *
     * @throws IOException if the file cannot be read
     * @throws IllegalArgumentException if the file is not a valid model
     */
    public static MarbleNetVad fromNpzFile(String path) throws IOException {
        return new MarbleNetVad(nativeFromNpzFile(path));
    }

    /**
     * Speech probability for each 20 ms frame of the audio: element {@code i} covers the
     * audio from {@code i * FRAME_LENGTH_SEC} seconds.
     *
     * @param audio 16 kHz mono samples in {@code [-1, 1]}
     */
    public float[] frameProbs(float[] audio) {
        long h;
        synchronized (this) {
            checkOpen();
            h = handle;
        }
        return nativeFrameProbs(h, audio);
    }

    /** Same as {@link #frameProbs(float[])} for 16-bit PCM samples. */
    public float[] frameProbs(short[] pcm) {
        return frameProbs(pcmToFloat(pcm));
    }

    /** Speech segments in the audio, with the default post-processing. */
    public Segment[] detect(float[] audio) {
        return detect(audio, new Config());
    }

    /** Speech segments in the audio. */
    public Segment[] detect(float[] audio, Config config) {
        return speechSegments(frameProbs(audio), config);
    }

    /** Speech segments in 16-bit PCM audio, with the default post-processing. */
    public Segment[] detect(short[] pcm) {
        return detect(pcmToFloat(pcm), new Config());
    }

    /** Speech segments in 16-bit PCM audio. */
    public Segment[] detect(short[] pcm, Config config) {
        return detect(pcmToFloat(pcm), config);
    }

    /** Turns the output of {@link #frameProbs(float[])} into speech segments. */
    public static Segment[] speechSegments(float[] probs, Config config) {
        double[] flat = nativeSpeechSegments(
                probs,
                config.onset,
                config.offset,
                config.padOnset,
                config.padOffset,
                config.minDurationOn,
                config.minDurationOff,
                config.filterSpeechFirst);
        Segment[] segments = new Segment[flat.length / 2];
        for (int i = 0; i < segments.length; i++) {
            segments[i] = new Segment(flat[2 * i], flat[2 * i + 1]);
        }
        return segments;
    }

    /** Converts 16-bit PCM to floats in {@code [-1, 1]}. */
    public static float[] pcmToFloat(short[] pcm) {
        float[] out = new float[pcm.length];
        for (int i = 0; i < pcm.length; i++) {
            out[i] = pcm[i] / 32768.0f;
        }
        return out;
    }

    /** Frees the native model. Further calls on this instance throw. Idempotent. */
    @Override
    public synchronized void close() {
        if (handle != 0) {
            nativeFree(handle);
            handle = 0;
        }
    }

    private void checkOpen() {
        if (handle == 0) {
            throw new IllegalStateException("MarbleNetVad is closed");
        }
    }

    /** A stretch of speech, in seconds from the start of the audio. */
    public static final class Segment {
        public final double start;
        public final double end;

        public Segment(double start, double end) {
            this.start = start;
            this.end = end;
        }

        public double duration() {
            return end - start;
        }

        /**
         * First sample of the segment in audio of {@code numSamples} samples, clamped to the
         * audio.
         */
        public int startSample(int numSamples) {
            return toSample(start, numSamples);
        }

        /**
         * End (exclusive) sample of the segment in audio of {@code numSamples} samples,
         * clamped to the audio: padding can put {@link #end} past the end of the recording.
         */
        public int endSample(int numSamples) {
            return Math.max(startSample(numSamples), toSample(end, numSamples));
        }

        private static int toSample(double seconds, int numSamples) {
            long s = Math.round(Math.max(0.0, seconds) * SAMPLE_RATE);
            return (int) Math.min(s, numSamples);
        }

        @Override
        public String toString() {
            return String.format(Locale.ROOT, "Segment[%.4fs .. %.4fs]", start, end);
        }
    }

    /**
     * Post-processing settings. The defaults match the Rust crate's
     * {@code PostprocessingConfig::default()}.
     */
    public static final class Config {
        /** A segment starts at the first frame with probability above this. */
        public float onset = 0.3f;
        /** A segment ends at the first frame with probability below this. */
        public float offset = 0.3f;
        /** Seconds added before each segment. */
        public double padOnset = 0.2;
        /** Seconds added after each segment. */
        public double padOffset = 0.2;
        /** Segments shorter than this many seconds are dropped. */
        public double minDurationOn = 0.2;
        /** Pauses shorter than this many seconds are filled. */
        public double minDurationOff = 0.3;
        /** Drop short segments before filling short pauses. */
        public boolean filterSpeechFirst = true;
    }

    private static native long nativeBundled();

    private static native long nativeFromNpzBytes(byte[] npz);

    private static native long nativeFromNpzFile(String path) throws IOException;

    private static native void nativeFree(long handle);

    private static native float[] nativeFrameProbs(long handle, float[] audio);

    private static native double[] nativeSpeechSegments(
            float[] probs,
            float onset,
            float offset,
            double padOnset,
            double padOffset,
            double minDurationOn,
            double minDurationOff,
            boolean filterSpeechFirst);
}
