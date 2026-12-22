package com.rwkv.duplex.rwkv_duplex_app

import android.Manifest
import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.Process
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Hardware-AEC Full-Duplex Audio Engine for Android (optimized for OnePlus 15 / Snapdragon 8 Elite Gen 5).
 *
 * - Capture: 16 kHz mono PCM16, 80 ms frames (1280 samples / 2560 bytes), VOICE_COMMUNICATION + HW AEC/NS/AGC.
 * - Playback: 24 kHz low-latency AudioTrack with streaming queue, 30 ms click-free cosine fade-out on barge-in,
 *   polite soft-ducking gain ramping, 16 kHz -> 24 kHz linear resampling for local SparkTTS, and segment playback ACK.
 */
class DuplexAudioPlugin(
    private val activity: Activity,
    messenger: BinaryMessenger,
) : MethodChannel.MethodCallHandler {

    companion object {
        const val METHOD_CHANNEL = "com.rwkv.duplex/audio"
        const val MIC_EVENT_CHANNEL = "com.rwkv.duplex/mic_pcm"
        const val PLAYBACK_EVENT_CHANNEL = "com.rwkv.duplex/playback_events"
        const val REQ_RECORD_AUDIO = 7016

        private const val CAPTURE_RATE = 16000
        private const val FRAME_SAMPLES = 1280 // 80 ms @ 16 kHz
        private const val PLAYBACK_RATE = 24000
        private const val FADE_OUT_SAMPLES = 720 // 30 ms @ 24 kHz
        private const val WAVE_BINS = 32
    }

    private data class PlaybackChunk(
        val generation: Int,
        val turnId: Int,
        val segIndex: Int,
        val pcm24k: ShortArray,
        val isLast: Boolean,
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val methodChannel = MethodChannel(messenger, METHOD_CHANNEL)
    private val micEventChannel = EventChannel(messenger, MIC_EVENT_CHANNEL)
    private val playbackEventChannel = EventChannel(messenger, PLAYBACK_EVENT_CHANNEL)

    @Volatile private var micSink: EventChannel.EventSink? = null
    @Volatile private var playbackSink: EventChannel.EventSink? = null
    private var pendingPermResult: MethodChannel.Result? = null

    private val running = AtomicBoolean(false)
    @Volatile private var muted = false
    @Volatile private var speakerphonePreferred = true
    @Volatile private var targetGain = 1.0f
    @Volatile private var currentGain = 1.0f

    private val playbackGeneration = AtomicInteger(0)
    private val playbackQueue = LinkedBlockingQueue<PlaybackChunk>()
    private val flushRequested = AtomicBoolean(false)

    private var audioRecord: AudioRecord? = null
    private var audioTrack: AudioTrack? = null
    private var aec: AcousticEchoCanceler? = null
    private var ns: NoiseSuppressor? = null
    private var agc: AutomaticGainControl? = null
    private var captureThread: Thread? = null
    private var playbackThread: Thread? = null

    private var previousAudioMode: Int = AudioManager.MODE_NORMAL
    private var aecActive = false
    private var nsActive = false
    private var agcActive = false

    init {
        methodChannel.setMethodCallHandler(this)
        micEventChannel.setStreamHandler(object : EventChannel.StreamHandler {
            override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                micSink = events
            }
            override fun onCancel(arguments: Any?) {
                micSink = null
            }
        })
        playbackEventChannel.setStreamHandler(object : EventChannel.StreamHandler {
            override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                playbackSink = events
            }
            override fun onCancel(arguments: Any?) {
                playbackSink = null
            }
        })
    }

    fun onRequestPermissionsResult(requestCode: Int, grantResults: IntArray): Boolean {
        if (requestCode != REQ_RECORD_AUDIO) return false
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        pendingPermResult?.success(granted)
        pendingPermResult = null
        return true
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "getDeviceInfo" -> result.success(collectDeviceInfo())
            "hasMicPermission" -> {
                val ok = ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) ==
                    PackageManager.PERMISSION_GRANTED
                result.success(ok)
            }
            "requestMicPermission" -> {
                val ok = ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) ==
                    PackageManager.PERMISSION_GRANTED
                if (ok) {
                    result.success(true)
                } else {
                    pendingPermResult?.success(false)
                    pendingPermResult = result
                    ActivityCompat.requestPermissions(
                        activity,
                        arrayOf(Manifest.permission.RECORD_AUDIO),
                        REQ_RECORD_AUDIO,
                    )
                }
            }
            "startAudio" -> {
                val enableCapture = call.argument<Boolean>("enableCapture") ?: true
                val enableForeground = call.argument<Boolean>("foreground") ?: true
                try {
                    val info = startFullDuplexAudio(enableCapture, enableForeground)
                    result.success(info)
                } catch (t: Throwable) {
                    result.error("AUDIO_START_ERROR", t.message ?: t.toString(), null)
                }
            }
            "stopAudio" -> {
                stopFullDuplexAudio()
                result.success(true)
            }
            "playChunk" -> {
                val pcmBytes = call.argument<ByteArray>("pcm")
                val turnId = call.argument<Int>("turnId") ?: 0
                val segIndex = call.argument<Int>("index") ?: 0
                val isLast = call.argument<Boolean>("isLast") ?: true
                val sampleRate = call.argument<Int>("sampleRate") ?: PLAYBACK_RATE
                if (pcmBytes != null && pcmBytes.isNotEmpty()) {
                    enqueuePlayback(pcmBytes, turnId, segIndex, isLast, sampleRate)
                }
                result.success(true)
            }
            "flush" -> {
                flushPlayback()
                result.success(true)
            }
            "setGain" -> {
                val g = (call.argument<Double>("gain") ?: 1.0).toFloat().coerceIn(0.05f, 1.5f)
                targetGain = g
                result.success(true)
            }
            "setMuted" -> {
                muted = call.argument<Boolean>("muted") ?: false
                result.success(true)
            }
            "setSpeakerphone" -> {
                speakerphonePreferred = call.argument<Boolean>("enabled") ?: true
                applyAudioRouting()
                result.success(true)
            }
            else -> result.notImplemented()
        }
    }

    private fun collectDeviceInfo(): Map<String, Any> {
        val am = activity.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        val totalRamGb = memInfo.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else "unknown"
        val socManuf = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else "unknown"
        return mapOf(
            "platform" to "android",
            "manufacturer" to Build.MANUFACTURER,
            "model" to Build.MODEL,
            "device" to Build.DEVICE,
            "socModel" to socModel,
            "socManufacturer" to socManuf,
            "sdkInt" to Build.VERSION.SDK_INT,
            "ramGb" to ((totalRamGb * 10.0).toInt() / 10.0),
            "aecAvailable" to AcousticEchoCanceler.isAvailable(),
            "nsAvailable" to NoiseSuppressor.isAvailable(),
            "agcAvailable" to AutomaticGainControl.isAvailable(),
            "aecActive" to aecActive,
            "nsActive" to nsActive,
            "agcActive" to agcActive,
        )
    }

    private fun applyAudioRouting() {
        val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        am.mode = AudioManager.MODE_IN_COMMUNICATION
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val devices = am.availableCommunicationDevices
            val hasHeadset = devices.any {
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                    it.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES
            }
            if (!hasHeadset && speakerphonePreferred) {
                val speaker = devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
                if (speaker != null) {
                    try { am.setCommunicationDevice(speaker) } catch (_: Throwable) {}
                }
            } else if (!speakerphonePreferred) {
                val earpiece = devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_EARPIECE }
                if (earpiece != null) {
                    try { am.setCommunicationDevice(earpiece) } catch (_: Throwable) {}
                }
            }
        } else {
            @Suppress("DEPRECATION")
            am.isSpeakerphoneOn = speakerphonePreferred
        }
    }

    private fun startFullDuplexAudio(enableCapture: Boolean, enableForeground: Boolean): Map<String, Any> {
        if (running.get()) {
            return collectDeviceInfo()
        }
        val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        previousAudioMode = am.mode
        applyAudioRouting()

        if (enableForeground && enableCapture) {
            DuplexCallService.start(activity)
        }

        // 1. Setup low-latency 24 kHz voice playback track
        val minTrackBytes = AudioTrack.getMinBufferSize(
            PLAYBACK_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(PLAYBACK_RATE / 10 * 2)

        val trackBuilder = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(PLAYBACK_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setBufferSizeInBytes(minTrackBytes * 2)
            .setTransferMode(AudioTrack.MODE_STREAM)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            trackBuilder.setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
        }

        val track = trackBuilder.build()
        track.play()
        audioTrack = track

        // 2. Setup 16 kHz VOICE_COMMUNICATION capture with HW AEC/NS/AGC
        aecActive = false
        nsActive = false
        agcActive = false
        val hasPerm = ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (enableCapture && hasPerm) {
            val minRecBytes = AudioRecord.getMinBufferSize(
                CAPTURE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(FRAME_SAMPLES * 4)

            val rec = AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                CAPTURE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                minRecBytes * 2,
            )
            if (rec.state == AudioRecord.STATE_INITIALIZED) {
                val sid = rec.audioSessionId
                if (AcousticEchoCanceler.isAvailable()) {
                    aec = AcousticEchoCanceler.create(sid)?.apply {
                        enabled = true
                        aecActive = enabled
                    }
                }
                if (NoiseSuppressor.isAvailable()) {
                    ns = NoiseSuppressor.create(sid)?.apply {
                        enabled = true
                        nsActive = enabled
                    }
                }
                if (AutomaticGainControl.isAvailable()) {
                    agc = AutomaticGainControl.create(sid)?.apply {
                        enabled = true
                        agcActive = enabled
                    }
                }
                rec.startRecording()
                audioRecord = rec
            } else {
                rec.release()
            }
        }

        running.set(true)
        targetGain = 1.0f
        currentGain = 1.0f
        playbackQueue.clear()
        flushRequested.set(false)

        if (audioRecord != null) {
            captureThread = Thread({ captureLoop() }, "rwkv-mic-aec").apply { start() }
        }
        playbackThread = Thread({ playbackLoop() }, "rwkv-tts-play").apply { start() }

        return collectDeviceInfo()
    }

    private fun stopFullDuplexAudio() {
        running.set(false)
        playbackGeneration.incrementAndGet()
        playbackQueue.clear()

        try { captureThread?.join(250) } catch (_: Throwable) {}
        try { playbackThread?.join(250) } catch (_: Throwable) {}
        captureThread = null
        playbackThread = null

        try { aec?.release() } catch (_: Throwable) {}
        try { ns?.release() } catch (_: Throwable) {}
        try { agc?.release() } catch (_: Throwable) {}
        aec = null; ns = null; agc = null
        aecActive = false; nsActive = false; agcActive = false

        try {
            audioRecord?.stop()
            audioRecord?.release()
        } catch (_: Throwable) {}
        audioRecord = null

        try {
            audioTrack?.pause()
            audioTrack?.flush()
            audioTrack?.stop()
            audioTrack?.release()
        } catch (_: Throwable) {}
        audioTrack = null

        val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            try { am.clearCommunicationDevice() } catch (_: Throwable) {}
        }
        am.mode = previousAudioMode
        DuplexCallService.stop(activity)
    }

    private fun enqueuePlayback(
        pcmBytes: ByteArray,
        turnId: Int,
        segIndex: Int,
        isLast: Boolean,
        sampleRate: Int,
    ) {
        val sampleCount = pcmBytes.size / 2
        if (sampleCount <= 0) return
        val raw = ShortArray(sampleCount)
        ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(raw)
        val pcm24k = if (sampleRate == PLAYBACK_RATE) raw else resampleLinear(raw, sampleRate, PLAYBACK_RATE)
        playbackQueue.offer(
            PlaybackChunk(
                generation = playbackGeneration.get(),
                turnId = turnId,
                segIndex = segIndex,
                pcm24k = pcm24k,
                isLast = isLast,
            ),
        )
    }

    private fun flushPlayback() {
        playbackGeneration.incrementAndGet()
        playbackQueue.clear()
        flushRequested.set(true)
        targetGain = 1.0f
        emitPlaybackEvent(mapOf("type" to "ai_level", "rms" to 0.0, "wave" to DoubleArray(WAVE_BINS)))
    }

    private fun captureLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val rec = audioRecord ?: return
        val frameShorts = ShortArray(FRAME_SAMPLES)
        var gateHoldFrames = 0

        while (running.get()) {
            var filled = 0
            while (filled < FRAME_SAMPLES && running.get()) {
                val n = rec.read(frameShorts, filled, FRAME_SAMPLES - filled, AudioRecord.READ_BLOCKING)
                if (n <= 0) break
                filled += n
            }
            if (filled < FRAME_SAMPLES || !running.get()) break

            if (muted) {
                frameShorts.fill(0)
                gateHoldFrames = 0
                emitMicFrame(shortArrayToLittleEndianBytes(frameShorts), 0.0, DoubleArray(WAVE_BINS))
                continue
            }

            var sumSq = 0.0
            for (i in 0 until FRAME_SAMPLES) {
                val v = frameShorts[i] / 32768.0
                sumSq += v * v
            }
            val rms = sqrt(sumSq / FRAME_SAMPLES)

            // Smooth hangover gate: preserve 240ms trailing syllables & soft 0.18x floor (zero robotic chop!)
            if (rms >= 0.008) {
                gateHoldFrames = 3
            } else if (gateHoldFrames > 0) {
                gateHoldFrames--
            } else {
                for (i in 0 until FRAME_SAMPLES) {
                    frameShorts[i] = (frameShorts[i] * 0.18f).toInt().toShort()
                }
            }

            val wave = computeWaveBins(frameShorts)
            emitMicFrame(shortArrayToLittleEndianBytes(frameShorts), rms, wave)
        }
    }

    private fun playbackLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val track = audioTrack ?: return
        val recentTail = ShortArray(FADE_OUT_SAMPLES)
        var hasTail = false

        while (running.get()) {
            if (flushRequested.getAndSet(false)) {
                if (hasTail) {
                    // Smooth 30ms cosine fade-out before flushing track -> click-free barge-in!
                    val fade = ShortArray(FADE_OUT_SAMPLES)
                    val g = currentGain
                    for (i in 0 until FADE_OUT_SAMPLES) {
                        val t = i.toDouble() / FADE_OUT_SAMPLES
                        val win = 0.5 * (1.0 + cos(PI * t))
                        fade[i] = (recentTail[i] * win * g).toInt().coerceIn(-32768, 32767).toShort()
                    }
                    try { track.write(fade, 0, fade.size, AudioTrack.WRITE_BLOCKING) } catch (_: Throwable) {}
                    hasTail = false
                }
                try {
                    track.pause()
                    track.flush()
                    track.play()
                } catch (_: Throwable) {}
                currentGain = 1.0f
                continue
            }

            val chunk = playbackQueue.poll(20, TimeUnit.MILLISECONDS) ?: continue
            if (chunk.generation != playbackGeneration.get()) continue

            val pcm = chunk.pcm24k
            val stepSize = 960 // 40ms sub-slices for instant barge-in responsiveness + live RMS UI
            var offset = 0
            var aborted = false

            while (offset < pcm.size && running.get()) {
                if (chunk.generation != playbackGeneration.get() || flushRequested.get()) {
                    aborted = true
                    break
                }
                val count = min(stepSize, pcm.size - offset)
                val out = ShortArray(count)
                val tgt = targetGain
                var cur = currentGain
                val alpha = 0.004f // ~10ms smooth gain ramp
                var sumSq = 0.0

                for (i in 0 until count) {
                    cur += (tgt - cur) * alpha
                    val s = (pcm[offset + i] * cur).toInt().coerceIn(-32768, 32767).toShort()
                    out[i] = s
                    val v = s / 32768.0
                    sumSq += v * v
                }
                currentGain = cur

                val written = try {
                    track.write(out, 0, count, AudioTrack.WRITE_BLOCKING)
                } catch (_: Throwable) {
                    -1
                }
                if (written <= 0) {
                    aborted = true
                    break
                }

                // Keep tail for potential click-free barge-in fade
                val copyLen = min(FADE_OUT_SAMPLES, count)
                if (copyLen < FADE_OUT_SAMPLES) {
                    System.arraycopy(recentTail, copyLen, recentTail, 0, FADE_OUT_SAMPLES - copyLen)
                    System.arraycopy(out, count - copyLen, recentTail, FADE_OUT_SAMPLES - copyLen, copyLen)
                } else {
                    System.arraycopy(out, count - FADE_OUT_SAMPLES, recentTail, 0, FADE_OUT_SAMPLES)
                }
                hasTail = true

                val rms = sqrt(sumSq / count)
                emitPlaybackEvent(mapOf("type" to "ai_level", "rms" to rms, "wave" to computeWaveBins(out)))
                offset += count
            }

            if (!aborted && chunk.isLast && chunk.generation == playbackGeneration.get()) {
                // Brief cushion so segment ACK aligns with audible speech completion
                val waitEnd = System.nanoTime() + 45_000_000L
                while (System.nanoTime() < waitEnd && running.get() && chunk.generation == playbackGeneration.get()) {
                    Thread.sleep(5)
                }
                if (chunk.generation == playbackGeneration.get()) {
                    emitPlaybackEvent(
                        mapOf(
                            "type" to "played",
                            "turnId" to chunk.turnId,
                            "index" to chunk.segIndex,
                        ),
                    )
                    if (playbackQueue.isEmpty()) {
                        emitPlaybackEvent(mapOf("type" to "ai_level", "rms" to 0.0, "wave" to DoubleArray(WAVE_BINS)))
                    }
                }
            }
        }
    }

    private fun emitMicFrame(pcm: ByteArray, rms: Double, wave: DoubleArray) {
        val sink = micSink ?: return
        val payload = mapOf("pcm" to pcm, "rms" to rms, "wave" to wave)
        mainHandler.post {
            try { sink.success(payload) } catch (_: Throwable) {}
        }
    }

    private fun emitPlaybackEvent(payload: Map<String, Any>) {
        val sink = playbackSink ?: return
        mainHandler.post {
            try { sink.success(payload) } catch (_: Throwable) {}
        }
    }

    private fun computeWaveBins(samples: ShortArray): DoubleArray {
        val bins = DoubleArray(WAVE_BINS)
        if (samples.isEmpty()) return bins
        val stride = (samples.size / WAVE_BINS).coerceAtLeast(1)
        for (b in 0 until WAVE_BINS) {
            val start = b * stride
            val end = min(samples.size, start + stride)
            var peak = 0.0
            for (i in start until end) {
                val v = abs(samples[i].toDouble()) / 32768.0
                if (v > peak) peak = v
            }
            bins[b] = peak
        }
        return bins
    }

    private fun shortArrayToLittleEndianBytes(samples: ShortArray): ByteArray {
        val bytes = ByteArray(samples.size * 2)
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) bb.putShort(s)
        return bytes
    }

    private fun resampleLinear(input: ShortArray, inRate: Int, outRate: Int): ShortArray {
        if (input.isEmpty() || inRate <= 0 || inRate == outRate) return input
        val outLen = ((input.size.toLong() * outRate) / inRate).toInt().coerceAtLeast(1)
        val out = ShortArray(outLen)
        val ratio = inRate.toDouble() / outRate.toDouble()
        for (i in 0 until outLen) {
            val pos = i * ratio
            val idx = pos.toInt().coerceAtMost(input.size - 1)
            val next = (idx + 1).coerceAtMost(input.size - 1)
            val frac = pos - idx
            val v = input[idx] * (1.0 - frac) + input[next] * frac
            out[i] = v.toInt().coerceIn(-32768, 32767).toShort()
        }
        return out
    }

    fun dispose() {
        stopFullDuplexAudio()
        methodChannel.setMethodCallHandler(null)
    }
}
