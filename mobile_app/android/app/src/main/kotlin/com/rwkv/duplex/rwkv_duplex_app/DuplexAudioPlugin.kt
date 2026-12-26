package com.rwkv.duplex.rwkv_duplex_app

import android.Manifest
import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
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
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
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
 * - Shared Session: Shares one `audioSessionId` between `AudioRecord`, `AcousticEchoCanceler`, and `AudioTrack`
 *   (with `PERFORMANCE_MODE_NONE` when HW AEC is active so AudioFlinger reference tap stays synchronized).
 * - Playback: 24 kHz streaming `AudioTrack`, smooth 25 ms anti-pop volume ramp before `flush()`,
 *   non-blocking `playbackHeadPosition >= targetFrame` segment `"played"` ACK tracking, and stateful 16k->24k resampling.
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
        const val REQ_OPTIONAL_PERMS = 7017

        private const val CAPTURE_RATE = 16000
        private const val FRAME_SAMPLES = 1280 // 80 ms @ 16 kHz
        private const val PLAYBACK_RATE = 24000
        private const val WAVE_BINS = 32
    }

    private data class PlaybackChunk(
        val generation: Int,
        val turnId: Int,
        val segIndex: Int,
        val pcm24k: ShortArray,
        val isLast: Boolean,
    )

    private data class PendingPlayedAck(
        val generation: Int,
        val turnId: Int,
        val segIndex: Int,
        val targetFrame: Long,
        val fallbackDeadlineNs: Long,
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val methodChannel = MethodChannel(messenger, METHOD_CHANNEL)
    private val micEventChannel = EventChannel(messenger, MIC_EVENT_CHANNEL)
    private val playbackEventChannel = EventChannel(messenger, PLAYBACK_EVENT_CHANNEL)

    @Volatile private var micSink: EventChannel.EventSink? = null
    @Volatile private var playbackSink: EventChannel.EventSink? = null
    private var pendingPermResult: MethodChannel.Result? = null
    @Volatile private var optionalPermsPrompted = false

    private val running = AtomicBoolean(false)
    @Volatile private var muted = false
    @Volatile private var speakerphonePreferred = true
    @Volatile private var userForcedSpeakerOverHeadset = false
    @Volatile private var targetGain = 1.0f
    @Volatile private var currentGain = 1.0f

    private val playbackGeneration = AtomicInteger(0)
    private val playbackQueue = LinkedBlockingQueue<PlaybackChunk>()
    private val flushRequested = AtomicBoolean(false)

    // Stateful streaming resampler state (guarded by resamplerLock)
    private val resamplerLock = Any()
    private var resamplerInRate = 0
    private var resamplerTurnId = -1
    private var resamplerSegIndex = -1
    private var resamplerPhase = 0.0
    private var resamplerPrevSample: Short = 0
    private var resamplerHasPrev = false

    private var audioRecord: AudioRecord? = null
    private var audioTrack: AudioTrack? = null
    private var aec: AcousticEchoCanceler? = null
    private var ns: NoiseSuppressor? = null
    private var agc: AutomaticGainControl? = null
    private var audioFocusRequest: AudioFocusRequest? = null
    private val focusChangeListener = AudioManager.OnAudioFocusChangeListener { change ->
        when (change) {
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> targetGain = min(targetGain, 0.45f)
            AudioManager.AUDIOFOCUS_GAIN -> if (targetGain < 0.5f) targetGain = 1.0f
        }
    }
    private val audioDeviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) {
            if (!running.get()) return
            if (addedDevices.any { isExternalCommHeadset(it) }) {
                userForcedSpeakerOverHeadset = false
            }
            applyAudioRouting()
        }

        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) {
            if (!running.get()) return
            applyAudioRouting()
        }
    }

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
        if (requestCode == REQ_OPTIONAL_PERMS) {
            if (running.get()) {
                applyAudioRouting()
            }
            return true
        }
        if (requestCode != REQ_RECORD_AUDIO) return false
        val granted = ContextCompat.checkSelfPermission(
            activity,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED ||
            (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED)
        pendingPermResult?.success(granted)
        pendingPermResult = null
        return true
    }

    private fun requestOptionalPermissionsNonBlocking() {
        if (optionalPermsPrompted) return
        val isForeground = !activity.isFinishing && !activity.isDestroyed &&
            ((activity as? LifecycleOwner)?.lifecycle?.currentState?.isAtLeast(Lifecycle.State.RESUMED) ?: true)
        if (!isForeground) return

        val missing = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(activity, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            missing.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            ContextCompat.checkSelfPermission(activity, Manifest.permission.BLUETOOTH_CONNECT) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            missing.add(Manifest.permission.BLUETOOTH_CONNECT)
        }
        if (missing.isEmpty()) {
            optionalPermsPrompted = true
            return
        }
        optionalPermsPrompted = true
        mainHandler.post {
            try {
                ActivityCompat.requestPermissions(
                    activity,
                    missing.toTypedArray(),
                    REQ_OPTIONAL_PERMS,
                )
            } catch (_: Throwable) {}
        }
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
                    requestOptionalPermissionsNonBlocking()
                    result.success(true)
                } else {
                    pendingPermResult?.success(false)
                    pendingPermResult = result
                    val perms = mutableListOf(Manifest.permission.RECORD_AUDIO)
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        ContextCompat.checkSelfPermission(activity, Manifest.permission.POST_NOTIFICATIONS) !=
                        PackageManager.PERMISSION_GRANTED
                    ) {
                        perms.add(Manifest.permission.POST_NOTIFICATIONS)
                    }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                        ContextCompat.checkSelfPermission(activity, Manifest.permission.BLUETOOTH_CONNECT) !=
                        PackageManager.PERMISSION_GRANTED
                    ) {
                        perms.add(Manifest.permission.BLUETOOTH_CONNECT)
                    }
                    optionalPermsPrompted = true
                    ActivityCompat.requestPermissions(
                        activity,
                        perms.toTypedArray(),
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
                val g = (call.argument<Double>("gain") ?: 1.0).toFloat().coerceIn(0.05f, 1.0f)
                targetGain = g
                result.success(true)
            }
            "setMuted" -> {
                muted = call.argument<Boolean>("muted") ?: false
                result.success(true)
            }
            "setSpeakerphone" -> {
                val enabled = call.argument<Boolean>("enabled") ?: true
                speakerphonePreferred = enabled
                userForcedSpeakerOverHeadset = enabled
                applyAudioRouting()
                result.success(true)
            }
            else -> result.notImplemented()
        }
    }

    private fun isExternalCommHeadset(device: AudioDeviceInfo): Boolean {
        return when (device.type) {
            AudioDeviceInfo.TYPE_BLE_HEADSET,
            AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
            AudioDeviceInfo.TYPE_USB_HEADSET,
            AudioDeviceInfo.TYPE_WIRED_HEADSET,
            AudioDeviceInfo.TYPE_WIRED_HEADPHONES -> true
            else -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                    device.type == AudioDeviceInfo.TYPE_BLE_SPEAKER
                ) {
                    true
                } else {
                    false
                }
            }
        }
    }

    private fun findBestExternalHeadset(devices: List<AudioDeviceInfo>): AudioDeviceInfo? {
        // Priority: BLE / BT SCO -> USB Headset -> Wired Headset / Headphones
        return devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLE_HEADSET }
            ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
            ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_USB_HEADSET }
            ?: devices.firstOrNull {
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES
            }
            ?: devices.firstOrNull { isExternalCommHeadset(it) }
    }

    private fun hasConnectedExternalHeadset(am: AudioManager): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                findBestExternalHeadset(am.availableCommunicationDevices) != null
            } else {
                val outs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
                outs.any { isExternalCommHeadset(it) }
            }
        } catch (_: Throwable) {
            false
        }
    }

    private fun collectDeviceInfo(): Map<String, Any> {
        val actMgr = activity.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val audioMgr = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val memInfo = ActivityManager.MemoryInfo()
        actMgr.getMemoryInfo(memInfo)
        val totalRamGb = memInfo.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else "unknown"
        val socManuf = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else "unknown"
        val nativeLibDir = activity.applicationInfo?.nativeLibraryDir ?: ""
        return mapOf(
            "platform" to "android",
            "manufacturer" to Build.MANUFACTURER,
            "model" to Build.MODEL,
            "device" to Build.DEVICE,
            "socModel" to socModel,
            "socManufacturer" to socManuf,
            "sdkInt" to Build.VERSION.SDK_INT,
            "ramGb" to ((totalRamGb * 10.0).toInt() / 10.0),
            "nativeLibraryDir" to nativeLibDir,
            "externalHeadsetActive" to hasConnectedExternalHeadset(audioMgr),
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
            val devices = try {
                am.availableCommunicationDevices
            } catch (_: Throwable) {
                emptyList()
            }
            val externalHeadset = findBestExternalHeadset(devices)
            val speaker = devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
            val earpiece = devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_EARPIECE }

            val targetDevice = when {
                externalHeadset != null && !userForcedSpeakerOverHeadset -> externalHeadset
                speakerphonePreferred -> speaker ?: externalHeadset ?: earpiece
                else -> externalHeadset ?: earpiece ?: speaker
            }
            if (targetDevice != null && am.communicationDevice?.id != targetDevice.id) {
                try {
                    am.setCommunicationDevice(targetDevice)
                } catch (_: Throwable) {}
            }
        } else {
            val outs = try {
                am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            } catch (_: Throwable) {
                emptyArray()
            }
            val hasBtSco = outs.any { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
            val hasWired = outs.any {
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                    it.type == AudioDeviceInfo.TYPE_USB_HEADSET
            }
            @Suppress("DEPRECATION")
            when {
                hasBtSco && !userForcedSpeakerOverHeadset -> {
                    am.isSpeakerphoneOn = false
                    try {
                        am.startBluetoothSco()
                        am.isBluetoothScoOn = true
                    } catch (_: Throwable) {}
                }
                hasWired && !userForcedSpeakerOverHeadset -> {
                    try {
                        am.stopBluetoothSco()
                        am.isBluetoothScoOn = false
                    } catch (_: Throwable) {}
                    am.isSpeakerphoneOn = false
                }
                else -> {
                    try {
                        am.stopBluetoothSco()
                        am.isBluetoothScoOn = false
                    } catch (_: Throwable) {}
                    am.isSpeakerphoneOn = speakerphonePreferred
                }
            }
        }
    }

    private fun requestVoiceAudioFocus(am: AudioManager) {
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                    .setAudioAttributes(attrs)
                    .setAcceptsDelayedFocusGain(false)
                    .setOnAudioFocusChangeListener(focusChangeListener, mainHandler)
                    .build()
                audioFocusRequest = req
                am.requestAudioFocus(req)
            } else {
                @Suppress("DEPRECATION")
                am.requestAudioFocus(
                    focusChangeListener,
                    AudioManager.STREAM_VOICE_CALL,
                    AudioManager.AUDIOFOCUS_GAIN_TRANSIENT,
                )
            }
        } catch (_: Throwable) {}
    }

    private fun abandonVoiceAudioFocus(am: AudioManager) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                audioFocusRequest?.let { am.abandonAudioFocusRequest(it) }
                audioFocusRequest = null
            } else {
                @Suppress("DEPRECATION")
                am.abandonAudioFocus(focusChangeListener)
            }
        } catch (_: Throwable) {}
    }

    private fun resetResampler() {
        synchronized(resamplerLock) {
            resamplerInRate = 0
            resamplerTurnId = -1
            resamplerSegIndex = -1
            resamplerPhase = 0.0
            resamplerPrevSample = 0
            resamplerHasPrev = false
        }
    }

    private fun startFullDuplexAudio(enableCapture: Boolean, enableForeground: Boolean): Map<String, Any> {
        if (running.get()) {
            return collectDeviceInfo()
        }

        requestOptionalPermissionsNonBlocking()

        val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        previousAudioMode = am.mode
        userForcedSpeakerOverHeadset = false
        requestVoiceAudioFocus(am)
        applyAudioRouting()
        try {
            am.registerAudioDeviceCallback(audioDeviceCallback, mainHandler)
        } catch (_: Throwable) {}

        val hasMicPerm = ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        val isActivityStarted = !activity.isFinishing && !activity.isDestroyed &&
            ((activity as? LifecycleOwner)?.lifecycle?.currentState?.isAtLeast(Lifecycle.State.STARTED) ?: true)

        if (enableForeground && enableCapture && hasMicPerm && isActivityStarted) {
            DuplexCallService.start(activity)
        }

        // 1. Setup 16 kHz VOICE_COMMUNICATION capture first so AudioRecord & AudioTrack share one audioSessionId
        aecActive = false
        nsActive = false
        agcActive = false
        var sharedSessionId = try {
            am.generateAudioSessionId()
        } catch (_: Throwable) {
            AudioManager.AUDIO_SESSION_ID_GENERATE
        }

        if (enableCapture && hasMicPerm) {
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
                sharedSessionId = rec.audioSessionId
                if (AcousticEchoCanceler.isAvailable()) {
                    aec = try {
                        AcousticEchoCanceler.create(sharedSessionId)?.apply {
                            enabled = true
                            aecActive = enabled
                        }
                    } catch (_: Throwable) {
                        null
                    }
                }
                if (NoiseSuppressor.isAvailable()) {
                    ns = try {
                        NoiseSuppressor.create(sharedSessionId)?.apply {
                            enabled = true
                            nsActive = enabled
                        }
                    } catch (_: Throwable) {
                        null
                    }
                }
                if (AutomaticGainControl.isAvailable()) {
                    agc = try {
                        AutomaticGainControl.create(sharedSessionId)?.apply {
                            enabled = true
                            agcActive = enabled
                        }
                    } catch (_: Throwable) {
                        null
                    }
                }
                rec.startRecording()
                audioRecord = rec
            } else {
                rec.release()
            }
        }

        // 2. Setup 24 kHz voice playback AudioTrack sharing `sharedSessionId`
        // Use PERFORMANCE_MODE_NONE when HW AEC is active so AudioFlinger session AEC reference is never bypassed!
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

        if (sharedSessionId != AudioManager.AUDIO_SESSION_ID_GENERATE && sharedSessionId > 0) {
            trackBuilder.setSessionId(sharedSessionId)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            trackBuilder.setPerformanceMode(
                if (aecActive) AudioTrack.PERFORMANCE_MODE_NONE else AudioTrack.PERFORMANCE_MODE_LOW_LATENCY,
            )
        }

        val track = trackBuilder.build()
        track.setVolume(1.0f)
        track.play()
        audioTrack = track

        running.set(true)
        targetGain = 1.0f
        currentGain = 1.0f
        playbackQueue.clear()
        flushRequested.set(false)
        resetResampler()

        if (audioRecord != null) {
            captureThread = Thread({ captureLoop() }, "rwkv-mic-aec").apply { start() }
        }
        playbackThread = Thread({ playbackLoop() }, "rwkv-tts-play").apply { start() }

        return collectDeviceInfo()
    }

    private fun stopFullDuplexAudio() {
        val wasRunning = running.getAndSet(false)
        playbackGeneration.incrementAndGet()
        playbackQueue.clear()
        resetResampler()

        // Stop AudioRecord & AudioTrack BEFORE joining worker threads so blocking read()/write() return immediately
        try {
            audioRecord?.stop()
        } catch (_: Throwable) {}
        try {
            audioTrack?.pause()
            audioTrack?.flush()
            audioTrack?.stop()
        } catch (_: Throwable) {}

        try {
            captureThread?.interrupt()
            captureThread?.join(400)
        } catch (_: Throwable) {}
        try {
            playbackThread?.interrupt()
            playbackThread?.join(400)
        } catch (_: Throwable) {}
        captureThread = null
        playbackThread = null

        try { aec?.release() } catch (_: Throwable) {}
        try { ns?.release() } catch (_: Throwable) {}
        try { agc?.release() } catch (_: Throwable) {}
        aec = null
        ns = null
        agc = null
        aecActive = false
        nsActive = false
        agcActive = false

        try {
            audioRecord?.release()
        } catch (_: Throwable) {}
        audioRecord = null

        try {
            audioTrack?.release()
        } catch (_: Throwable) {}
        audioTrack = null

        val am = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        try {
            am.unregisterAudioDeviceCallback(audioDeviceCallback)
        } catch (_: Throwable) {}
        if (wasRunning) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                try {
                    am.clearCommunicationDevice()
                } catch (_: Throwable) {}
            } else {
                @Suppress("DEPRECATION")
                try {
                    am.stopBluetoothSco()
                    am.isBluetoothScoOn = false
                } catch (_: Throwable) {}
            }
            abandonVoiceAudioFocus(am)
            am.mode = previousAudioMode
        }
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
        val gen = playbackGeneration.get()
        val pcm24k = if (sampleRate == PLAYBACK_RATE) {
            raw
        } else {
            resampleStreamingLinear(raw, sampleRate, PLAYBACK_RATE, turnId, segIndex, isLast)
        }
        if (pcm24k.isEmpty()) return
        playbackQueue.offer(
            PlaybackChunk(
                generation = gen,
                turnId = turnId,
                segIndex = segIndex,
                pcm24k = pcm24k,
                isLast = isLast,
            ),
        )
    }

    private fun flushPlayback() {
        val nextGen = playbackGeneration.incrementAndGet()
        // Only remove chunks belonging to superseded generations so newly enqueued chunks
        // matching `nextGen` are preserved across concurrent turn transitions.
        val iter = playbackQueue.iterator()
        while (iter.hasNext()) {
            if (iter.next().generation < nextGen) {
                iter.remove()
            }
        }
        resetResampler()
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
                val n = try {
                    rec.read(frameShorts, filled, FRAME_SAMPLES - filled, AudioRecord.READ_BLOCKING)
                } catch (_: Throwable) {
                    -1
                }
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

    private fun readUnsignedHeadFrames(track: AudioTrack): Long {
        return try {
            track.playbackHeadPosition.toLong() and 0xFFFFFFFFL
        } catch (_: Throwable) {
            0L
        }
    }

    private fun drainCompletedPlayedAcks(
        track: AudioTrack,
        pendingAcks: ArrayDeque<PendingPlayedAck>,
    ) {
        if (pendingAcks.isEmpty()) return
        val curGen = playbackGeneration.get()
        val headFrames = readUnsignedHeadFrames(track)
        val nowNs = System.nanoTime()

        while (pendingAcks.isNotEmpty()) {
            val head = pendingAcks.peekFirst() ?: break
            if (head.generation != curGen) {
                pendingAcks.pollFirst()
                continue
            }
            if (headFrames >= head.targetFrame || nowNs >= head.fallbackDeadlineNs) {
                pendingAcks.pollFirst()
                emitPlaybackEvent(
                    mapOf(
                        "type" to "played",
                        "turnId" to head.turnId,
                        "index" to head.segIndex,
                    ),
                )
            } else {
                break
            }
        }
    }

    private fun rampDownAndFlushHardware(track: AudioTrack, activeAudio: Boolean) {
        if (activeAudio) {
            // Smooth 25ms cosine volume ramp-down on the live mixer stream before pause+flush -> zero pop!
            val steps = 5
            for (step in 1..steps) {
                if (!running.get()) break
                val t = step.toDouble() / steps.toDouble()
                val vol = (0.5 * (1.0 + cos(PI * t))).toFloat().coerceIn(0.0f, 1.0f)
                try {
                    track.setVolume(vol)
                } catch (_: Throwable) {}
                try {
                    Thread.sleep(5)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }
        try {
            track.pause()
            track.flush()
            track.setVolume(1.0f)
            track.play()
        } catch (_: Throwable) {}
    }

    private fun playbackLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val track = audioTrack ?: return
        var hasTail = false
        var writtenFramesTotal = readUnsignedHeadFrames(track)
        val pendingAcks = ArrayDeque<PendingPlayedAck>()

        while (running.get()) {
            if (flushRequested.getAndSet(false)) {
                pendingAcks.clear()
                rampDownAndFlushHardware(track, hasTail)
                hasTail = false
                currentGain = 1.0f
                writtenFramesTotal = readUnsignedHeadFrames(track)
                // Do NOT discard chunks in playbackQueue whose generation == playbackGeneration.get()!
            }

            drainCompletedPlayedAcks(track, pendingAcks)

            val chunk = try {
                playbackQueue.poll(15, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                if (!running.get()) break
                null
            }

            if (chunk == null) {
                drainCompletedPlayedAcks(track, pendingAcks)
                if (hasTail && pendingAcks.isEmpty() && playbackQueue.isEmpty()) {
                    val head = readUnsignedHeadFrames(track)
                    if (head >= writtenFramesTotal) {
                        hasTail = false
                        emitPlaybackEvent(
                            mapOf("type" to "ai_level", "rms" to 0.0, "wave" to DoubleArray(WAVE_BINS)),
                        )
                    }
                }
                continue
            }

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
                drainCompletedPlayedAcks(track, pendingAcks)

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

                writtenFramesTotal += written
                hasTail = true

                val rms = sqrt(sumSq / count)
                emitPlaybackEvent(mapOf("type" to "ai_level", "rms" to rms, "wave" to computeWaveBins(out)))
                offset += written
            }

            if (!aborted && chunk.isLast && chunk.generation == playbackGeneration.get()) {
                val headNow = readUnsignedHeadFrames(track)
                val remainingFrames = (writtenFramesTotal - headNow).coerceAtLeast(0L)
                val remainingNs = (remainingFrames * 1_000_000_000L) / PLAYBACK_RATE
                pendingAcks.addLast(
                    PendingPlayedAck(
                        generation = chunk.generation,
                        turnId = chunk.turnId,
                        segIndex = chunk.segIndex,
                        targetFrame = writtenFramesTotal,
                        fallbackDeadlineNs = System.nanoTime() + remainingNs + 150_000_000L,
                    ),
                )
                drainCompletedPlayedAcks(track, pendingAcks)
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

    /**
     * Stateful streaming linear resampler (e.g. 16 kHz -> 24 kHz) preserving fractional
     * phase and boundary sample continuity across consecutive chunks of the same clause.
     */
    private fun resampleStreamingLinear(
        input: ShortArray,
        inRate: Int,
        outRate: Int,
        turnId: Int,
        segIndex: Int,
        isLast: Boolean,
    ): ShortArray {
        if (input.isEmpty() || inRate <= 0 || inRate == outRate) return input
        val step = inRate.toDouble() / outRate.toDouble()

        synchronized(resamplerLock) {
            if (resamplerInRate != inRate || resamplerTurnId != turnId || resamplerSegIndex != segIndex) {
                resamplerInRate = inRate
                resamplerTurnId = turnId
                resamplerSegIndex = segIndex
                resamplerPhase = 0.0
                resamplerPrevSample = input[0]
                resamplerHasPrev = false
            }

            val maxOut = (((input.size + 2).toDouble()) / step).toInt() + 4
            val tmp = ShortArray(maxOut)
            var outCount = 0
            var pos = resamplerPhase
            val limit = (input.size - 1).toDouble()

            while (pos <= limit) {
                val s0: Double
                val s1: Double
                val frac: Double
                if (pos < 0.0) {
                    // Interpolate seamlessly between previous chunk's last sample (-1.0) and input[0] (0.0)
                    s0 = (if (resamplerHasPrev) resamplerPrevSample else input[0]).toDouble()
                    s1 = input[0].toDouble()
                    frac = pos + 1.0
                } else {
                    val idx = pos.toInt()
                    val next = (idx + 1).coerceAtMost(input.size - 1)
                    s0 = input[idx].toDouble()
                    s1 = input[next].toDouble()
                    frac = pos - idx.toDouble()
                }
                val v = s0 * (1.0 - frac) + s1 * frac
                if (outCount < tmp.size) {
                    tmp[outCount++] = v.toInt().coerceIn(-32768, 32767).toShort()
                }
                pos += step
            }

            // Carry fractional offset relative to next chunk's index 0 (where current last sample sits at -1.0)
            resamplerPhase = pos - input.size.toDouble()
            resamplerPrevSample = input[input.size - 1]
            resamplerHasPrev = !isLast
            if (isLast) {
                resamplerSegIndex = -1
            }

            return if (outCount == tmp.size) tmp else tmp.copyOf(outCount)
        }
    }

    fun dispose() {
        stopFullDuplexAudio()
        methodChannel.setMethodCallHandler(null)
        micEventChannel.setStreamHandler(null)
        playbackEventChannel.setStreamHandler(null)
        micSink = null
        playbackSink = null
    }
}
