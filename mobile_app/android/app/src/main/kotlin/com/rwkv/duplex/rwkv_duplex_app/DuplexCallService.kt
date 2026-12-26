package com.rwkv.duplex.rwkv_duplex_app

import android.Manifest
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner

/**
 * Foreground microphone service keeping full-duplex voice sessions alive
 * while the screen is locked or backgrounded on Android 10–15 (OnePlus OxygenOS/ColorOS).
 *
 * Hardened against Android 14/15 `ForegroundServiceDidNotStartInTimeException` and
 * `SecurityException` on background/unpermissioned microphone FGS starts, with bounded
 * `PARTIAL_WAKE_LOCK` and low-latency `WifiLock` management.
 */
class DuplexCallService : Service() {
    companion object {
        private const val CHANNEL_ID = "rwkv_duplex_call"
        private const val NOTIFICATION_ID = 7015
        private const val ACTION_START = "com.rwkv.duplex.START_CALL"
        private const val ACTION_STOP = "com.rwkv.duplex.STOP_CALL"
        private const val MAX_WAKE_LOCK_MS = 4L * 60L * 60L * 1000L // Bounded 4-hour safety cap

        private val stateLock = Any()
        private var startPending = false
        private var stopRequested = false
        private var activeInstance: DuplexCallService? = null

        private fun isActivityForegroundStarted(activity: Activity): Boolean {
            if (activity.isFinishing || activity.isDestroyed) return false
            val owner = activity as? LifecycleOwner ?: return true
            return owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
        }

        fun start(activity: Activity, subtitle: String = "全双工语音通话进行中"): Boolean {
            val hasMicPerm = ContextCompat.checkSelfPermission(
                activity,
                Manifest.permission.RECORD_AUDIO,
            ) == PackageManager.PERMISSION_GRANTED
            if (!hasMicPerm || !isActivityForegroundStarted(activity)) {
                return false
            }

            synchronized(stateLock) {
                stopRequested = false
                if (activeInstance != null || startPending) {
                    return true
                }
                startPending = true
            }

            val appCtx = activity.applicationContext
            val intent = Intent(appCtx, DuplexCallService::class.java).apply {
                action = ACTION_START
                putExtra("subtitle", subtitle)
            }
            return try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    appCtx.startForegroundService(intent)
                } else {
                    appCtx.startService(intent)
                }
                true
            } catch (_: Throwable) {
                synchronized(stateLock) {
                    startPending = false
                }
                false
            }
        }

        fun stop(context: Context) {
            var instanceToStop: DuplexCallService? = null
            var shouldCallStopService = false
            synchronized(stateLock) {
                stopRequested = true
                if (startPending && activeInstance == null) {
                    // startForegroundService() is already in flight! Let onStartCommand call
                    // startForeground() first and then immediately stopSelf() to avoid
                    // ForegroundServiceDidNotStartInTimeException on Android 12–15.
                    return
                }
                instanceToStop = activeInstance
                shouldCallStopService = instanceToStop != null
            }

            if (instanceToStop != null) {
                instanceToStop.shutdownGracefully()
            } else if (shouldCallStopService) {
                try {
                    context.applicationContext.stopService(
                        Intent(context.applicationContext, DuplexCallService::class.java),
                    )
                } catch (_: Throwable) {}
            }
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null

    override fun onCreate() {
        super.onCreate()
        synchronized(stateLock) {
            activeInstance = this
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val subtitle = intent?.getStringExtra("subtitle") ?: "全双工语音通话进行中"
        // Always promote to foreground first so Android's startForegroundService contract is met
        val promoted = promoteToForeground(subtitle)

        val immediateStop = synchronized(stateLock) {
            startPending = false
            activeInstance = this
            !promoted || intent?.action == ACTION_STOP || stopRequested
        }

        if (immediateStop) {
            shutdownGracefully()
            return START_NOT_STICKY
        }

        acquireLocks()
        return START_NOT_STICKY
    }

    private fun promoteToForeground(subtitle: String): Boolean {
        ensureChannel()

        val launchIntent = packageManager.getLaunchIntentForPackage(packageName)
        val pendingIntent = if (launchIntent != null) {
            PendingIntent.getActivity(
                this,
                0,
                launchIntent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
        } else {
            null
        }

        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }

        val notification = builder
            .setContentTitle("RWKV-7 全双工通话")
            .setContentText(subtitle)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .apply {
                if (pendingIntent != null) setContentIntent(pendingIntent)
            }
            .build()

        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        } catch (_: Throwable) {
            false
        }
    }

    private fun acquireLocks() {
        try {
            if (wakeLock == null) {
                val pm = applicationContext.getSystemService(Context.POWER_SERVICE) as PowerManager
                wakeLock = pm.newWakeLock(
                    PowerManager.PARTIAL_WAKE_LOCK,
                    "rwkv_duplex:CallWakeLock",
                ).apply {
                    setReferenceCounted(false)
                }
            }
            if (wakeLock?.isHeld != true) {
                wakeLock?.acquire(MAX_WAKE_LOCK_MS)
            }
        } catch (_: Throwable) {}

        try {
            if (wifiLock == null) {
                val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
                val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                } else {
                    @Suppress("DEPRECATION")
                    WifiManager.WIFI_MODE_FULL_HIGH_PERF
                }
                wifiLock = wm.createWifiLock(mode, "rwkv_duplex:LowLatencyWifiLock").apply {
                    setReferenceCounted(false)
                }
            }
            if (wifiLock?.isHeld != true) {
                wifiLock?.acquire()
            }
        } catch (_: Throwable) {}
    }

    private fun releaseLocks() {
        try {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
        } catch (_: Throwable) {}
        wakeLock = null

        try {
            if (wifiLock?.isHeld == true) {
                wifiLock?.release()
            }
        } catch (_: Throwable) {}
        wifiLock = null
    }

    private fun shutdownGracefully() {
        releaseLocks()
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (_: Throwable) {}
        synchronized(stateLock) {
            if (activeInstance === this) {
                activeInstance = null
            }
            startPending = false
        }
        try {
            stopSelf()
        } catch (_: Throwable) {}
    }

    override fun onDestroy() {
        releaseLocks()
        synchronized(stateLock) {
            if (activeInstance === this) {
                activeInstance = null
            }
            startPending = false
        }
        super.onDestroy()
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val mgr = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            if (mgr.getNotificationChannel(CHANNEL_ID) == null) {
                val ch = NotificationChannel(
                    CHANNEL_ID,
                    "RWKV 全双工语音通话",
                    NotificationManager.IMPORTANCE_LOW,
                ).apply {
                    description = "保持全双工语音对话在锁屏或切换应用时不中断"
                    setShowBadge(false)
                }
                mgr.createNotificationChannel(ch)
            }
        }
    }
}
