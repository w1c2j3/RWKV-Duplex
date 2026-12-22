package com.rwkv.duplex.rwkv_duplex_app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder

/**
 * Foreground microphone service keeping full-duplex voice sessions alive
 * while the screen is locked or backgrounded on Android 10–15 (OnePlus OxygenOS/ColorOS).
 */
class DuplexCallService : Service() {
    companion object {
        private const val CHANNEL_ID = "rwkv_duplex_call"
        private const val NOTIFICATION_ID = 7015
        private const val ACTION_START = "com.rwkv.duplex.START_CALL"
        private const val ACTION_STOP = "com.rwkv.duplex.STOP_CALL"

        fun start(context: Context, subtitle: String = "全双工语音通话进行中") {
            val intent = Intent(context, DuplexCallService::class.java).apply {
                action = ACTION_START
                putExtra("subtitle", subtitle)
            }
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(intent)
                } else {
                    context.startService(intent)
                }
            } catch (_: Throwable) {
                // Non-fatal if background launch restrictions apply
            }
        }

        fun stop(context: Context) {
            try {
                val intent = Intent(context, DuplexCallService::class.java).apply {
                    action = ACTION_STOP
                }
                context.stopService(intent)
            } catch (_: Throwable) {
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        val subtitle = intent?.getStringExtra("subtitle") ?: "全双工语音通话进行中"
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

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        } catch (_: Throwable) {
            // Permission may not yet be granted; audio capture still runs in foreground activity
        }
        return START_NOT_STICKY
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
