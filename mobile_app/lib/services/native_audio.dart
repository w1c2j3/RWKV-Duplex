import 'dart:async';

import 'package:flutter/services.dart';

class MicFrameData {
  const MicFrameData({
    required this.pcm,
    required this.rms,
    required this.wave,
  });

  final Uint8List pcm;
  final double rms;
  final List<double> wave;
}

class PlaybackEventData {
  const PlaybackEventData({
    required this.type,
    this.turnId = 0,
    this.index = 0,
    this.rms = 0.0,
    this.wave = const <double>[],
  });

  final String type; // 'played' or 'ai_level'
  final int turnId;
  final int index;
  final double rms;
  final List<double> wave;
}

/// Dart bridge to Android (Kotlin AudioRecord+HW AEC / AudioTrack) & iOS (Swift VoiceProcessingIO).
class NativeAudioBridge {
  static const MethodChannel _method = MethodChannel('com.rwkv.duplex/audio');
  static const EventChannel _micEvents = EventChannel('com.rwkv.duplex/mic_pcm');
  static const EventChannel _playbackEvents = EventChannel('com.rwkv.duplex/playback_events');

  Stream<MicFrameData>? _micStream;
  Stream<PlaybackEventData>? _playbackStream;

  Stream<MicFrameData> get micFrames {
    _micStream ??= _micEvents
        .receiveBroadcastStream()
        .map((dynamic event) {
          final map = Map<Object?, Object?>.from(event as Map);
          final pcm = map['pcm'] as Uint8List? ?? Uint8List(0);
          final rms = (map['rms'] as num?)?.toDouble() ?? 0.0;
          final rawWave = map['wave'];
          final wave = rawWave is List
              ? rawWave.map((e) => (e as num).toDouble()).toList(growable: false)
              : List<double>.filled(32, 0.0);
          return MicFrameData(pcm: pcm, rms: rms, wave: wave);
        })
        .handleError((_) {});
    return _micStream!;
  }

  Stream<PlaybackEventData> get playbackEvents {
    _playbackStream ??= _playbackEvents
        .receiveBroadcastStream()
        .map((dynamic event) {
          final map = Map<Object?, Object?>.from(event as Map);
          final type = map['type'] as String? ?? '';
          final rawWave = map['wave'];
          final wave = rawWave is List
              ? rawWave.map((e) => (e as num).toDouble()).toList(growable: false)
              : const <double>[];
          return PlaybackEventData(
            type: type,
            turnId: (map['turnId'] as num?)?.toInt() ?? 0,
            index: (map['index'] as num?)?.toInt() ?? 0,
            rms: (map['rms'] as num?)?.toDouble() ?? 0.0,
            wave: wave,
          );
        })
        .handleError((_) {});
    return _playbackStream!;
  }

  Future<Map<String, dynamic>> getDeviceInfo() async {
    try {
      final res = await _method.invokeMapMethod<String, dynamic>('getDeviceInfo');
      return res ?? const <String, dynamic>{};
    } on MissingPluginException {
      return const <String, dynamic>{'platform': 'test', 'aecAvailable': false};
    } on PlatformException {
      return const <String, dynamic>{};
    }
  }

  Future<bool> hasMicPermission() async {
    try {
      return await _method.invokeMethod<bool>('hasMicPermission') ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<bool> requestMicPermission() async {
    try {
      return await _method.invokeMethod<bool>('requestMicPermission') ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<Map<String, dynamic>> startAudio({
    bool enableCapture = true,
    bool foreground = true,
  }) async {
    try {
      final res = await _method.invokeMapMethod<String, dynamic>('startAudio', {
        'enableCapture': enableCapture,
        'foreground': foreground,
      });
      return res ?? const <String, dynamic>{};
    } on MissingPluginException {
      return const <String, dynamic>{};
    }
  }

  Future<void> stopAudio() async {
    try {
      await _method.invokeMethod<bool>('stopAudio');
    } on MissingPluginException {
      // ignore in widget test
    }
  }

  Future<void> playChunk({
    required Uint8List pcm,
    required int turnId,
    required int index,
    bool isLast = true,
    int sampleRate = 24000,
  }) async {
    try {
      await _method.invokeMethod<bool>('playChunk', {
        'pcm': pcm,
        'turnId': turnId,
        'index': index,
        'isLast': isLast,
        'sampleRate': sampleRate,
      });
    } on MissingPluginException {
      // ignore in widget test
    }
  }

  Future<void> flush() async {
    try {
      await _method.invokeMethod<bool>('flush');
    } on MissingPluginException {
      // ignore in widget test
    }
  }

  Future<void> setGain(double gain) async {
    try {
      await _method.invokeMethod<bool>('setGain', {'gain': gain});
    } on MissingPluginException {
      // ignore in widget test
    }
  }

  Future<void> setMuted(bool muted) async {
    try {
      await _method.invokeMethod<bool>('setMuted', {'muted': muted});
    } on MissingPluginException {
      // ignore in widget test
    }
  }

  Future<void> setSpeakerphone(bool enabled) async {
    try {
      await _method.invokeMethod<bool>('setSpeakerphone', {'enabled': enabled});
    } on MissingPluginException {
      // ignore in widget test
    }
  }
}
