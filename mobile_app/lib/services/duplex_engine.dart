import 'dart:async';
import 'dart:typed_data';

import '../models/duplex_models.dart';

sealed class DuplexEvent {
  const DuplexEvent();
}

class EngineReadyEvent extends DuplexEvent {
  const EngineReadyEvent({
    required this.modelBadge,
    required this.streamBadge,
    required this.activeVoice,
    this.searchEnabled = false,
    this.availableVoiceIds = const <String>[],
  });

  final String modelBadge;
  final String streamBadge;
  final String activeVoice;
  final bool searchEnabled;
  final List<String> availableVoiceIds;
}

class EngineDisconnectedEvent extends DuplexEvent {
  const EngineDisconnectedEvent({this.reason = ''});
  final String reason;
}

class EngineStageEvent extends DuplexEvent {
  const EngineStageEvent(this.mode);
  final StageVisualMode mode;
}

class TurnBeginEvent extends DuplexEvent {
  const TurnBeginEvent({required this.turnId, required this.userText});
  final int turnId;
  final String userText;
}

class SegmentEvent extends DuplexEvent {
  const SegmentEvent({
    required this.turnId,
    required this.index,
    required this.text,
    this.emotion = '自然',
  });

  final int turnId;
  final int index;
  final String text;
  final String emotion;
}

class AnswerSummaryEvent extends DuplexEvent {
  const AnswerSummaryEvent({
    required this.turnId,
    required this.segments,
    this.emotion = '自然',
    this.tokens = 0,
    this.prefillMs = 0.0,
    this.decodeMs = 0.0,
    this.tokensPerSec = 0.0,
  });

  final int turnId;
  final List<String> segments;
  final String emotion;
  final int tokens;
  final double prefillMs;
  final double decodeMs;
  final double tokensPerSec;
}

class AudioChunkEvent extends DuplexEvent {
  const AudioChunkEvent({
    required this.turnId,
    required this.index,
    required this.pcm,
    this.isLast = true,
    this.sampleRate = 24000,
  });

  final int turnId;
  final int index;
  final Uint8List pcm;
  final bool isLast;
  final int sampleRate;
}

class CtrlTelemetryEvent extends DuplexEvent {
  const CtrlTelemetryEvent(this.telemetry);
  final CtrlTelemetry telemetry;
}

class StopTurnEvent extends DuplexEvent {
  const StopTurnEvent({required this.turnId});
  final int turnId;
}

class FinishTurnEvent extends DuplexEvent {
  const FinishTurnEvent({
    required this.played,
    required this.aborted,
    required this.historyTurns,
    this.parity = 0.0,
  });

  final int played;
  final bool aborted;
  final int historyTurns;
  final double parity;
}

class VoiceChangedEvent extends DuplexEvent {
  const VoiceChangedEvent(this.voiceId, {this.contextReset = false});
  final String voiceId;
  final bool contextReset;
}

class EngineNoticeEvent extends DuplexEvent {
  const EngineNoticeEvent(this.text, {this.isError = false, this.isAccent = false});
  final String text;
  final bool isError;
  final bool isAccent;
}

class EngineResetEvent extends DuplexEvent {
  const EngineResetEvent();
}

/// Shared contract for Cloud/LAN WebSocket engine and On-Device Offline RWKV engine.
abstract class DuplexEngine {
  DuplexMode get mode;
  bool get isConnected;
  Stream<DuplexEvent> get events;

  Future<void> connect();
  Future<void> disconnect();
  void pushMicPcm(Uint8List pcm16k, double rms);
  Future<void> sendText(String text);
  Future<void> selectVoice(String voiceId);
  Future<void> confirmPlayed(int turnId, int index);
  Future<void> interrupt();
  Future<void> reset();
  Future<void> dispose();
}
