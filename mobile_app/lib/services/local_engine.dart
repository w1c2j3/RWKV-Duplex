import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:rwkv_mobile_flutter/from_rwkv.dart' as from_rwkv;
import 'package:rwkv_mobile_flutter/rwkv_mobile_flutter.dart';
import 'package:rwkv_mobile_flutter/to_rwkv.dart' as to_rwkv;
import 'package:rwkv_mobile_flutter/types.dart';

import '../models/duplex_models.dart';
import 'duplex_engine.dart';
import 'local_model_manager.dart';

/// On-Device Offline Full-Duplex Engine powered by `RWKVMobile` (Qualcomm QNN HTP NPU / llama.cpp).
///
/// Runs 100% locally on Snapdragon flagships (e.g. OnePlus 15 SM8850 HTP v81):
/// - Discovers local RWKV-7 weights (`.so`/`.bin` for QNN NPU or `.gguf` for llama.cpp) + tokenizer.
/// - Streams spoken clauses incrementally with low-fragmentation boundary splitting.
/// - Injects built-in 8-character anime personas via `SetPrompt`.
/// - Supports instant barge-in (`Stop`) & state reset (`ClearStates`).
/// - Automatically attaches SparkTTS streaming when SparkTTS models + anime voice anchors are present.
class LocalDuplexEngine implements DuplexEngine {
  LocalDuplexEngine({
    required this.modelManager,
    this.preferredModelPath,
    this.initialVoice = 'march7th',
  });

  final LocalModelManager modelManager;
  String? preferredModelPath;
  String initialVoice;

  final StreamController<DuplexEvent> _events = StreamController<DuplexEvent>.broadcast();
  final List<String> _history = <String>[];

  RWKVMobile? _rwkv;
  ReceivePort? _receivePort;
  StreamSubscription<dynamic>? _isolateSub;
  SendPort? _sendPort;

  LocalModelInventory? _inventory;
  int? _modelId;
  bool _sparkTtsLoaded = false;
  bool _connected = false;
  bool _generating = false;

  int _turnCounter = 0;
  int _activeTurnId = 0;
  int _emittedClauses = 0;
  int _emittedOffset = 0;
  String _latestRawText = '';
  double _lastDecodeSpeed = 0.0;
  double _lastPrefillSpeed = 0.0;
  Stopwatch? _turnSw;
  Timer? _pollTimer;
  Timer? _ttsPollTimer;
  int _ttsEmittedSamples = 0;
  int _ttsActiveSegIndex = 0;

  // On-device energy VAD state for full-duplex barge-in & telemetry
  int _vadSpeechFrames = 0;
  int _vadSilenceFrames = 0;
  bool _userTalking = false;
  double _noiseFloor = 0.008;

  Completer<void>? _isolateReady;
  Completer<int?>? _loadCompleter;

  @override
  DuplexMode get mode => DuplexMode.local;

  @override
  bool get isConnected => _connected;

  @override
  Stream<DuplexEvent> get events => _events.stream;

  /// Safe hardware introspection via `librwkv_mobile.so` (returns empty strings on host/test).
  static Map<String, String> probeRwkvHardware() {
    if (!Platform.isAndroid && !Platform.isIOS) {
      return const {'soc': '', 'htp': '', 'backends': ''};
    }
    try {
      return {
        'soc': RWKVMobile.getSocName(),
        'htp': RWKVMobile.getSnapdragonHtpArch(),
        'backends': RWKVMobile.getAvailableBackendNames(),
      };
    } catch (_) {
      return const {'soc': '', 'htp': '', 'backends': ''};
    }
  }

  @override
  Future<void> connect() async {
    if (_connected) return;
    _events.add(const EngineNoticeEvent('正在扫描本机离线模型与 NPU 后端…'));

    final inv = await modelManager.scan();
    _inventory = inv;
    final weight = inv.pickPreferredWeight(preferredPath: preferredModelPath);

    if (weight == null || !inv.hasTokenizer) {
      final missing = <String>[
        if (weight == null) 'RWKV-7 权重 (.gguf 或 QNN .so)',
        if (!inv.hasTokenizer) '词表 (rwkv_vocab_v20230424.txt)',
      ].join('、');
      _events.add(EngineNoticeEvent(
        '本地离线引擎未就绪：缺少 $missing。\n'
        '请点击右上角「设置」从局域网一键同步离线包，或将模型放入：\n${inv.rootDir}',
        isError: true,
      ));
      throw StateError('Missing local RWKV model/tokenizer ($missing)');
    }

    final rootToken = ServicesBinding.rootIsolateToken;
    if (rootToken == null) {
      throw StateError('RootIsolateToken unavailable');
    }

    _receivePort = ReceivePort();
    _isolateReady = Completer<void>();
    _loadCompleter = Completer<int?>();

    _isolateSub = _receivePort!.listen(_onIsolateMessage);
    _rwkv = RWKVMobile();
    await _rwkv!.runIsolate(
      StartOptions(
        sendPort: _receivePort!.sendPort,
        rootIsolateToken: rootToken,
      ),
    );
    await _isolateReady!.future.timeout(const Duration(seconds: 8));

    _events.add(EngineNoticeEvent(
      '正在加载本地 ${weight.name} (${weight.backendBadge} · ${weight.sizeLabel})…',
      isAccent: true,
    ));

    _sendPort!.send(to_rwkv.LoadRWKVModel(
      modelPath: weight.path,
      backend: weight.backend,
      tokenizerPath: inv.tokenizerPath!,
      llamaCppNGpuLayers: weight.backend == Backend.llamacpp ? 99 : null,
    ));

    final loadedId = await _loadCompleter!.future.timeout(
      const Duration(seconds: 90),
      onTimeout: () => null,
    );
    if (loadedId == null || loadedId < 0) {
      await disconnect();
      throw StateError('本地 RWKV 模型加载失败，请检查模型文件或后端兼容性');
    }

    _modelId = loadedId;
    _connected = true;

    // Configure spoken-friendly sampling & character persona
    _sendPort!.send(to_rwkv.SetMaxLength(320, modelID: loadedId));
    _sendPort!.send(to_rwkv.SetSamplerParams(
      temperature: 0.75,
      topK: 40,
      topP: 0.85,
      presencePenalty: 0.35,
      frequencyPenalty: 0.25,
      penaltyDecay: 0.996,
      modelID: loadedId,
    ));
    _applyPersonaPrompt(initialVoice);

    // Attach local SparkTTS if models were synced
    _sparkTtsLoaded = false;
    if (inv.hasSparkTts) {
      _sendPort!.send(to_rwkv.LoadSparkTTSModels(
        wav2vec2Path: inv.sparkWav2VecPath!,
        bicodecTokenizerPath: inv.sparkTokenizerPath!,
        bicodecDetokenizerPath: inv.sparkDetokenizerPath!,
      ));
      _sparkTtsLoaded = true;
    }

    final hw = probeRwkvHardware();
    final htpSuffix = (hw['htp'] ?? '').isNotEmpty ? ' · HTP ${hw['htp']}' : '';
    final modelBadge = '本地 RWKV-7 · ${weight.backendBadge}$htpSuffix';
    final streamBadge = _sparkTtsLoaded
        ? 'SparkTTS 本地流式 · 8 角色声线'
        : '离线直推模式 (${inv.voiceAnchorPaths.length}/8 声线已就绪)';

    _events.add(EngineReadyEvent(
      modelBadge: modelBadge,
      streamBadge: streamBadge,
      activeVoice: initialVoice,
      searchEnabled: false,
      availableVoiceIds: VoicePersona.presets.map((v) => v.id).toList(growable: false),
    ));
    _events.add(EngineNoticeEvent(
      '本地离线引擎已启动 (${weight.name})，完全断网可用',
      isAccent: true,
    ));
  }

  void _applyPersonaPrompt(String voiceId) {
    final mid = _modelId;
    if (mid == null || _sendPort == null) return;
    final persona = VoicePersona.byId(voiceId);
    _sendPort!.send(to_rwkv.SetPrompt('System: ${persona.localPrompt}\n\n', modelID: mid));
  }

  void _onIsolateMessage(dynamic message) {
    if (message is SendPort) {
      _sendPort = message;
      if (_isolateReady != null && !_isolateReady!.isCompleted) {
        _isolateReady!.complete();
      }
      return;
    }
    if (message is! from_rwkv.FromRWKV) return;

    switch (message) {
      case from_rwkv.LoadModelSteps step:
        if (step.status == LoadingStatus.loading && step.progress != null) {
          final pct = (step.progress! * 100).clamp(0, 100).round();
          _events.add(EngineNoticeEvent('本地模型加载进度：$pct%'));
        } else if (step.status == LoadingStatus.loaded) {
          if (_loadCompleter != null && !_loadCompleter!.isCompleted) {
            _loadCompleter!.complete(step.modelID);
          }
        } else if (step.status == LoadingStatus.failedInLoading) {
          _events.add(EngineNoticeEvent('模型加载失败：${step.info ?? "未知错误"}', isError: true));
          if (_loadCompleter != null && !_loadCompleter!.isCompleted) {
            _loadCompleter!.complete(null);
          }
        }
        break;

      case from_rwkv.ResponseBufferContent res:
        _handleStreamingResponse(res.responseBufferContent, res.eosFound);
        break;

      case from_rwkv.Speed spd:
        if (spd.decodeSpeed > 0) _lastDecodeSpeed = spd.decodeSpeed;
        if (spd.prefillSpeed > 0) _lastPrefillSpeed = spd.prefillSpeed;
        break;

      case from_rwkv.TTSStreamingBuffer buf:
        _handleTtsBuffer(buf);
        break;

      case from_rwkv.GenerateStop stop:
        if (stop.error != null && stop.error!.isNotEmpty) {
          _events.add(EngineNoticeEvent('本地生成异常：${stop.error}', isError: true));
          _finishTurn(aborted: true);
        }
        break;

      case from_rwkv.Error err:
        _events.add(EngineNoticeEvent('RWKV 运行时提示：${err.message}', isError: true));
        break;

      default:
        break;
    }
  }

  @override
  void pushMicPcm(Uint8List pcm16k, double rms) {
    if (!_connected) return;

    // Lightweight on-device adaptive energy VAD + S_ctrl-compatible 5-class telemetry
    if (!_userTalking) {
      _noiseFloor = (_noiseFloor * 0.96 + min(rms, 0.03) * 0.04).clamp(0.005, 0.025);
    }
    final speechThresh = max(0.018, _noiseFloor * 2.6);
    final isSpeech = rms >= speechThresh;

    if (isSpeech) {
      _vadSpeechFrames++;
      _vadSilenceFrames = 0;
    } else {
      _vadSilenceFrames++;
      if (_vadSilenceFrames >= 6) {
        _vadSpeechFrames = 0;
        _userTalking = false;
      }
    }

    int action = 0; // IDLE
    var gain = 1.0;
    var softDuck = false;
    var backchannel = false;

    if (_generating) {
      if (_vadSpeechFrames >= 4) {
        // Sustained user speech while AI is speaking -> instant barge-in!
        action = 4; // BARGE_IN
        _vadSpeechFrames = 0;
        unawaited(interrupt());
      } else if (_vadSpeechFrames >= 2) {
        // Brief overlap -> polite soft ducking
        action = 3; // BACKCHANNEL
        gain = 0.65;
        softDuck = true;
        backchannel = true;
      } else {
        action = 2; // KEEP
      }
    } else if (_vadSpeechFrames >= 2) {
      _userTalking = true;
      action = 1; // SPEAK
      _events.add(const EngineStageEvent(StageVisualMode.listening));
    }

    final probs = List<double>.filled(5, 0.04);
    probs[action] = 0.84;
    _events.add(CtrlTelemetryEvent(CtrlTelemetry(
      probs: probs,
      action: action,
      ctrlMs: 0.4,
      gain: gain,
      softDucking: softDuck,
      backchannel: backchannel,
    )));
  }

  @override
  Future<void> sendText(String text) async {
    final cleaned = text.trim();
    final mid = _modelId;
    if (cleaned.isEmpty || !_connected || mid == null || _sendPort == null) return;

    if (_generating) {
      await interrupt();
    }

    _turnCounter++;
    _activeTurnId = _turnCounter;
    _emittedClauses = 0;
    _emittedOffset = 0;
    _latestRawText = '';
    _generating = true;
    _turnSw = Stopwatch()..start();

    _history.add(cleaned);
    _events.add(TurnBeginEvent(turnId: _activeTurnId, userText: cleaned));
    _events.add(const EngineStageEvent(StageVisualMode.thinking));

    _sendPort!.send(to_rwkv.ChatAsync(
      List<String>.from(_history),
      enableReasoning: false,
      forceReasoning: false,
      addGenerationPrompt: true,
      modelID: mid,
      maxLength: 280,
    ));

    _pollTimer?.cancel();
    _pollTimer = Timer.periodic(const Duration(milliseconds: 30), (_) {
      if (!_generating || _sendPort == null || _modelId == null) return;
      _sendPort!.send(to_rwkv.GetResponseBufferContent(
        messages: List<String>.from(_history),
        modelID: _modelId!,
      ));
      _sendPort!.send(to_rwkv.GetPrefillAndDecodeSpeed(modelID: _modelId!));
    });
  }

  void _handleStreamingResponse(String rawText, bool eosFound) {
    if (!_generating) return;
    _latestRawText = rawText;

    // Strip any accidental reasoning envelope so spoken output stays pure
    var clean = rawText;
    final thinkEnd = clean.indexOf('</think>');
    if (thinkEnd >= 0) {
      clean = clean.substring(thinkEnd + 8).trimLeft();
    } else if (clean.startsWith('<think>')) {
      return;
    }

    // Extract optional [自然]/[轻松]/[关切]/[认真] emotion prefix
    var emotion = '自然';
    final tagMatch = RegExp(r'^\[(自然|轻松|关切|认真)\]\s*').firstMatch(clean);
    if (tagMatch != null) {
      emotion = tagMatch.group(1) ?? '自然';
      clean = clean.substring(tagMatch.end);
    }

    if (clean.length > _emittedOffset) {
      final pending = clean.substring(_emittedOffset);
      final splitIdx = _findClauseBoundary(pending, _emittedClauses);
      if (splitIdx > 0) {
        final clause = pending.substring(0, splitIdx).trim();
        _emittedOffset += splitIdx;
        if (clause.isNotEmpty) {
          final segIdx = _emittedClauses++;
          _events.add(SegmentEvent(
            turnId: _activeTurnId,
            index: segIdx,
            text: clause,
            emotion: emotion,
          ));
          _events.add(const EngineStageEvent(StageVisualMode.speaking));
          _maybeSpeakClauseLocally(clause, segIdx);
        }
      }
    }

    if (eosFound) {
      if (clean.length > _emittedOffset) {
        final tail = clean.substring(_emittedOffset).trim();
        if (tail.isNotEmpty) {
          final segIdx = _emittedClauses++;
          _events.add(SegmentEvent(
            turnId: _activeTurnId,
            index: segIdx,
            text: tail,
            emotion: emotion,
          ));
          _maybeSpeakClauseLocally(tail, segIdx);
        }
      }
      _finishTurn(aborted: false, finalCleanText: clean.trim(), emotion: emotion);
    }
  }

  /// Mirrors desktop clause splitter: fast first clause on comma (>=6 chars),
  /// then sentence-level punctuation (。！？；\n) for smooth natural cadence.
  static int _findClauseBoundary(String text, int emittedCount) {
    final hardPunct = RegExp(r'[。！？!?\n；;]');
    final mHard = hardPunct.firstMatch(text);
    if (mHard != null && mHard.end >= 4) {
      return mHard.end;
    }
    if (emittedCount == 0 && text.length >= 8) {
      final softPunct = RegExp(r'[，,、…]');
      final mSoft = softPunct.firstMatch(text);
      if (mSoft != null && mSoft.end >= 6) {
        return mSoft.end;
      }
    }
    return -1;
  }

  Future<void> _maybeSpeakClauseLocally(String clause, int segIdx) async {
    if (!_sparkTtsLoaded || _sendPort == null || _modelId == null) return;
    final anchorWav = _inventory?.voiceAnchorPaths[initialVoice];
    if (anchorWav == null || anchorWav.isEmpty) return;

    try {
      final tmp = await getTemporaryDirectory();
      final outPath = '${tmp.path}${Platform.pathSeparator}rwkv_local_tts_${_activeTurnId}_$segIdx.wav';
      _ttsEmittedSamples = 0;
      _ttsActiveSegIndex = segIdx;
      _sendPort!.send(to_rwkv.StartTTS(
        ttsText: clause,
        instructionText: '',
        promptWavPath: anchorWav,
        outputWavPath: outPath,
        promptSpeechText: '',
        modelID: _modelId!,
      ));
      _ttsPollTimer?.cancel();
      _ttsPollTimer = Timer.periodic(const Duration(milliseconds: 40), (_) {
        if (_sendPort != null && _modelId != null) {
          _sendPort!.send(to_rwkv.GetTTSStreamingBuffer(modelID: _modelId!));
        }
      });
    } catch (_) {}
  }

  void _handleTtsBuffer(from_rwkv.TTSStreamingBuffer buf) {
    final samples = buf.ttsStreamingBuffer;
    if (samples.length > _ttsEmittedSamples) {
      final slice = samples.sublist(_ttsEmittedSamples);
      _ttsEmittedSamples = samples.length;
      final pcm = Int16List(slice.length);
      for (var i = 0; i < slice.length; i++) {
        pcm[i] = slice[i].clamp(-32768, 32767);
      }
      _events.add(AudioChunkEvent(
        turnId: _activeTurnId,
        index: _ttsActiveSegIndex,
        pcm: pcm.buffer.asUint8List(),
        isLast: !buf.generating,
        sampleRate: 16000,
      ));
    }
    if (!buf.generating) {
      _ttsPollTimer?.cancel();
    }
  }

  void _finishTurn({
    required bool aborted,
    String? finalCleanText,
    String emotion = '自然',
  }) {
    _pollTimer?.cancel();
    _ttsPollTimer?.cancel();
    if (!_generating) return;
    _generating = false;
    _turnSw?.stop();
    final elapsedMs = (_turnSw?.elapsedMilliseconds ?? 1).toDouble();

    final reply = (finalCleanText ?? _latestRawText).trim();
    if (!aborted && reply.isNotEmpty) {
      _history.add(reply);
      _events.add(AnswerSummaryEvent(
        turnId: _activeTurnId,
        segments: _emittedClauses > 0 ? const <String>[] : <String>[reply],
        emotion: emotion,
        tokens: max(1, reply.length),
        prefillMs: _lastPrefillSpeed > 0 ? (1000.0 / _lastPrefillSpeed) : 0.0,
        decodeMs: elapsedMs,
        tokensPerSec: _lastDecodeSpeed > 0 ? _lastDecodeSpeed : (1000.0 * reply.length / max(elapsedMs, 1.0)),
      ));
    }

    _events.add(FinishTurnEvent(
      played: _emittedClauses,
      aborted: aborted,
      historyTurns: (_history.length / 2).floor(),
      parity: 0.0,
    ));
  }

  @override
  Future<void> selectVoice(String voiceId) async {
    initialVoice = voiceId;
    _applyPersonaPrompt(voiceId);
    _events.add(VoiceChangedEvent(voiceId));
  }

  @override
  Future<void> confirmPlayed(int turnId, int index) async {
    // Local playback ACK is already tracked directly
  }

  @override
  Future<void> interrupt() async {
    final mid = _modelId;
    if (_generating && mid != null && _sendPort != null) {
      _sendPort!.send(to_rwkv.Stop(modelID: mid));
      _events.add(StopTurnEvent(turnId: _activeTurnId));
      _finishTurn(aborted: true);
    }
  }

  @override
  Future<void> reset() async {
    await interrupt();
    _history.clear();
    final mid = _modelId;
    if (mid != null && _sendPort != null) {
      _sendPort!.send(to_rwkv.ClearStates(modelID: mid));
      _applyPersonaPrompt(initialVoice);
    }
    _events.add(const EngineResetEvent());
  }

  @override
  Future<void> disconnect() async {
    _pollTimer?.cancel();
    _ttsPollTimer?.cancel();
    _generating = false;
    final mid = _modelId;
    if (mid != null && _sendPort != null) {
      try {
        _sendPort!.send(to_rwkv.Stop(modelID: mid));
        _sendPort!.send(to_rwkv.ReleaseRWKVModel(modelID: mid));
      } catch (_) {}
    }
    _modelId = null;
    _connected = false;
    await _isolateSub?.cancel();
    _isolateSub = null;
    _receivePort?.close();
    _receivePort = null;
    _sendPort = null;
    _rwkv = null;
    if (!_events.isClosed) {
      _events.add(const EngineDisconnectedEvent(reason: '本地引擎已释放'));
    }
  }

  @override
  Future<void> dispose() async {
    await disconnect();
    await _events.close();
  }
}
