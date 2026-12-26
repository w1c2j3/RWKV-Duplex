import 'dart:async';
import 'dart:collection';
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
import 'sherpa_speech_worker.dart';

/// Abstract transport wrapping the background `RWKVMobile` FFI Isolate
/// so lifecycle management and deterministic unit testing stay clean.
abstract class RwkvRuntimeTransport {
  Stream<from_rwkv.FromRWKV> get responses;
  Future<void> ensureStarted();
  void send(to_rwkv.ToRWKV request);
  void markLoadCancelled(int requestId);
  Future<void> detach();
}

/// Managed process-wide singleton hosting `RWKVMobile` so repeated connect/disconnect
/// cycles reuse one isolate instead of leaking background FFI isolates, and automatically
/// releases native models whose load finishes after a cancelled `connect()`.
class _SharedRwkvIsolateHost {
  _SharedRwkvIsolateHost._();

  static final _SharedRwkvIsolateHost instance = _SharedRwkvIsolateHost._();

  RWKVMobile? _rwkv;
  ReceivePort? _receivePort;
  StreamSubscription<dynamic>? _sub;
  SendPort? _sendPort;
  Future<void>? _starting;

  final StreamController<from_rwkv.FromRWKV> _broadcast =
      StreamController<from_rwkv.FromRWKV>.broadcast();
  final Set<int> _cancelledLoadReqIds = <int>{};

  Stream<from_rwkv.FromRWKV> get responses => _broadcast.stream;

  Future<void> ensureStarted() async {
    if (_sendPort != null && _rwkv != null) return;
    if (_starting != null) {
      await _starting;
      return;
    }
    final completer = Completer<void>();
    _starting = completer.future;

    try {
      final rootToken = ServicesBinding.rootIsolateToken;
      if (rootToken == null) {
        throw StateError('RootIsolateToken unavailable');
      }
      final port = ReceivePort();
      final ready = Completer<SendPort>();
      _receivePort = port;
      _sub = port.listen((dynamic message) {
        if (message is SendPort) {
          _sendPort = message;
          if (!ready.isCompleted) {
            ready.complete(message);
          }
          return;
        }
        if (message is from_rwkv.FromRWKV) {
          if (message is from_rwkv.LoadModelSteps &&
              message.status == LoadingStatus.loaded &&
              message.modelID != null &&
              message.req != null &&
              _cancelledLoadReqIds.remove(message.req!.requestId)) {
            // Connect was cancelled while native C++ load thread was running -> release immediately!
            _sendPort?.send(to_rwkv.ReleaseRWKVModel(modelID: message.modelID!));
            return;
          }
          if (!_broadcast.isClosed) {
            _broadcast.add(message);
          }
        }
      });

      final rwkv = RWKVMobile();
      _rwkv = rwkv;
      await rwkv.runIsolate(
        StartOptions(
          sendPort: port.sendPort,
          rootIsolateToken: rootToken,
        ),
      );
      await ready.future.timeout(const Duration(seconds: 10));
      completer.complete();
    } catch (e, st) {
      await _sub?.cancel();
      _sub = null;
      _receivePort?.close();
      _receivePort = null;
      _sendPort = null;
      _rwkv = null;
      completer.completeError(e, st);
      rethrow;
    } finally {
      _starting = null;
    }
  }

  void send(to_rwkv.ToRWKV request) {
    _sendPort?.send(request);
  }

  void markLoadCancelled(int requestId) {
    _cancelledLoadReqIds.add(requestId);
  }
}

class _ManagedRwkvIsolateTransport implements RwkvRuntimeTransport {
  final _SharedRwkvIsolateHost _host = _SharedRwkvIsolateHost.instance;

  @override
  Stream<from_rwkv.FromRWKV> get responses => _host.responses;

  @override
  Future<void> ensureStarted() => _host.ensureStarted();

  @override
  void send(to_rwkv.ToRWKV request) => _host.send(request);

  @override
  void markLoadCancelled(int requestId) => _host.markLoadCancelled(requestId);

  @override
  Future<void> detach() async {}
}

class _NoopSpeechProcessor implements LocalSpeechProcessor {
  const _NoopSpeechProcessor();

  @override
  bool get hasAsr => false;

  @override
  bool get hasTts => false;

  @override
  Future<String> transcribePcm16k(Uint8List pcm16le) async => '';

  @override
  Future<SynthesizedSpeech> synthesizeZeroShot({
    required String text,
    required String promptWavPath,
    required String promptText,
    double speed = 1.0,
  }) async =>
      SynthesizedSpeech(pcm16le: Uint8List(0), sampleRate: 24000);

  @override
  Future<void> dispose() async {}
}

class _TtsClauseJob {
  const _TtsClauseJob({
    required this.turnId,
    required this.turnEpoch,
    required this.segIndex,
    required this.text,
    required this.voiceId,
  });

  final int turnId;
  final int turnEpoch;
  final int segIndex;
  final String text;
  final String voiceId;
}

/// On-Device Offline Cascade Full-Duplex Engine:
/// - Offline Speech Recognition: `sherpa_onnx` SenseVoice-Small INT8 (background Isolate)
/// - Offline Spoken LLM: `RWKVMobile` RWKV-7 (Qualcomm QNN HTP NPU `.so` with automatic `.gguf` fallback)
/// - Offline 8-Character Zero-Shot TTS: `sherpa_onnx` ZipVoice-Distill INT8 + 8 studio voice anchors
class LocalDuplexEngine implements DuplexEngine {
  LocalDuplexEngine({
    required this.modelManager,
    this.preferredModelPath,
    this.initialVoice = 'march7th',
    this.nativeLibraryDir = '',
    RwkvRuntimeTransport Function()? runtimeTransportFactory,
    Future<LocalSpeechProcessor> Function(LocalModelInventory inv)? speechProcessorFactory,
    this.tempDirProvider,
    this.modelLoadTimeout = const Duration(seconds: 90),
  })  : _runtimeTransportFactory = runtimeTransportFactory ?? _ManagedRwkvIsolateTransport.new,
        _speechProcessorFactory = speechProcessorFactory ?? _defaultSpeechProcessorFactory;

  static const int _preRollMaxFrames = 3; // ~240 ms @ 80 ms/frame
  static const int _minSpeechFrames = 3; // >= 240 ms active speech
  static const int _minSpeechBytes = 7680; // 240 ms @ 16 kHz mono PCM16
  static const int _maxUtteranceFrames = 375; // 30 s safety cap

  final LocalModelManager modelManager;
  String? preferredModelPath;
  String initialVoice;
  String nativeLibraryDir;

  final RwkvRuntimeTransport Function() _runtimeTransportFactory;
  final Future<LocalSpeechProcessor> Function(LocalModelInventory inv) _speechProcessorFactory;
  final Future<Directory> Function()? tempDirProvider;
  final Duration modelLoadTimeout;

  final StreamController<DuplexEvent> _events = StreamController<DuplexEvent>.broadcast();
  final List<String> _history = <String>[];

  RwkvRuntimeTransport? _transport;
  StreamSubscription<from_rwkv.FromRWKV>? _transportSub;
  LocalSpeechProcessor? _speechProcessor;

  LocalModelInventory? _inventory;
  int? _modelId;
  bool _sparkTtsLoaded = false;
  bool _connected = false;
  bool _disposed = false;
  bool _generating = false;
  bool _llmDecoding = false;
  bool _llmEosReached = false;
  bool _ttsDraining = false;

  int _sessionEpoch = 0;
  int _turnEpoch = 0;
  int _turnCounter = 0;
  int _activeTurnId = 0;
  int? _activeChatRequestId;
  int? _pendingLoadRequestId;

  int _emittedClauses = 0;
  int _emittedOffset = 0;
  int _confirmedPlayedCount = 0;
  final List<String> _turnClauses = <String>[];
  final ListQueue<_TtsClauseJob> _ttsQueue = ListQueue<_TtsClauseJob>();

  String _latestCleanText = '';
  String _pendingFinalCleanText = '';
  String _pendingFinalEmotion = '自然';

  double _lastDecodeSpeed = 0.0;
  double _lastPrefillSpeed = 0.0;
  Stopwatch? _turnSw;
  Timer? _pollTimer;

  // On-device adaptive Energy-VAD & PCM16 utterance ring buffer
  final ListQueue<Uint8List> _preRollFrames = ListQueue<Uint8List>();
  final List<Uint8List> _speechPcmChunks = <Uint8List>[];
  int _vadSpeechFrames = 0;
  int _vadSilenceFrames = 0;
  int _activeSpeechFrames = 0;
  bool _userTalking = false;
  bool _asrBusy = false;
  bool _warnedMissingAsr = false;
  double _noiseFloor = 0.008;

  Completer<int?>? _loadCompleter;

  @override
  DuplexMode get mode => DuplexMode.local;

  @override
  bool get isConnected => _connected && !_disposed;

  @override
  Stream<DuplexEvent> get events => _events.stream;

  /// Read-only view of conversation history (`[User, Assistant, ...]`), exposed for testing.
  List<String> get debugHistory => List<String>.unmodifiable(_history);

  static Future<LocalSpeechProcessor> _defaultSpeechProcessorFactory(LocalModelInventory inv) {
    if (inv.senseVoiceReady || inv.zipVoiceReady) {
      return SherpaIsolateSpeechProcessor.spawn(inv);
    }
    return Future<LocalSpeechProcessor>.value(const _NoopSpeechProcessor());
  }

  void _emit(DuplexEvent event) {
    if (!_disposed && !_events.isClosed) {
      _events.add(event);
    }
  }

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

  /// Stages Qualcomm QNN shared libraries (`libQnnHtp.so`, `libQnnSystem.so`, `libQnnHtpV81Stub.so`,
  /// `libQnnHtpV81Skel.so`, etc.) into `${tempDir}/assets/lib/` where `rwkv_mobile_flutter` expects them.
  Future<bool> stageQnnRuntimeLibraries({
    required LocalModelInventory inv,
    required String weightPath,
  }) async {
    Directory tempDir;
    try {
      tempDir = tempDirProvider != null ? await tempDirProvider!() : await getTemporaryDirectory();
    } catch (_) {
      return false;
    }

    final sep = Platform.pathSeparator;
    final dstDir = Directory('${tempDir.path}${sep}assets${sep}lib');
    if (!await dstDir.exists()) {
      await dstDir.create(recursive: true);
    }

    final candidateDirs = <String>[
      if (nativeLibraryDir.trim().isNotEmpty) nativeLibraryDir.trim(),
      '${inv.rootDir}${sep}mobile_bundle${sep}qnn_libs',
      '${inv.rootDir}${sep}qnn_libs',
      inv.rootDir,
      File(weightPath).parent.path,
    ];

    final discovered = <String, String>{...inv.qnnLibPaths};
    for (final dirPath in candidateDirs) {
      if (dirPath.isEmpty) continue;
      final dir = Directory(dirPath);
      if (!await dir.exists()) continue;
      try {
        await for (final entity in dir.list(followLinks: true)) {
          if (entity is! File) continue;
          final name = entity.path.split(sep).last;
          final lower = name.toLowerCase();
          if (lower.startsWith('libqnn') && lower.endsWith('.so')) {
            discovered.putIfAbsent(name, () => entity.path);
          }
        }
      } catch (_) {}
    }

    for (final entry in discovered.entries) {
      final fileName = entry.key;
      final srcFile = File(entry.value);
      if (!await srcFile.exists()) continue;
      final dstPath = '${dstDir.path}$sep$fileName';
      final dstFile = File(dstPath);
      if (await dstFile.exists()) {
        try {
          if (await dstFile.length() == await srcFile.length()) continue;
          await dstFile.delete();
        } catch (_) {}
      }
      try {
        final link = Link(dstPath);
        if (await link.exists()) {
          await link.delete();
        }
        await link.create(srcFile.path);
        if (await File(dstPath).exists()) continue;
      } catch (_) {
        // Fallback to file copy on filesystems disallowing symlinks
      }
      try {
        await srcFile.copy(dstPath);
      } catch (_) {}
    }

    final qnnHtpName = Platform.isWindows ? 'QnnHtp.dll' : 'libQnnHtp.so';
    return File('${dstDir.path}$sep$qnnHtpName').exists();
  }

  Future<int?> _tryLoadWeight({
    required RwkvRuntimeTransport transport,
    required LocalRwkvWeight weight,
    required String tokenizerPath,
    required int epoch,
  }) async {
    _emit(EngineNoticeEvent(
      '正在加载本地 ${weight.name} (${weight.backendBadge} · ${weight.sizeLabel})…',
      isAccent: true,
    ));

    final completer = Completer<int?>();
    _loadCompleter = completer;
    final loadReq = to_rwkv.LoadRWKVModel(
      modelPath: weight.path,
      backend: weight.backend,
      tokenizerPath: tokenizerPath,
      llamaCppNGpuLayers: weight.backend == Backend.llamacpp ? 99 : null,
    );
    _pendingLoadRequestId = loadReq.requestId;
    transport.send(loadReq);

    final loadedId = await completer.future.timeout(
      modelLoadTimeout,
      onTimeout: () => null,
    );

    if (_pendingLoadRequestId == loadReq.requestId) {
      _pendingLoadRequestId = null;
    }

    if (_disposed || epoch != _sessionEpoch) {
      if (loadedId != null && loadedId >= 0) {
        transport.send(to_rwkv.ReleaseRWKVModel(modelID: loadedId));
      } else {
        transport.markLoadCancelled(loadReq.requestId);
      }
      return null;
    }

    if (loadedId == null) {
      transport.markLoadCancelled(loadReq.requestId);
    }
    return loadedId;
  }

  @override
  Future<void> connect() async {
    if (_disposed) {
      throw StateError('LocalDuplexEngine has been disposed');
    }
    if (_connected) return;

    final myEpoch = ++_sessionEpoch;
    _emit(const EngineNoticeEvent('正在扫描本机离线模型与 NPU/语音组件…'));

    final inv = await modelManager.scan();
    if (_disposed || myEpoch != _sessionEpoch) return;
    _inventory = inv;

    var selectedWeight = inv.pickPreferredWeight(preferredPath: preferredModelPath);
    if (selectedWeight == null || !inv.hasTokenizer) {
      final missing = <String>[
        if (selectedWeight == null) 'RWKV-7 权重 (.gguf 或 QNN .so)',
        if (!inv.hasTokenizer) '词表 (rwkv_vocab_v20230424.txt)',
      ].join('、');
      _emit(EngineNoticeEvent(
        '本地离线引擎未就绪：缺少 $missing。\n'
        '请点击右上角「设置」从局域网一键同步离线包，或将模型放入：\n${inv.rootDir}',
        isError: true,
      ));
      throw StateError('Missing local RWKV model/tokenizer ($missing)');
    }

    final transport = _runtimeTransportFactory();
    _transport = transport;
    _transportSub = transport.responses.listen(_onRuntimeMessage);

    try {
      await transport.ensureStarted();
    } catch (e) {
      await _cleanupSessionResources();
      rethrow;
    }
    if (_disposed || myEpoch != _sessionEpoch) {
      await _cleanupSessionResources();
      return;
    }

    // Qualcomm QNN HTP NPU shared library staging + automatic GGUF fallback ([P0-12])
    var activeWeight = selectedWeight;
    int? loadedId;

    if (activeWeight.backend == Backend.qnn) {
      final hasQnnHtp = await stageQnnRuntimeLibraries(
        inv: inv,
        weightPath: activeWeight.path,
      );
      if (_disposed || myEpoch != _sessionEpoch) {
        await _cleanupSessionResources();
        return;
      }

      final ggufFallback = inv.pickGgufFallback(excludePath: activeWeight.path);
      if (!hasQnnHtp && ggufFallback != null) {
        _emit(EngineNoticeEvent(
          '未检测到高通 QNN 运行库 (libQnnHtp.so)，自动回退至通用 GGUF (${ggufFallback.name})…',
        ));
        activeWeight = ggufFallback;
        loadedId = await _tryLoadWeight(
          transport: transport,
          weight: activeWeight,
          tokenizerPath: inv.tokenizerPath!,
          epoch: myEpoch,
        );
      } else {
        loadedId = await _tryLoadWeight(
          transport: transport,
          weight: activeWeight,
          tokenizerPath: inv.tokenizerPath!,
          epoch: myEpoch,
        );
        if ((loadedId == null || loadedId < 0) &&
            ggufFallback != null &&
            !_disposed &&
            myEpoch == _sessionEpoch) {
          _emit(EngineNoticeEvent(
            'QNN HTP NPU 模型加载失败，自动回退至通用 GGUF (${ggufFallback.name})…',
          ));
          activeWeight = ggufFallback;
          loadedId = await _tryLoadWeight(
            transport: transport,
            weight: activeWeight,
            tokenizerPath: inv.tokenizerPath!,
            epoch: myEpoch,
          );
        }
      }
    } else {
      loadedId = await _tryLoadWeight(
        transport: transport,
        weight: activeWeight,
        tokenizerPath: inv.tokenizerPath!,
        epoch: myEpoch,
      );
    }

    if (_disposed || myEpoch != _sessionEpoch) {
      if (loadedId != null && loadedId >= 0) {
        transport.send(to_rwkv.ReleaseRWKVModel(modelID: loadedId));
      }
      await _cleanupSessionResources();
      return;
    }

    if (loadedId == null || loadedId < 0) {
      await _cleanupSessionResources();
      throw StateError('本地 RWKV 模型加载失败，请检查模型文件或后端兼容性');
    }

    _modelId = loadedId;

    // Spawn background sherpa_onnx Isolate for SenseVoice INT8 ASR + ZipVoice INT8 8-Voice TTS
    LocalSpeechProcessor speechProc = const _NoopSpeechProcessor();
    try {
      speechProc = await _speechProcessorFactory(inv);
    } catch (e) {
      _emit(EngineNoticeEvent('本地语音组件加载失败，已降级为离线文字模式：$e', isError: true));
    }

    if (_disposed || myEpoch != _sessionEpoch) {
      await speechProc.dispose();
      await _cleanupSessionResources();
      return;
    }

    _speechProcessor = speechProc;
    _connected = true;
    _warnedMissingAsr = false;
    _resetVadBuffers();

    // Configure spoken-friendly sampling & character persona
    transport.send(to_rwkv.SetMaxLength(320, modelID: loadedId));
    transport.send(to_rwkv.SetSamplerParams(
      temperature: 0.75,
      topK: 40,
      topP: 0.85,
      presencePenalty: 0.35,
      frequencyPenalty: 0.25,
      penaltyDecay: 0.996,
      modelID: loadedId,
    ));
    _applyPersonaPrompt(initialVoice);

    _sparkTtsLoaded = false;

    final hw = probeRwkvHardware();
    final htpSuffix = (activeWeight.backend == Backend.qnn && (hw['htp'] ?? '').isNotEmpty)
        ? ' · HTP ${hw['htp']}'
        : '';
    final modelBadge = '本地 RWKV-7 · ${activeWeight.backendBadge}$htpSuffix';
    final streamBadge = switch ((speechProc.hasAsr, speechProc.hasTts)) {
      (true, true) => 'SenseVoice INT8 + ZipVoice INT8 · 8 声线离线级联',
      (false, true) => 'ZipVoice INT8 本地合成 · 8 角色声线',
      (true, false) => 'SenseVoice INT8 本地识别 · 文字回复',
      (false, false) => '离线文字模式 (${inv.voiceAnchorPaths.length}/8 声线已同步)',
    };

    _emit(EngineReadyEvent(
      modelBadge: modelBadge,
      streamBadge: streamBadge,
      activeVoice: initialVoice,
      searchEnabled: false,
      availableVoiceIds: VoicePersona.presets.map((v) => v.id).toList(growable: false),
    ));
    _emit(EngineNoticeEvent(
      '本地离线引擎已启动 (${activeWeight.name})，完全断网可用',
      isAccent: true,
    ));
  }

  void _applyPersonaPrompt(String voiceId) {
    final mid = _modelId;
    final transport = _transport;
    if (mid == null || transport == null) return;
    final persona = VoicePersona.byId(voiceId);
    transport.send(to_rwkv.SetPrompt('System: ${persona.localPrompt}\n\n', modelID: mid));
  }

  void _resetVadBuffers() {
    _preRollFrames.clear();
    _speechPcmChunks.clear();
    _vadSpeechFrames = 0;
    _vadSilenceFrames = 0;
    _activeSpeechFrames = 0;
    _userTalking = false;
  }

  void _startResponsePollTimer() {
    _pollTimer?.cancel();
    _pollTimer = Timer.periodic(const Duration(milliseconds: 30), (_) {
      if (_disposed || !_generating || !_llmDecoding || _transport == null || _modelId == null) {
        return;
      }
      _transport!.send(to_rwkv.GetResponseBufferContent(
        messages: List<String>.from(_history),
        modelID: _modelId!,
      ));
      _transport!.send(to_rwkv.GetPrefillAndDecodeSpeed(modelID: _modelId!));
    });
  }

  void _onRuntimeMessage(from_rwkv.FromRWKV message) {
    if (_disposed) return;

    switch (message) {
      case from_rwkv.LoadModelSteps step:
        if (_pendingLoadRequestId != null &&
            step.req != null &&
            step.req!.requestId != _pendingLoadRequestId) {
          return;
        }
        if (step.status == LoadingStatus.loading && step.progress != null) {
          final pct = (step.progress! * 100).clamp(0, 100).round();
          _emit(EngineNoticeEvent('本地模型加载进度：$pct%'));
        } else if (step.status == LoadingStatus.loaded) {
          if (_loadCompleter != null && !_loadCompleter!.isCompleted) {
            _loadCompleter!.complete(step.modelID);
          }
        } else if (step.status == LoadingStatus.failedInLoading) {
          _emit(EngineNoticeEvent('模型加载失败：${step.info ?? "未知错误"}', isError: true));
          if (_loadCompleter != null && !_loadCompleter!.isCompleted) {
            _loadCompleter!.complete(null);
          }
        }
        break;

      case from_rwkv.GenerateStart start:
        if (!_generating) break;
        if (_activeChatRequestId != null &&
            start.req != null &&
            start.req!.requestId != _activeChatRequestId) {
          break;
        }
        _llmDecoding = true;
        _startResponsePollTimer();
        break;

      case from_rwkv.ResponseBufferContent res:
        if (!_generating || !_llmDecoding) break;
        _handleStreamingResponse(res.responseBufferContent, res.eosFound);
        break;

      case from_rwkv.Speed spd:
        if (spd.decodeSpeed > 0) _lastDecodeSpeed = spd.decodeSpeed;
        if (spd.prefillSpeed > 0) _lastPrefillSpeed = spd.prefillSpeed;
        break;

      case from_rwkv.GenerateStop stop:
        if (_activeChatRequestId != null &&
            stop.req != null &&
            stop.req is to_rwkv.ChatAsync &&
            stop.req!.requestId != _activeChatRequestId) {
          break;
        }
        if (stop.error != null && stop.error!.isNotEmpty) {
          _emit(EngineNoticeEvent('本地生成异常：${stop.error}', isError: true));
          if (_generating) {
            _finishTurn(aborted: true);
          }
        }
        break;

      case from_rwkv.Error err:
        _emit(EngineNoticeEvent('RWKV 运行时错误：${err.message}', isError: true));
        if (_generating) {
          _finishTurn(aborted: true);
        }
        break;

      default:
        break;
    }
  }

  static List<double> _computeEnergyVadDistribution({
    required int action,
    required double rms,
    required double noiseFloor,
    required double speechThresh,
  }) {
    if (rms <= 0.0001 && action == 0) {
      return const <double>[1.0, 0.0, 0.0, 0.0, 0.0];
    }
    final snrConf = ((rms - noiseFloor) / max(0.012, speechThresh * 2.2 - noiseFloor)).clamp(0.0, 1.0);
    final activeConf = switch (action) {
      0 => (1.0 - snrConf * 0.7).clamp(0.55, 1.0),
      2 => (1.0 - snrConf * 0.6).clamp(0.55, 0.98),
      1 || 3 || 4 => (0.52 + snrConf * 0.46).clamp(0.52, 0.98),
      _ => 0.8,
    };
    final remainder = (1.0 - activeConf).clamp(0.0, 0.48);
    final otherShare = remainder / 4.0;
    return List<double>.generate(
      5,
      (i) => i == action ? activeConf : otherShare,
      growable: false,
    );
  }

  @override
  void pushMicPcm(Uint8List pcm16k, double rms) {
    if (_disposed || !_connected || pcm16k.isEmpty) return;

    final vadSw = Stopwatch()..start();
    final frameCopy = Uint8List.fromList(pcm16k);

    if (!_userTalking && !_asrBusy) {
      _noiseFloor = (_noiseFloor * 0.96 + min(rms, 0.03) * 0.04).clamp(0.005, 0.025);
    }
    final speechThresh = max(0.018, _noiseFloor * 2.6);
    final isSpeech = rms >= speechThresh;

    var action = 0; // IDLE
    var gain = 1.0;
    var softDuck = false;
    var backchannel = false;

    if (_generating) {
      _pushPreRollFrame(frameCopy);
      if (isSpeech) {
        _vadSpeechFrames++;
        _vadSilenceFrames = 0;
      } else {
        _vadSilenceFrames++;
        if (_vadSilenceFrames >= 6) {
          _vadSpeechFrames = 0;
        }
      }

      if (_vadSpeechFrames >= 4) {
        // Sustained user speech while AI is speaking -> instant barge-in + seamless speech capture!
        action = 4; // BARGE
        _userTalking = true;
        _speechPcmChunks
          ..clear()
          ..addAll(_preRollFrames);
        _preRollFrames.clear();
        _activeSpeechFrames = _vadSpeechFrames;
        _vadSilenceFrames = 0;
        _vadSpeechFrames = 0;
        unawaited(interrupt());
        _emit(const EngineStageEvent(StageVisualMode.listening));
      } else if (_vadSpeechFrames >= 2) {
        // Brief overlap -> polite soft ducking (0.65x)
        action = 3; // BACKCH
        gain = 0.65;
        softDuck = true;
        backchannel = true;
      } else {
        action = 2; // KEEP
      }
    } else if (!_userTalking) {
      _pushPreRollFrame(frameCopy);
      if (isSpeech) {
        _vadSpeechFrames++;
        _vadSilenceFrames = 0;
        if (_vadSpeechFrames >= 2 && !_asrBusy) {
          _userTalking = true;
          _speechPcmChunks
            ..clear()
            ..addAll(_preRollFrames);
          _preRollFrames.clear();
          _activeSpeechFrames = _vadSpeechFrames;
          action = 1; // SPEAK
          _emit(const EngineStageEvent(StageVisualMode.listening));
        }
      } else {
        _vadSilenceFrames++;
        if (_vadSilenceFrames >= 6) {
          _vadSpeechFrames = 0;
        }
      }
    } else {
      // Currently capturing user speech utterance
      _speechPcmChunks.add(frameCopy);
      if (isSpeech) {
        _vadSpeechFrames++;
        _activeSpeechFrames++;
        _vadSilenceFrames = 0;
        action = 1; // SPEAK
      } else {
        _vadSilenceFrames++;
        if (_vadSilenceFrames < 6) {
          action = 1; // SPEAK hangover
        } else {
          // Speech ended after >= 6 quiet frames (~480 ms)
          action = 0; // IDLE
          _finalizeCapturedUtterance(trailingSilenceFrames: _vadSilenceFrames);
        }
      }

      if (_userTalking && _speechPcmChunks.length >= _maxUtteranceFrames) {
        _finalizeCapturedUtterance(trailingSilenceFrames: 0);
      }
    }

    vadSw.stop();
    final probs = _computeEnergyVadDistribution(
      action: action,
      rms: rms,
      noiseFloor: _noiseFloor,
      speechThresh: speechThresh,
    );
    _emit(CtrlTelemetryEvent(CtrlTelemetry(
      probs: probs,
      action: action,
      ctrlMs: vadSw.elapsedMicroseconds / 1000.0,
      gain: gain,
      softDucking: softDuck,
      backchannel: backchannel,
      isLocalEnergyVad: true,
    )));
  }

  void _pushPreRollFrame(Uint8List frameCopy) {
    _preRollFrames.addLast(frameCopy);
    while (_preRollFrames.length > _preRollMaxFrames) {
      _preRollFrames.removeFirst();
    }
  }

  void _finalizeCapturedUtterance({required int trailingSilenceFrames}) {
    _userTalking = false;
    _vadSpeechFrames = 0;
    _vadSilenceFrames = 0;

    // Trim excess trailing silence beyond 2 hangover frames (~160 ms)
    final excessQuiet = max(0, trailingSilenceFrames - 2);
    final keepCount = max(0, _speechPcmChunks.length - excessQuiet);
    final activeSpeech = _activeSpeechFrames;
    _activeSpeechFrames = 0;

    final builder = BytesBuilder(copy: false);
    for (var i = 0; i < keepCount; i++) {
      builder.add(_speechPcmChunks[i]);
    }
    _speechPcmChunks.clear();
    final pcmUtterance = builder.takeBytes();

    if (activeSpeech < _minSpeechFrames || pcmUtterance.length < _minSpeechBytes) {
      // Segment too short (< 240 ms) -> reset stage to idle without running ASR
      _emit(const EngineStageEvent(StageVisualMode.idle));
      return;
    }

    final proc = _speechProcessor;
    if (proc == null || !proc.hasAsr) {
      _emit(const EngineStageEvent(StageVisualMode.idle));
      if (!_warnedMissingAsr) {
        _warnedMissingAsr = true;
        _emit(const EngineNoticeEvent(
          '未检测到 SenseVoice INT8 离线语音识别模型，请在「设置」同步离线基础包',
        ));
      }
      return;
    }

    _emit(const EngineStageEvent(StageVisualMode.thinking));
    unawaited(_decodeUtteranceAndSend(pcmUtterance, _sessionEpoch));
  }

  Future<void> _decodeUtteranceAndSend(Uint8List pcm16k, int epoch) async {
    final proc = _speechProcessor;
    if (proc == null || _disposed || !_connected || epoch != _sessionEpoch) return;

    _asrBusy = true;
    try {
      final transcript = await proc.transcribePcm16k(pcm16k);
      if (_disposed || !_connected || epoch != _sessionEpoch) return;
      final cleaned = transcript.trim();
      if (cleaned.isNotEmpty) {
        await sendText(cleaned);
      } else if (!_generating && !_userTalking) {
        _emit(const EngineStageEvent(StageVisualMode.idle));
      }
    } catch (e) {
      if (!_disposed && _connected && epoch == _sessionEpoch) {
        _emit(EngineNoticeEvent('离线语音识别失败：$e', isError: true));
        if (!_generating && !_userTalking) {
          _emit(const EngineStageEvent(StageVisualMode.idle));
        }
      }
    } finally {
      _asrBusy = false;
    }
  }

  @override
  Future<void> sendText(String text) async {
    final cleaned = text.trim();
    final mid = _modelId;
    final transport = _transport;
    if (cleaned.isEmpty || _disposed || !_connected || mid == null || transport == null) return;

    if (_generating) {
      await interrupt();
    }
    if (_disposed || !_connected) return;

    _turnCounter++;
    _turnEpoch++;
    _activeTurnId = _turnCounter;
    _emittedClauses = 0;
    _emittedOffset = 0;
    _confirmedPlayedCount = 0;
    _turnClauses.clear();
    _ttsQueue.clear();
    _latestCleanText = '';
    _pendingFinalCleanText = '';
    _pendingFinalEmotion = '自然';
    _generating = true;
    _llmDecoding = false;
    _llmEosReached = false;
    _turnSw = Stopwatch()..start();

    _history.add(cleaned);
    _emit(TurnBeginEvent(turnId: _activeTurnId, userText: cleaned));
    _emit(const EngineStageEvent(StageVisualMode.thinking));

    final chatReq = to_rwkv.ChatAsync(
      List<String>.from(_history),
      enableReasoning: false,
      forceReasoning: false,
      addGenerationPrompt: true,
      modelID: mid,
      maxLength: 280,
    );
    _activeChatRequestId = chatReq.requestId;
    _pollTimer?.cancel();
    transport.send(chatReq);
  }

  /// Strips `<think>...</think>` envelopes and `[自然|轻松|关切|认真]` emotion tags cleanly.
  static ({String cleanText, String emotion, bool waitingForThinkClose}) sanitizeStreamingOutput(
    String rawText, {
    required bool eosFound,
  }) {
    var clean = rawText;
    final trimmedLeft = clean.trimLeft();

    final thinkEnd = trimmedLeft.indexOf('</think>');
    if (thinkEnd >= 0) {
      clean = trimmedLeft.substring(thinkEnd + 8).trimLeft();
    } else if (trimmedLeft.startsWith('<think>')) {
      if (!eosFound) {
        return (cleanText: '', emotion: '自然', waitingForThinkClose: true);
      }
      // If EOS arrived with an unclosed <think>, strip the tag prefix instead of hanging forever
      clean = trimmedLeft.substring(7).trimLeft();
    } else if (!eosFound && trimmedLeft.isNotEmpty && '<think>'.startsWith(trimmedLeft)) {
      return (cleanText: '', emotion: '自然', waitingForThinkClose: true);
    }

    var emotion = '自然';
    final tagMatch = RegExp(r'^\[(自然|轻松|关切|认真)\]\s*').firstMatch(clean);
    if (tagMatch != null) {
      emotion = tagMatch.group(1) ?? '自然';
      clean = clean.substring(tagMatch.end);
    } else if (!eosFound && clean.startsWith('[') && clean.length < 5 && !clean.contains(']')) {
      // Wait for closing bracket of emotion tag prefix
      return (cleanText: '', emotion: '自然', waitingForThinkClose: true);
    }

    return (cleanText: clean, emotion: emotion, waitingForThinkClose: false);
  }

  void _handleStreamingResponse(String rawText, bool eosFound) {
    if (_disposed || !_generating || !_llmDecoding) return;

    final sanitized = sanitizeStreamingOutput(rawText, eosFound: eosFound);
    if (sanitized.waitingForThinkClose && !eosFound) {
      return;
    }

    final clean = sanitized.cleanText;
    final emotion = sanitized.emotion;
    _latestCleanText = clean;

    while (clean.length > _emittedOffset) {
      final pending = clean.substring(_emittedOffset);
      final splitIdx = findClauseBoundary(pending, _emittedClauses);
      if (splitIdx <= 0) break;
      final clause = pending.substring(0, splitIdx).trim();
      _emittedOffset += splitIdx;
      if (clause.isNotEmpty) {
        _emitAndEnqueueClause(clause, emotion);
      }
    }

    if (eosFound) {
      _pollTimer?.cancel();
      _llmDecoding = false;

      if (clean.length > _emittedOffset) {
        final tail = clean.substring(_emittedOffset).trim();
        _emittedOffset = clean.length;
        if (tail.isNotEmpty) {
          _emitAndEnqueueClause(tail, emotion);
        }
      }

      _pendingFinalCleanText = clean.trim();
      _pendingFinalEmotion = emotion;
      _llmEosReached = true;

      if (!_ttsDraining && _ttsQueue.isEmpty) {
        _finishTurn(
          aborted: false,
          finalCleanText: _pendingFinalCleanText,
          emotion: _pendingFinalEmotion,
        );
      }
    }
  }

  void _emitAndEnqueueClause(String clause, String emotion) {
    final segIdx = _emittedClauses++;
    _turnClauses.add(clause);
    _emit(SegmentEvent(
      turnId: _activeTurnId,
      index: segIdx,
      text: clause,
      emotion: emotion,
    ));
    _emit(const EngineStageEvent(StageVisualMode.speaking));

    final proc = _speechProcessor;
    if (proc != null && proc.hasTts) {
      _ttsQueue.addLast(_TtsClauseJob(
        turnId: _activeTurnId,
        turnEpoch: _turnEpoch,
        segIndex: segIdx,
        text: clause,
        voiceId: initialVoice,
      ));
      if (!_ttsDraining) {
        unawaited(_drainTtsQueue(_turnEpoch));
      }
    }
  }

  Future<void> _drainTtsQueue(int epoch) async {
    if (_ttsDraining) return;
    _ttsDraining = true;
    try {
      while (_ttsQueue.isNotEmpty && !_disposed && _generating && epoch == _turnEpoch) {
        final job = _ttsQueue.removeFirst();
        final proc = _speechProcessor;
        if (proc == null || !proc.hasTts) continue;

        final anchorWav = _inventory?.voiceAnchorPaths[job.voiceId] ?? '';
        final promptText =
            _inventory?.voiceAnchorPrompts[job.voiceId] ?? VoicePersona.byId(job.voiceId).anchorPromptText;

        SynthesizedSpeech synth;
        try {
          synth = await proc.synthesizeZeroShot(
            text: job.text,
            promptWavPath: anchorWav,
            promptText: promptText,
          );
        } catch (e) {
          if (!_disposed && _generating && epoch == _turnEpoch) {
            _emit(EngineNoticeEvent('本地语音合成异常：$e', isError: true));
          }
          continue;
        }

        if (_disposed || !_generating || epoch != _turnEpoch) {
          return;
        }

        if (synth.pcm16le.isNotEmpty) {
          _emit(AudioChunkEvent(
            turnId: job.turnId,
            index: job.segIndex,
            pcm: synth.pcm16le,
            isLast: true,
            sampleRate: synth.sampleRate,
          ));
        }
      }
    } finally {
      _ttsDraining = false;
      if (!_disposed &&
          _generating &&
          epoch == _turnEpoch &&
          _llmEosReached &&
          _ttsQueue.isEmpty) {
        _finishTurn(
          aborted: false,
          finalCleanText: _pendingFinalCleanText,
          emotion: _pendingFinalEmotion,
        );
      }
    }
  }

  /// Mirrors desktop clause splitter: fast first clause on comma (>=6 chars),
  /// then sentence-level punctuation (。！？；\n) for smooth natural cadence.
  static int findClauseBoundary(String text, int emittedCount) {
    final hardPunct = RegExp(r'[。！？!?\n；;]');
    final mHard = hardPunct.firstMatch(text);
    if (emittedCount == 0 && text.length >= 8) {
      final softPunct = RegExp(r'[，,、…]');
      final mSoft = softPunct.firstMatch(text);
      if (mSoft != null && mSoft.end >= 6 && (mHard == null || mSoft.end < mHard.end)) {
        return mSoft.end;
      }
    }
    if (mHard != null && mHard.end >= 4) {
      return mHard.end;
    }
    return -1;
  }

  void _finishTurn({
    required bool aborted,
    String? finalCleanText,
    String emotion = '自然',
  }) {
    _pollTimer?.cancel();
    if (!_generating) return;

    _generating = false;
    _llmDecoding = false;
    _llmEosReached = false;
    _activeChatRequestId = null;
    _turnEpoch++;
    _ttsQueue.clear();
    _turnSw?.stop();
    final elapsedMs = (_turnSw?.elapsedMilliseconds ?? 1).toDouble();

    if (!aborted) {
      final reply = (finalCleanText ??
              (_turnClauses.isNotEmpty ? _turnClauses.join() : _latestCleanText))
          .trim();
      if (reply.isNotEmpty) {
        _history.add(reply);
        _emit(AnswerSummaryEvent(
          turnId: _activeTurnId,
          segments: _emittedClauses > 0 ? const <String>[] : <String>[reply],
          emotion: emotion,
          tokens: max(1, reply.length),
          prefillMs: _lastPrefillSpeed > 0 ? (1000.0 / _lastPrefillSpeed) : 0.0,
          decodeMs: elapsedMs,
          tokensPerSec:
              _lastDecodeSpeed > 0 ? _lastDecodeSpeed : (1000.0 * reply.length / max(elapsedMs, 1.0)),
        ));
      } else if (_history.length.isOdd) {
        // Never leave a dangling odd User entry if reply was empty
        _history.removeLast();
      }
    } else {
      // Aborted/Errored turn ([P1-22]): commit confirmed spoken clauses or pop dangling user turn
      final safeCount = _confirmedPlayedCount.clamp(0, _turnClauses.length);
      final confirmedReply = safeCount > 0 ? _turnClauses.take(safeCount).join().trim() : '';
      if (confirmedReply.isNotEmpty) {
        _history.add(confirmedReply);
      } else if (_history.length.isOdd) {
        _history.removeLast();
      }
    }

    final playedCount = aborted
        ? _confirmedPlayedCount.clamp(0, _emittedClauses)
        : _emittedClauses;

    _emit(FinishTurnEvent(
      played: playedCount,
      aborted: aborted,
      historyTurns: _history.length ~/ 2,
      parity: 0.0,
    ));
  }

  @override
  Future<void> selectVoice(String voiceId) async {
    initialVoice = voiceId;
    await interrupt();
    _history.clear();
    final mid = _modelId;
    final transport = _transport;
    if (mid != null && transport != null) {
      transport.send(to_rwkv.ClearStates(modelID: mid));
      _applyPersonaPrompt(voiceId);
    }
    _emit(VoiceChangedEvent(voiceId, contextReset: true));
  }

  @override
  Future<void> confirmPlayed(int turnId, int index) async {
    if (turnId == _activeTurnId && index >= 0) {
      _confirmedPlayedCount = max(_confirmedPlayedCount, min(_turnClauses.length, index + 1));
    }
  }

  @override
  Future<void> interrupt() async {
    if (!_generating) return;
    final mid = _modelId;
    final transport = _transport;
    final turnId = _activeTurnId;
    if (mid != null && transport != null) {
      transport.send(to_rwkv.Stop(modelID: mid));
    }
    _emit(StopTurnEvent(turnId: turnId));
    _finishTurn(aborted: true);
  }

  @override
  Future<void> reset() async {
    await interrupt();
    _resetVadBuffers();
    _history.clear();
    final mid = _modelId;
    final transport = _transport;
    if (mid != null && transport != null) {
      transport.send(to_rwkv.ClearStates(modelID: mid));
      _applyPersonaPrompt(initialVoice);
    }
    _emit(const EngineResetEvent());
  }

  Future<void> _cleanupSessionResources() async {
    _pollTimer?.cancel();
    _pollTimer = null;
    if (_generating) {
      _finishTurn(aborted: true);
    }
    _generating = false;
    _llmDecoding = false;
    _llmEosReached = false;
    _ttsQueue.clear();
    _resetVadBuffers();

    final transport = _transport;
    final pendingLoadReq = _pendingLoadRequestId;
    _pendingLoadRequestId = null;
    if (pendingLoadReq != null && transport != null) {
      transport.markLoadCancelled(pendingLoadReq);
    }
    if (_loadCompleter != null && !_loadCompleter!.isCompleted) {
      _loadCompleter!.complete(null);
    }
    _loadCompleter = null;

    final mid = _modelId;
    _modelId = null;
    if (transport != null) {
      try {
        if (_sparkTtsLoaded) {
          transport.send(to_rwkv.ReleaseTTSModels());
        }
        if (mid != null) {
          transport.send(to_rwkv.Stop(modelID: mid));
          transport.send(to_rwkv.ReleaseRWKVModel(modelID: mid));
        }
      } catch (_) {}
    }
    _sparkTtsLoaded = false;

    await _transportSub?.cancel();
    _transportSub = null;
    if (transport != null) {
      await transport.detach();
    }
    _transport = null;

    final proc = _speechProcessor;
    _speechProcessor = null;
    if (proc != null) {
      await proc.dispose();
    }
  }

  @override
  Future<void> disconnect() async {
    _sessionEpoch++;
    final wasConnected = _connected;
    _connected = false;
    await _cleanupSessionResources();
    if (wasConnected) {
      _emit(const EngineDisconnectedEvent(reason: '本地引擎已释放'));
    }
  }

  @override
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    await disconnect();
    await _events.close();
  }
}
