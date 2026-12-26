import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

import 'local_model_manager.dart';

class SynthesizedSpeech {
  const SynthesizedSpeech({
    required this.pcm16le,
    required this.sampleRate,
  });

  final Uint8List pcm16le;
  final int sampleRate;
}

/// Abstract contract for background on-device speech recognition (SenseVoice INT8)
/// and zero-shot 8-character TTS (ZipVoice INT8), allowing clean unit test fakes.
abstract class LocalSpeechProcessor {
  bool get hasAsr;
  bool get hasTts;

  Future<String> transcribePcm16k(Uint8List pcm16le);

  Future<SynthesizedSpeech> synthesizeZeroShot({
    required String text,
    required String promptWavPath,
    required String promptText,
    double speed = 1.0,
  });

  Future<void> dispose();
}

/// Background worker Isolate hosting `sherpa_onnx` FFI bindings off the UI isolate:
/// - Offline ASR: `SenseVoice-Small INT8` (`OfflineSenseVoiceModelConfig`)
/// - Offline 8-Voice TTS: `ZipVoice-Distill INT8` (`OfflineTtsZipVoiceModelConfig`)
class SherpaIsolateSpeechProcessor implements LocalSpeechProcessor {
  SherpaIsolateSpeechProcessor._(
    this._isolate,
    this._receivePort,
    this._sub,
    this._workerPort,
    this._pending, {
    required this.hasAsr,
    required this.hasTts,
  });

  Isolate? _isolate;
  ReceivePort? _receivePort;
  StreamSubscription<dynamic>? _sub;
  SendPort? _workerPort;
  final Map<int, Completer<Map<String, dynamic>>> _pending;
  int _nextReqId = 1;
  bool _disposed = false;

  @override
  final bool hasAsr;

  @override
  final bool hasTts;

  static Future<SherpaIsolateSpeechProcessor> spawn(LocalModelInventory inv) async {
    final receivePort = ReceivePort();
    final portCompleter = Completer<SendPort>();
    final pending = <int, Completer<Map<String, dynamic>>>{};

    final sub = receivePort.listen((dynamic msg) {
      if (msg is SendPort) {
        if (!portCompleter.isCompleted) {
          portCompleter.complete(msg);
        }
        return;
      }
      if (msg is Map) {
        final map = Map<String, dynamic>.from(msg);
        final id = map['id'] as int?;
        if (id != null) {
          final c = pending.remove(id);
          if (c != null && !c.isCompleted) {
            c.complete(map);
          }
        }
      }
    });

    Isolate? isolate;
    try {
      isolate = await Isolate.spawn<_WorkerBootstrap>(
        _sherpaWorkerEntryPoint,
        _WorkerBootstrap(
          hostSendPort: receivePort.sendPort,
          senseVoiceModelPath: inv.senseVoiceReady ? inv.senseVoiceModelPath : null,
          senseVoiceTokensPath: inv.senseVoiceReady ? inv.senseVoiceTokensPath : null,
          zipVoiceEncoderPath: inv.zipVoiceReady ? inv.zipVoiceEncoderPath : null,
          zipVoiceDecoderPath: inv.zipVoiceReady ? inv.zipVoiceDecoderPath : null,
          zipVoiceVocoderPath: inv.zipVoiceReady ? inv.zipVoiceVocoderPath : null,
          zipVoiceTokensPath: inv.zipVoiceReady ? inv.zipVoiceTokensPath : null,
          zipVoiceLexiconPath: inv.zipVoiceReady ? inv.zipVoiceLexiconPath : null,
        ),
        debugName: 'rwkv-sherpa-speech',
      );

      final workerPort = await portCompleter.future.timeout(const Duration(seconds: 10));
      final initCompleter = Completer<Map<String, dynamic>>();
      pending[0] = initCompleter;
      workerPort.send(const <String, dynamic>{'id': 0, 'op': 'init'});
      final initRes = await initCompleter.future.timeout(const Duration(seconds: 45));
      if (initRes['error'] != null) {
        throw StateError('sherpa_onnx 初始化失败: ${initRes['error']}');
      }

      return SherpaIsolateSpeechProcessor._(
        isolate,
        receivePort,
        sub,
        workerPort,
        pending,
        hasAsr: initRes['hasAsr'] == true,
        hasTts: initRes['hasTts'] == true,
      );
    } catch (_) {
      await sub.cancel();
      receivePort.close();
      isolate?.kill(priority: Isolate.immediate);
      rethrow;
    }
  }

  Future<Map<String, dynamic>> _callWorker(
    Map<String, dynamic> payload, {
    Duration timeout = const Duration(seconds: 30),
  }) async {
    if (_disposed || _workerPort == null) {
      throw StateError('SherpaIsolateSpeechProcessor is disposed');
    }
    final id = _nextReqId++;
    final completer = Completer<Map<String, dynamic>>();
    _pending[id] = completer;
    try {
      _workerPort!.send(<String, dynamic>{...payload, 'id': id});
      final res = await completer.future.timeout(timeout);
      final err = res['error'];
      if (err != null) {
        throw StateError(err.toString());
      }
      return res;
    } finally {
      _pending.remove(id);
    }
  }

  @override
  Future<String> transcribePcm16k(Uint8List pcm16le) async {
    if (_disposed || !hasAsr || pcm16le.length < 2) return '';
    final res = await _callWorker(
      <String, dynamic>{
        'op': 'asr',
        'pcm': TransferableTypedData.fromList(<Uint8List>[pcm16le]),
      },
      timeout: const Duration(seconds: 25),
    );
    return (res['text'] as String? ?? '').trim();
  }

  @override
  Future<SynthesizedSpeech> synthesizeZeroShot({
    required String text,
    required String promptWavPath,
    required String promptText,
    double speed = 1.0,
  }) async {
    if (_disposed || !hasTts || text.trim().isEmpty) {
      return SynthesizedSpeech(pcm16le: Uint8List(0), sampleRate: 24000);
    }
    final res = await _callWorker(
      <String, dynamic>{
        'op': 'tts',
        'text': text,
        'promptWavPath': promptWavPath,
        'promptText': promptText,
        'speed': speed,
      },
      timeout: const Duration(seconds: 40),
    );
    final transferable = res['pcm'] as TransferableTypedData?;
    final pcmBytes = transferable != null ? transferable.materialize().asUint8List() : Uint8List(0);
    final sr = (res['sampleRate'] as num?)?.toInt() ?? 24000;
    return SynthesizedSpeech(pcm16le: pcmBytes, sampleRate: sr > 0 ? sr : 24000);
  }

  @override
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;

    final port = _workerPort;
    _workerPort = null;

    if (port != null) {
      final shutdownId = _nextReqId++;
      final done = Completer<Map<String, dynamic>>();
      _pending[shutdownId] = done;
      try {
        port.send(<String, dynamic>{'id': shutdownId, 'op': 'dispose'});
        await done.future.timeout(const Duration(milliseconds: 1200));
      } catch (_) {
      } finally {
        _pending.remove(shutdownId);
      }
    }

    for (final c in _pending.values) {
      if (!c.isCompleted) {
        c.complete(<String, dynamic>{'error': 'disposed'});
      }
    }
    _pending.clear();

    await _sub?.cancel();
    _sub = null;
    _receivePort?.close();
    _receivePort = null;
    _isolate?.kill(priority: Isolate.immediate);
    _isolate = null;
  }
}

class _WorkerBootstrap {
  const _WorkerBootstrap({
    required this.hostSendPort,
    this.senseVoiceModelPath,
    this.senseVoiceTokensPath,
    this.zipVoiceEncoderPath,
    this.zipVoiceDecoderPath,
    this.zipVoiceVocoderPath,
    this.zipVoiceTokensPath,
    this.zipVoiceLexiconPath,
  });

  final SendPort hostSendPort;
  final String? senseVoiceModelPath;
  final String? senseVoiceTokensPath;
  final String? zipVoiceEncoderPath;
  final String? zipVoiceDecoderPath;
  final String? zipVoiceVocoderPath;
  final String? zipVoiceTokensPath;
  final String? zipVoiceLexiconPath;
}

final RegExp _senseVoiceTagRe = RegExp(r'<\|[^|>]+\|>');

String cleanSenseVoiceTranscript(String raw) {
  return raw.replaceAll(_senseVoiceTagRe, '').trim();
}

void _sherpaWorkerEntryPoint(_WorkerBootstrap boot) async {
  final commandPort = ReceivePort();
  boot.hostSendPort.send(commandPort.sendPort);

  sherpa_onnx.OfflineRecognizer? recognizer;
  sherpa_onnx.OfflineTts? tts;
  final promptWaveCache = <String, ({Float32List samples, int sampleRate})>{};

  void releaseAll() {
    promptWaveCache.clear();
    try {
      recognizer?.free();
    } catch (_) {}
    recognizer = null;
    try {
      tts?.free();
    } catch (_) {}
    tts = null;
  }

  final threadCount = (Platform.numberOfProcessors ~/ 2).clamp(2, 4);

  await for (final dynamic rawMsg in commandPort) {
    if (rawMsg is! Map) continue;
    final msg = Map<String, dynamic>.from(rawMsg);
    final id = msg['id'] as int? ?? 0;
    final op = msg['op'] as String? ?? '';

    if (op == 'init') {
      try {
        await sherpa_onnx.initBindingsAsync();

        if (boot.senseVoiceModelPath != null && boot.senseVoiceTokensPath != null) {
          recognizer = sherpa_onnx.OfflineRecognizer(
            sherpa_onnx.OfflineRecognizerConfig(
              model: sherpa_onnx.OfflineModelConfig(
                senseVoice: sherpa_onnx.OfflineSenseVoiceModelConfig(
                  model: boot.senseVoiceModelPath!,
                  useInverseTextNormalization: true,
                ),
                tokens: boot.senseVoiceTokensPath!,
                numThreads: threadCount,
                debug: false,
                provider: 'cpu',
              ),
            ),
          );
        }

        if (boot.zipVoiceEncoderPath != null &&
            boot.zipVoiceDecoderPath != null &&
            boot.zipVoiceVocoderPath != null &&
            boot.zipVoiceTokensPath != null) {
          tts = sherpa_onnx.OfflineTts(
            sherpa_onnx.OfflineTtsConfig(
              model: sherpa_onnx.OfflineTtsModelConfig(
                zipvoice: sherpa_onnx.OfflineTtsZipVoiceModelConfig(
                  encoder: boot.zipVoiceEncoderPath!,
                  decoder: boot.zipVoiceDecoderPath!,
                  vocoder: boot.zipVoiceVocoderPath!,
                  tokens: boot.zipVoiceTokensPath!,
                  lexicon: boot.zipVoiceLexiconPath ?? '',
                ),
                numThreads: threadCount,
                debug: false,
                provider: 'cpu',
              ),
              maxNumSentences: 1,
            ),
          );
        }

        boot.hostSendPort.send(<String, dynamic>{
          'id': id,
          'hasAsr': recognizer != null,
          'hasTts': tts != null,
        });
      } catch (e) {
        releaseAll();
        boot.hostSendPort.send(<String, dynamic>{
          'id': id,
          'error': e.toString(),
        });
      }
      continue;
    }

    if (op == 'asr') {
      try {
        final rec = recognizer;
        final transferable = msg['pcm'] as TransferableTypedData?;
        if (rec == null || transferable == null) {
          boot.hostSendPort.send(<String, dynamic>{'id': id, 'text': ''});
          continue;
        }
        final pcmBytes = transferable.materialize().asUint8List();
        final sampleCount = pcmBytes.length ~/ 2;
        if (sampleCount <= 0) {
          boot.hostSendPort.send(<String, dynamic>{'id': id, 'text': ''});
          continue;
        }

        final bd = ByteData.sublistView(pcmBytes);
        final floats = Float32List(sampleCount);
        for (var i = 0; i < sampleCount; i++) {
          floats[i] = bd.getInt16(i * 2, Endian.little) / 32768.0;
        }

        final stream = rec.createStream();
        String decodedText = '';
        try {
          stream.acceptWaveform(samples: floats, sampleRate: 16000);
          rec.decode(stream);
          decodedText = cleanSenseVoiceTranscript(rec.getResult(stream).text);
        } finally {
          stream.free();
        }

        boot.hostSendPort.send(<String, dynamic>{
          'id': id,
          'text': decodedText,
        });
      } catch (e) {
        boot.hostSendPort.send(<String, dynamic>{
          'id': id,
          'error': 'SenseVoice 解码异常: $e',
        });
      }
      continue;
    }

    if (op == 'tts') {
      try {
        final engine = tts;
        final text = (msg['text'] as String? ?? '').trim();
        final promptWavPath = (msg['promptWavPath'] as String? ?? '').trim();
        final promptText = (msg['promptText'] as String? ?? '').trim();
        final speed = (msg['speed'] as num?)?.toDouble() ?? 1.0;

        if (engine == null || text.isEmpty) {
          boot.hostSendPort.send(<String, dynamic>{
            'id': id,
            'pcm': TransferableTypedData.fromList(<Uint8List>[Uint8List(0)]),
            'sampleRate': 24000,
          });
          continue;
        }

        Float32List? refAudio;
        var refSampleRate = 0;
        if (promptWavPath.isNotEmpty) {
          var cached = promptWaveCache[promptWavPath];
          if (cached == null && File(promptWavPath).existsSync()) {
            final wave = sherpa_onnx.readWave(promptWavPath);
            if (wave.samples.isNotEmpty && wave.sampleRate > 0) {
              cached = (samples: wave.samples, sampleRate: wave.sampleRate);
              promptWaveCache[promptWavPath] = cached;
            }
          }
          if (cached != null) {
            refAudio = cached.samples;
            refSampleRate = cached.sampleRate;
          }
        }

        final generated = engine.generateWithConfig(
          text: text,
          config: sherpa_onnx.OfflineTtsGenerationConfig(
            speed: speed,
            numSteps: 4,
            referenceAudio: refAudio,
            referenceSampleRate: refSampleRate,
            referenceText: (refAudio != null && promptText.isNotEmpty) ? promptText : '',
          ),
        );

        final floats = generated.samples;
        final pcm16 = Int16List(floats.length);
        for (var i = 0; i < floats.length; i++) {
          final scaled = (floats[i] * 32767.0).round();
          pcm16[i] = scaled.clamp(-32768, 32767);
        }
        final outBytes = pcm16.buffer.asUint8List(pcm16.offsetInBytes, pcm16.lengthInBytes);

        boot.hostSendPort.send(<String, dynamic>{
          'id': id,
          'pcm': TransferableTypedData.fromList(<Uint8List>[outBytes]),
          'sampleRate': generated.sampleRate > 0 ? generated.sampleRate : engine.sampleRate,
        });
      } catch (e) {
        boot.hostSendPort.send(<String, dynamic>{
          'id': id,
          'error': 'ZipVoice 合成异常: $e',
        });
      }
      continue;
    }

    if (op == 'dispose') {
      releaseAll();
      boot.hostSendPort.send(<String, dynamic>{'id': id, 'disposed': true});
      commandPort.close();
      break;
    }
  }
}
