import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rwkv_duplex_app/services/duplex_engine.dart';
import 'package:rwkv_duplex_app/services/local_engine.dart';
import 'package:rwkv_duplex_app/services/local_model_manager.dart';
import 'package:rwkv_duplex_app/services/sherpa_speech_worker.dart';
import 'package:rwkv_mobile_flutter/from_rwkv.dart' as from_rwkv;
import 'package:rwkv_mobile_flutter/to_rwkv.dart' as to_rwkv;
import 'package:rwkv_mobile_flutter/types.dart';

class FakeRwkvTransport implements RwkvRuntimeTransport {
  final StreamController<from_rwkv.FromRWKV> controller =
      StreamController<from_rwkv.FromRWKV>.broadcast();
  final List<to_rwkv.ToRWKV> sent = <to_rwkv.ToRWKV>[];
  final Set<int> cancelledLoadIds = <int>{};

  bool autoCompleteLoad = true;
  Set<Backend> failBackends = <Backend>{};
  int nextModelId = 10;
  bool detached = false;

  void Function(to_rwkv.ToRWKV req)? onSendHook;

  @override
  Stream<from_rwkv.FromRWKV> get responses => controller.stream;

  @override
  Future<void> ensureStarted() async {}

  @override
  void send(to_rwkv.ToRWKV request) {
    sent.add(request);
    onSendHook?.call(request);

    if (request is to_rwkv.LoadRWKVModel && autoCompleteLoad) {
      Future<void>.microtask(() {
        if (controller.isClosed) return;
        if (failBackends.contains(request.backend)) {
          controller.add(from_rwkv.LoadModelSteps(
            req: request,
            status: LoadingStatus.failedInLoading,
            info: 'Simulated ${request.backend} load failure',
          ));
        } else {
          controller.add(from_rwkv.LoadModelSteps(
            req: request,
            status: LoadingStatus.loaded,
            modelID: nextModelId++,
          ));
        }
      });
    }
  }

  @override
  void markLoadCancelled(int requestId) {
    cancelledLoadIds.add(requestId);
  }

  @override
  Future<void> detach() async {
    detached = true;
  }

  void emit(from_rwkv.FromRWKV msg) {
    if (!controller.isClosed) {
      controller.add(msg);
    }
  }
}

class FakeSpeechProcessor implements LocalSpeechProcessor {
  FakeSpeechProcessor({
    this.hasAsr = true,
    this.hasTts = true,
    this.nextTranscript = '今天天气真不错',
    this.ttsDelay = Duration.zero,
  });

  @override
  final bool hasAsr;

  @override
  final bool hasTts;

  String nextTranscript;
  Duration ttsDelay;
  bool disposed = false;

  final List<int> asrInputByteLengths = <int>[];
  final List<String> synthesizedTexts = <String>[];
  final List<String> usedPromptTexts = <String>[];

  @override
  Future<String> transcribePcm16k(Uint8List pcm16le) async {
    asrInputByteLengths.add(pcm16le.length);
    return nextTranscript;
  }

  @override
  Future<SynthesizedSpeech> synthesizeZeroShot({
    required String text,
    required String promptWavPath,
    required String promptText,
    double speed = 1.0,
  }) async {
    synthesizedTexts.add(text);
    usedPromptTexts.add(promptText);
    if (ttsDelay > Duration.zero) {
      await Future<void>.delayed(ttsDelay);
    }
    final pcm = Uint8List.fromList(<int>[1, 0, 2, 0, 3, 0, 4, 0]);
    return SynthesizedSpeech(pcm16le: pcm, sampleRate: 24000);
  }

  @override
  Future<void> dispose() async {
    disposed = true;
  }
}

void main() {
  group('LocalDuplexEngine clause splitter & tag sanitizer', () {
    test('splits first clause fast on comma (>=6 chars) and subsequent clauses on sentence punctuation', () {
      const s1 = '嗨你好呀朋友，今天过得开心吗？我很想听你说说！';
      final firstCut = LocalDuplexEngine.findClauseBoundary(s1, 0);
      expect(s1.substring(0, firstCut), '嗨你好呀朋友，');

      final rem1 = s1.substring(firstCut);
      // After emittedCount >= 1, commas are ignored to prevent fragmented speech
      expect(LocalDuplexEngine.findClauseBoundary('短句，还不够句号', 1), -1);
      final secondCut = LocalDuplexEngine.findClauseBoundary(rem1, 1);
      expect(rem1.substring(0, secondCut), '今天过得开心吗？');
    });

    test('strips <think> reasoning tags, emotion tags, and SenseVoice special tokens cleanly', () {
      final waiting = LocalDuplexEngine.sanitizeStreamingOutput(
        '<think>internal reasoning',
        eosFound: false,
      );
      expect(waiting.waitingForThinkClose, isTrue);
      expect(waiting.cleanText, isEmpty);

      // Even if <think> was unclosed when EOS hits, it never hangs
      final unclosedAtEos = LocalDuplexEngine.sanitizeStreamingOutput(
        '<think>fallback answer',
        eosFound: true,
      );
      expect(unclosedAtEos.waitingForThinkClose, isFalse);
      expect(unclosedAtEos.cleanText, 'fallback answer');

      final withEmotion = LocalDuplexEngine.sanitizeStreamingOutput(
        '<think>done</think>[轻松] 哈哈，当然可以啦！',
        eosFound: false,
      );
      expect(withEmotion.waitingForThinkClose, isFalse);
      expect(withEmotion.emotion, '轻松');
      expect(withEmotion.cleanText, '哈哈，当然可以啦！');

      expect(
        cleanSenseVoiceTranscript('<|zh|><|HAPPY|><|Speech|><|withitn|>你好三月七！'),
        '你好三月七！',
      );
    });
  });

  group('LocalDuplexEngine lifecycle, TTS queue, barge-in history & QNN fallback', () {
    late Directory modelsDir;
    late Directory tempCacheDir;

    setUp(() async {
      modelsDir = await Directory.systemTemp.createTemp('rwkv_local_eng_models_');
      tempCacheDir = await Directory.systemTemp.createTemp('rwkv_local_eng_cache_');
      final sep = Platform.pathSeparator;
      await File('${modelsDir.path}${sep}rwkv_vocab_v20230424.txt').writeAsString('1 a\n');
      await File('${modelsDir.path}${sep}rwkv7-1.5b-q4.gguf').writeAsBytes(List<int>.filled(64, 1));
      final voicesDir = Directory('${modelsDir.path}${sep}mobile_bundle${sep}voices_anime8');
      await voicesDir.create(recursive: true);
      await File('${voicesDir.path}${sep}march7th.wav').writeAsBytes(List<int>.filled(64, 2));
    });

    tearDown(() async {
      if (await modelsDir.exists()) await modelsDir.delete(recursive: true);
      if (await tempCacheDir.exists()) await tempCacheDir.delete(recursive: true);
    });

    test('waits for GenerateStart before polling and finishes TTS clause queue BEFORE FinishTurnEvent', () async {
      final transport = FakeRwkvTransport();
      final speech = FakeSpeechProcessor(ttsDelay: const Duration(milliseconds: 35));
      final mgr = LocalModelManager(rootDirProvider: () async => modelsDir);

      final engine = LocalDuplexEngine(
        modelManager: mgr,
        runtimeTransportFactory: () => transport,
        speechProcessorFactory: (_) async => speech,
        tempDirProvider: () async => tempCacheDir,
      );

      final events = <DuplexEvent>[];
      final sub = engine.events.listen(events.add);

      await engine.connect();
      expect(engine.isConnected, isTrue);

      await engine.sendText('你好呀');
      final chatReq = transport.sent.whereType<to_rwkv.ChatAsync>().single;

      // Wait 50ms BEFORE emitting GenerateStart -> must NOT have polled GetResponseBufferContent yet!
      await Future<void>.delayed(const Duration(milliseconds: 50));
      expect(transport.sent.whereType<to_rwkv.GetResponseBufferContent>(), isEmpty);

      // Now emit GenerateStart and full multi-clause EOS response immediately
      transport.emit(from_rwkv.GenerateStart(req: chatReq));
      transport.emit(from_rwkv.ResponseBufferContent(
        responseBufferContent: '[轻松] 嗨你好呀朋友，今天天气超棒的！我们去拍照吧。',
        eosFound: true,
        req: null,
      ));

      // Wait for all 3 async TTS clauses (3 * 35ms) to finish synthesizing
      await Future<void>.delayed(const Duration(milliseconds: 200));

      final audioEvents = events.whereType<AudioChunkEvent>().toList();
      expect(audioEvents.length, 3);
      expect(audioEvents.map((a) => a.index).toList(), [0, 1, 2]);

      final lastAudioPos = events.lastIndexWhere((e) => e is AudioChunkEvent);
      final finishPos = events.lastIndexWhere((e) => e is FinishTurnEvent);
      expect(finishPos, greaterThan(lastAudioPos), reason: 'FinishTurnEvent must fire AFTER TTS queue drains');

      expect(engine.debugHistory.length, 2);
      expect(engine.debugHistory[0], '你好呀');
      expect(engine.debugHistory[1], '嗨你好呀朋友，今天天气超棒的！我们去拍照吧。');

      await sub.cancel();
      await engine.dispose();
      expect(speech.disposed, isTrue);
    });

    test('preserves strict even _history pairing across unplayed barge-in, partially played barge-in, and runtime Error', () async {
      final transport = FakeRwkvTransport();
      final speech = FakeSpeechProcessor(hasTts: false);
      final mgr = LocalModelManager(rootDirProvider: () async => modelsDir);

      final engine = LocalDuplexEngine(
        modelManager: mgr,
        runtimeTransportFactory: () => transport,
        speechProcessorFactory: (_) async => speech,
        tempDirProvider: () async => tempCacheDir,
      );
      await engine.connect();

      // 1. Barge-in BEFORE any clause is confirmed played -> pops dangling User prompt (length 0)
      await engine.sendText('第一句被立刻打断');
      final chat1 = transport.sent.whereType<to_rwkv.ChatAsync>().last;
      transport.emit(from_rwkv.GenerateStart(req: chat1));
      transport.emit(from_rwkv.ResponseBufferContent(
        responseBufferContent: '还没来得及播完第一句。第二句也没播。',
        eosFound: false,
      ));
      await pumpEventQueue();
      await engine.interrupt();
      expect(engine.debugHistory.length.isEven, isTrue);
      expect(engine.debugHistory, isEmpty);

      // 2. Barge-in AFTER clause 0 confirmed played, while clause 1 was unplayed -> commits only clause 0!
      await engine.sendText('第二轮部分播报');
      final chat2 = transport.sent.whereType<to_rwkv.ChatAsync>().last;
      transport.emit(from_rwkv.GenerateStart(req: chat2));
      transport.emit(from_rwkv.ResponseBufferContent(
        responseBufferContent: '这是已经播完的第一句。这是还没播出的第二句。',
        eosFound: false,
      ));
      await pumpEventQueue();
      await engine.confirmPlayed(2, 0);
      await engine.interrupt();
      expect(engine.debugHistory.length, 2);
      expect(engine.debugHistory[0], '第二轮部分播报');
      expect(engine.debugHistory[1], '这是已经播完的第一句。');

      // 3. Runtime Error mid-generation -> immediately aborts turn and pops dangling user turn (stays even = 2)
      final events = <DuplexEvent>[];
      final sub = engine.events.listen(events.add);
      await engine.sendText('第三轮触发运行时异常');
      expect(engine.debugHistory.length, 3);
      transport.emit(from_rwkv.Error('Simulated OOM / NPU error'));
      await Future<void>.delayed(const Duration(milliseconds: 20));

      expect(engine.debugHistory.length, 2);
      final fin = events.whereType<FinishTurnEvent>().single;
      expect(fin.aborted, isTrue);
      expect(fin.historyTurns, 1);

      await sub.cancel();
      await engine.dispose();
    });

    test('buffers mic PCM with 3-frame pre-roll, filters <240ms noise, decodes speech via SenseVoice, and emits honest Energy-VAD', () async {
      final transport = FakeRwkvTransport();
      final speech = FakeSpeechProcessor(nextTranscript: '离线语音识别成功');
      final mgr = LocalModelManager(rootDirProvider: () async => modelsDir);

      final engine = LocalDuplexEngine(
        modelManager: mgr,
        runtimeTransportFactory: () => transport,
        speechProcessorFactory: (_) async => speech,
        tempDirProvider: () async => tempCacheDir,
      );

      final events = <DuplexEvent>[];
      final sub = engine.events.listen(events.add);
      await engine.connect();

      final frame = Uint8List(2560);

      // Push pure silence -> telemetry must be honest Energy-VAD ([1, 0, 0, 0, 0]), never hardcoded 0.84
      engine.pushMicPcm(frame, 0.0);
      await pumpEventQueue();
      final silentCtrl = events.whereType<CtrlTelemetryEvent>().last.telemetry;
      expect(silentCtrl.isLocalEnergyVad, isTrue);
      expect(silentCtrl.probs[0], 1.0);

      // Short 2-frame (<240ms) transient noise burst followed by 6 quiet frames -> resets to idle without calling ASR
      engine.pushMicPcm(frame, 0.08);
      engine.pushMicPcm(frame, 0.08);
      for (var i = 0; i < 6; i++) {
        engine.pushMicPcm(frame, 0.002);
      }
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(speech.asrInputByteLengths, isEmpty);

      // Real 4-frame (320ms) utterance preceded by pre-roll frames and followed by 6 quiet frames
      engine.pushMicPcm(frame, 0.002);
      engine.pushMicPcm(frame, 0.002);
      for (var i = 0; i < 4; i++) {
        engine.pushMicPcm(frame, 0.09);
      }
      for (var i = 0; i < 6; i++) {
        engine.pushMicPcm(frame, 0.002);
      }

      await Future<void>.delayed(const Duration(milliseconds: 40));
      // Pre-roll (2 quiet frames before trigger) + 4 speech frames + 2 hangover tail frames = 8 frames * 2560 = 20480 bytes
      expect(speech.asrInputByteLengths.length, 1);
      expect(speech.asrInputByteLengths.single, greaterThanOrEqualTo(6 * 2560));

      final turnBegins = events.whereType<TurnBeginEvent>().toList();
      expect(turnBegins.length, 1);
      expect(turnBegins.single.userText, '离线语音识别成功');

      await sub.cancel();
      await engine.dispose();
    });

    test('stages libQnn*.so into tempDir/assets/lib and automatically falls back to .gguf when QNN is unavailable or fails', () async {
      final sep = Platform.pathSeparator;
      // Add a preferred QNN NPU weight alongside the .gguf weight
      await File('${modelsDir.path}${sep}rwkv7-1.5b-sm8850-qnn.bin')
          .writeAsBytes(List<int>.filled(64, 9));

      // Case 1: libQnnHtp.so missing -> skips failing QNN load and directly loads .gguf fallback with notice
      final transport1 = FakeRwkvTransport();
      final mgr = LocalModelManager(rootDirProvider: () async => modelsDir);
      final engine1 = LocalDuplexEngine(
        modelManager: mgr,
        runtimeTransportFactory: () => transport1,
        speechProcessorFactory: (_) async => FakeSpeechProcessor(hasAsr: false, hasTts: false),
        tempDirProvider: () async => tempCacheDir,
      );
      final events1 = <DuplexEvent>[];
      final sub1 = engine1.events.listen(events1.add);
      await engine1.connect();
      await Future<void>.delayed(const Duration(milliseconds: 10));

      final loads1 = transport1.sent.whereType<to_rwkv.LoadRWKVModel>().toList();
      expect(loads1.length, 1);
      expect(loads1.single.backend, Backend.llamacpp);
      expect(
        events1.whereType<EngineNoticeEvent>().any((n) => n.text.contains('libQnnHtp.so')),
        isTrue,
      );
      await sub1.cancel();
      await engine1.dispose();

      // Case 2: libQnnHtp.so + libQnnHtpV81Skel.so present -> stages into tempDir/assets/lib, attempts QNN, then falls back to .gguf on QNN load failure
      final qnnDir = Directory('${modelsDir.path}${sep}mobile_bundle${sep}qnn_libs');
      await qnnDir.create(recursive: true);
      await File('${qnnDir.path}${sep}libQnnHtp.so').writeAsBytes(List<int>.filled(32, 5));
      await File('${qnnDir.path}${sep}libQnnHtpV81Skel.so').writeAsBytes(List<int>.filled(32, 6));

      final transport2 = FakeRwkvTransport()..failBackends = {Backend.qnn};
      final engine2 = LocalDuplexEngine(
        modelManager: mgr,
        runtimeTransportFactory: () => transport2,
        speechProcessorFactory: (_) async => FakeSpeechProcessor(hasAsr: false, hasTts: false),
        tempDirProvider: () async => tempCacheDir,
      );
      final events2 = <DuplexEvent>[];
      final sub2 = engine2.events.listen(events2.add);
      await engine2.connect();
      await Future<void>.delayed(const Duration(milliseconds: 10));

      expect(await File('${tempCacheDir.path}${sep}assets${sep}lib${sep}libQnnHtp.so').exists(), isTrue);
      expect(await File('${tempCacheDir.path}${sep}assets${sep}lib${sep}libQnnHtpV81Skel.so').exists(), isTrue);

      final loads2 = transport2.sent.whereType<to_rwkv.LoadRWKVModel>().toList();
      expect(loads2.map((l) => l.backend).toList(), [Backend.qnn, Backend.llamacpp]);
      expect(engine2.isConnected, isTrue);

      await sub2.cancel();
      await engine2.dispose();
    });

    test('safely cancels in-flight connect() on disconnect/dispose without leaking loaded model', () async {
      final transport = FakeRwkvTransport()..autoCompleteLoad = false;
      final speech = FakeSpeechProcessor();
      final mgr = LocalModelManager(rootDirProvider: () async => modelsDir);

      final engine = LocalDuplexEngine(
        modelManager: mgr,
        runtimeTransportFactory: () => transport,
        speechProcessorFactory: (_) async => speech,
        tempDirProvider: () async => tempCacheDir,
      );

      final connectFuture = engine.connect();
      // Wait until LoadRWKVModel is sent
      while (transport.sent.whereType<to_rwkv.LoadRWKVModel>().isEmpty) {
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      final loadReq = transport.sent.whereType<to_rwkv.LoadRWKVModel>().single;

      // Cancel mid-load!
      await engine.dispose();
      await connectFuture;

      expect(engine.isConnected, isFalse);
      expect(transport.cancelledLoadIds, contains(loadReq.requestId));
    });
  });
}
