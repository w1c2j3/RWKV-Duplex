import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:rwkv_duplex_app/main.dart';
import 'package:rwkv_duplex_app/models/duplex_models.dart';
import 'package:rwkv_duplex_app/services/cloud_engine.dart';
import 'package:rwkv_duplex_app/services/duplex_engine.dart';

void main() {
  group('VoicePersona & Hardware Models', () {
    test('ships all 8 curated built-in anime characters with anchor prompts and zero custom upload', () {
      expect(VoicePersona.presets.length, 8);
      final ids = VoicePersona.presets.map((v) => v.id).toSet();
      expect(
        ids,
        containsAll([
          'march7th',
          'furina',
          'firefly',
          'kafka',
          'silverwolf',
          'zhongli',
          'danheng',
          'aventurine',
        ]),
      );
      for (final v in VoicePersona.presets) {
        expect(v.name.isNotEmpty, isTrue);
        expect(v.localPrompt.isNotEmpty, isTrue);
        expect(v.anchorPromptText.isNotEmpty, isTrue);
      }
    });

    test('detects OnePlus 15 / SM8850 HTP v81 hardware', () {
      const dev = DuplexDeviceInfo(
        platform: 'android',
        manufacturer: 'OnePlus',
        model: 'OnePlus 15',
        socModel: 'SM8850',
        ramGb: 16.0,
        aecAvailable: true,
        rwkvSocName: 'Snapdragon 8 Elite Gen 5',
        htpArch: 'v81',
      );
      expect(dev.isOnePlus15OrSM8850, isTrue);
      expect(dev.hardwareHeadline, contains('HTP v81'));
      expect(dev.hardwareHeadline, contains('16 GB'));
    });
  });

  group('CloudDuplexEngine v4.2 Protocol', () {
    test('normalizes LAN/Cloud URLs without redundant query token on native IO by default', () {
      final wsNative = CloudDuplexEngine.buildWebSocketUri(
        '192.168.1.50:8765',
        authToken: 'sec123',
      );
      expect(wsNative.scheme, 'ws');
      expect(wsNative.host, '192.168.1.50');
      expect(wsNative.port, 8765);
      expect(wsNative.path, '/ws');
      expect(wsNative.queryParameters, isEmpty);

      final wsWithQuery = CloudDuplexEngine.buildWebSocketUri(
        '192.168.1.50:8765',
        authToken: 'sec123',
        includeQueryToken: true,
      );
      expect(wsWithQuery.queryParameters['token'], 'sec123');

      final wsTls = CloudDuplexEngine.buildWebSocketUri('https://duplex.example.com/');
      expect(wsTls.scheme, 'wss');
      expect(wsTls.path, '/ws');
      expect(wsTls.queryParameters, isEmpty);
    });

    test('frames arbitrary PCM slices into exact 2560-byte WebSocket frames and maps 1013 close code', () {
      final engine = CloudDuplexEngine(serverUrl: 'http://127.0.0.1:8765');
      expect(engine.frameMicPcmChunks(Uint8List(1000)), isEmpty);
      final first = engine.frameMicPcmChunks(Uint8List(2000));
      expect(first.length, 1);
      expect(first.single.length, 2560);
      final second = engine.frameMicPcmChunks(Uint8List(2120));
      expect(second.length, 1);
      expect(second.single.length, 2560);

      final busyMsg = CloudDuplexEngine.formatCloseReason(1013, '已有通话，请先在其他页面挂断');
      expect(busyMsg, contains('1013'));
      expect(busyMsg, contains('已有通话'));
      engine.dispose();
    });

    test('decodes ready, segment, audio, control, voice context_reset, stop, finish events accurately', () async {
      final engine = CloudDuplexEngine(serverUrl: 'http://127.0.0.1:8765');
      final received = <DuplexEvent>[];
      final sub = engine.events.listen(received.add);

      engine.handleServerMessage({
        'type': 'ready',
        'model_name': 'v2-audio-w8a16.rwkvq',
        'model_layers': 24,
        'quantized': true,
        'vram_used_mib': 1640.0,
        'tts_backend': 'qwen',
        'tts_size': '0.6B',
        'tts_chunk_size': 4,
        'voice': 'furina',
        'voices': [
          {'id': 'march7th', 'name': '三月七'},
          {'id': 'furina', 'name': '芙宁娜'},
        ],
      });
      engine.handleServerMessage({'type': 'begin', 'id': 1, 'text': '你好呀'});
      engine.handleServerMessage({
        'type': 'segment',
        'id': 1,
        'index': 0,
        'text': '嗨！今天过得怎么样？',
        'emotion': '轻松',
      });
      engine.handleServerMessage({
        'type': 'audio',
        'id': 1,
        'index': 0,
        'pcm': base64Encode(Uint8List.fromList([0, 0, 12, 0])),
        'is_last': true,
      });
      engine.handleServerMessage({
        'type': 'control',
        'ms': 4.2,
        'probs': [0.05, 0.05, 0.1, 0.75, 0.05],
        'action': 3,
        'gain': 0.65,
        'soft_ducking': true,
        'backchannel': true,
      });
      engine.handleServerMessage({
        'type': 'voice',
        'voice': 'kafka',
        'context_reset': true,
      });
      engine.handleServerMessage({'type': 'stop', 'id': 1});
      engine.handleServerMessage({
        'type': 'finish',
        'played': 1,
        'aborted': true,
        'history': 1,
        'parity': 0.0,
      });

      await Future<void>.delayed(const Duration(milliseconds: 20));
      await engine.dispose();
      // Late messages after dispose must never emit
      engine.handleServerMessage({'type': 'notice', 'text': 'late'});
      await sub.cancel();

      expect(received.length, 8);
      final ready = received[0] as EngineReadyEvent;
      expect(ready.modelBadge, contains('1.5B'));
      expect(ready.modelBadge, contains('W8A16'));
      expect(ready.activeVoice, 'furina');

      final seg = received[2] as SegmentEvent;
      expect(seg.text, '嗨！今天过得怎么样？');
      expect(seg.emotion, '轻松');

      final aud = received[3] as AudioChunkEvent;
      expect(aud.pcm.length, 4);
      expect(aud.sampleRate, 24000);

      final ctrl = received[4] as CtrlTelemetryEvent;
      expect(ctrl.telemetry.softDucking, isTrue);
      expect(ctrl.telemetry.isLocalEnergyVad, isFalse);
      expect(ctrl.telemetry.gain, closeTo(0.65, 1e-6));

      final vc = received[5] as VoiceChangedEvent;
      expect(vc.voiceId, 'kafka');
      expect(vc.contextReset, isTrue);

      final fin = received[7] as FinishTurnEvent;
      expect(fin.aborted, isTrue);
      expect(fin.parity, 0.0);
    });
  });

  group('RwkvDuplexApp Widget Smoke Test', () {
    testWidgets('renders dual-mode switcher, distinguishes Cloud S_ctrl vs Local Energy-VAD cascade', (tester) async {
      await tester.pumpWidget(const RwkvDuplexApp());
      await tester.pump(const Duration(milliseconds: 50));

      expect(find.text('RWKV-7 全双工'), findsOneWidget);
      expect(find.text('云端'), findsOneWidget);
      expect(find.text('本地'), findsOneWidget);
      expect(find.text('三月七'), findsOneWidget);
      expect(find.text('芙宁娜'), findsOneWidget);

      // Open telemetry drawer in Cloud mode -> shows S_ctrl neural head
      await tester.tap(find.byIcon(Icons.insights_rounded));
      await tester.pump(const Duration(milliseconds: 100));
      expect(find.text('S_ctrl 决策头'), findsOneWidget);

      // Switch to Local Offline Mode -> updates subtitle & telemetry to honest offline cascade
      await tester.tap(find.text('本地'));
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.textContaining('完全离线推理'), findsOneWidget);
      expect(find.text('Energy-VAD 端侧遥测'), findsOneWidget);
    });
  });
}
