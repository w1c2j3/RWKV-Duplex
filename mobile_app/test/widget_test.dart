import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rwkv_duplex_app/main.dart';
import 'package:rwkv_duplex_app/models/duplex_models.dart';
import 'package:rwkv_duplex_app/services/cloud_engine.dart';
import 'package:rwkv_duplex_app/services/duplex_engine.dart';

void main() {
  group('VoicePersona & Hardware Models', () {
    test('ships all 8 curated built-in anime characters with zero custom upload', () {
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
    test('normalizes LAN/Cloud URLs and appends token query', () {
      final ws1 = CloudDuplexEngine.buildWebSocketUri('192.168.1.50:8765', authToken: 'sec123');
      expect(ws1.scheme, 'ws');
      expect(ws1.host, '192.168.1.50');
      expect(ws1.port, 8765);
      expect(ws1.path, '/ws');
      expect(ws1.queryParameters['token'], 'sec123');

      final ws2 = CloudDuplexEngine.buildWebSocketUri('https://duplex.example.com/');
      expect(ws2.scheme, 'wss');
      expect(ws2.path, '/ws');
      expect(ws2.queryParameters, isEmpty);
    });

    test('decodes ready, segment, audio, control, stop, finish events accurately', () async {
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
      engine.handleServerMessage({'type': 'stop', 'id': 1});
      engine.handleServerMessage({
        'type': 'finish',
        'played': 1,
        'aborted': true,
        'history': 1,
        'parity': 0.0,
      });

      await Future<void>.delayed(const Duration(milliseconds: 20));
      await sub.cancel();
      await engine.dispose();

      expect(received.length, 7);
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
      expect(ctrl.telemetry.gain, closeTo(0.65, 1e-6));

      final fin = received[6] as FinishTurnEvent;
      expect(fin.aborted, isTrue);
      expect(fin.parity, 0.0);
    });
  });

  group('RwkvDuplexApp Widget Smoke Test', () {
    testWidgets('renders dual-mode switcher, 8 built-in voices, and stage without errors', (tester) async {
      await tester.pumpWidget(const RwkvDuplexApp());
      await tester.pump(const Duration(milliseconds: 50));

      expect(find.text('RWKV-7 全双工'), findsOneWidget);
      expect(find.text('云端'), findsOneWidget);
      expect(find.text('本地'), findsOneWidget);
      expect(find.text('三月七'), findsOneWidget);
      expect(find.text('芙宁娜'), findsOneWidget);

      // Switch to Local Offline Mode
      await tester.tap(find.text('本地'));
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.textContaining('完全离线推理'), findsOneWidget);

      // Open S_ctrl telemetry drawer
      await tester.tap(find.byIcon(Icons.insights_rounded));
      await tester.pump(const Duration(milliseconds: 100));
      expect(find.text('S_ctrl 决策头'), findsOneWidget);
    });
  });
}
