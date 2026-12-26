import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rwkv_duplex_app/services/local_model_manager.dart';

String _sha256Bytes(List<int> bytes) => sha256.convert(bytes).toString().toLowerCase();

void main() {
  group('LocalModelManager path safety & atomic sync', () {
    late Directory tempRoot;
    late Directory bundleRoot;

    setUp(() async {
      tempRoot = await Directory.systemTemp.createTemp('rwkv_model_mgr_test_');
      bundleRoot = Directory('${tempRoot.path}${Platform.pathSeparator}mobile_bundle');
      await bundleRoot.create(recursive: true);
    });

    tearDown(() async {
      if (await tempRoot.exists()) {
        await tempRoot.delete(recursive: true);
      }
    });

    test('rejects path traversal, absolute paths, backslashes, manifest.json, and .part/.tmp targets', () async {
      final invalidPaths = <String>[
        '',
        '/',
        '/etc/passwd',
        '../escape.bin',
        'sensevoice_int8/../../escape.onnx',
        './tokens.txt',
        'sensevoice_int8/./tokens.txt',
        'sensevoice_int8/',
        r'sensevoice_int8\tokens.txt',
        'manifest.json',
        'subdir/manifest.json',
        'vocab/rwkv_vocab_v20230424.txt.part',
        'vocab/rwkv_vocab_v20230424.txt.tmp',
      ];
      for (final bad in invalidPaths) {
        expect(
          LocalModelManager.resolveSafeBundleTarget(bad, bundleRoot),
          isNull,
          reason: 'Expected "$bad" to be rejected',
        );
      }

      // Symlink escape inside bundleRoot must also be rejected
      final outsideDir = await Directory.systemTemp.createTemp('rwkv_outside_escape_');
      try {
        final escapeLink = Link('${bundleRoot.path}${Platform.pathSeparator}voices_anime8');
        await escapeLink.create(outsideDir.path);
        expect(
          LocalModelManager.resolveSafeBundleTarget('voices_anime8/march7th.wav', bundleRoot),
          isNull,
        );
      } finally {
        await outsideDir.delete(recursive: true);
      }

      // Valid nested path inside bundleRoot succeeds
      final valid = LocalModelManager.resolveSafeBundleTarget(
        'sensevoice_int8/model.int8.onnx',
        bundleRoot,
      );
      expect(valid, isNotNull);
      expect(valid!.path.startsWith(bundleRoot.resolveSymbolicLinksSync()), isTrue);
    });

    test('downloads via .part, verifies streaming SHA-256, writes manifest.json LAST, and scans inventory', () async {
      final vocabBytes = utf8.encode('1 hello\n2 world\n');
      final svModelBytes = List<int>.generate(256, (i) => i & 0xFF);
      final svTokBytes = utf8.encode('<blk> 0\n你好 1\n');
      final zipEncBytes = List<int>.generate(128, (i) => (i * 3) & 0xFF);
      final zipDecBytes = List<int>.generate(128, (i) => (i * 7) & 0xFF);
      final zipVocBytes = List<int>.generate(128, (i) => (i * 11) & 0xFF);
      final zipTokBytes = utf8.encode('a 1\nb 2\n');
      final zipLexBytes = utf8.encode('你好 ni3 hao3\n');
      final anchorWavBytes = List<int>.filled(64, 42);
      final voicesJsonBytes = utf8.encode(jsonEncode({
        'voices': [
          {
            'id': 'march7th',
            'name': '三月七',
            'wav': 'voices_anime8/march7th.wav',
            'prompt_text': '测试锚点参考文本',
          },
        ],
      }));

      final payloadByRel = <String, List<int>>{
        'vocab/rwkv_vocab_v20230424.txt': vocabBytes,
        'sensevoice_int8/model.int8.onnx': svModelBytes,
        'sensevoice_int8/tokens.txt': svTokBytes,
        'zipvoice_int8/encoder.int8.onnx': zipEncBytes,
        'zipvoice_int8/decoder.int8.onnx': zipDecBytes,
        'zipvoice_int8/vocos_24khz.onnx': zipVocBytes,
        'zipvoice_int8/tokens.txt': zipTokBytes,
        'zipvoice_int8/lexicon.txt': zipLexBytes,
        'voices_anime8/march7th.wav': anchorWavBytes,
        'voices_anime8/voices.json': voicesJsonBytes,
      };

      var existedDuringFileFetch = false;
      final manifestFileOnDisk = File('${bundleRoot.path}${Platform.pathSeparator}manifest.json');

      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));

      server.listen((req) async {
        final path = req.uri.path;
        if (path == '/mobile-bundle/manifest.json') {
          final manifest = {
            'schema': 'rwkv-duplex-mobile-bundle-v1',
            'files': [
              for (final e in payloadByRel.entries)
                {
                  'path': e.key,
                  'size': e.value.length,
                  'sha256': _sha256Bytes(e.value),
                },
            ],
          };
          req.response
            ..statusCode = 200
            ..headers.contentType = ContentType.json
            ..write(jsonEncode(manifest));
          await req.response.close();
          return;
        }

        const prefix = '/mobile-bundle/';
        if (path.startsWith(prefix)) {
          if (manifestFileOnDisk.existsSync()) {
            existedDuringFileFetch = true;
          }
          final rel = path.substring(prefix.length);
          final data = payloadByRel[rel];
          if (data != null) {
            req.response.statusCode = 200;
            req.response.add(data);
            await req.response.close();
            return;
          }
        }
        req.response.statusCode = 404;
        await req.response.close();
      });

      final mgr = LocalModelManager(rootDirProvider: () async => tempRoot);
      final events = await mgr
          .syncBundleFromServer(
            serverUrl: 'http://${server.address.address}:${server.port}',
            authToken: 'test-token',
          )
          .toList();

      expect(events.isNotEmpty, isTrue);
      expect(events.last.done, isTrue);
      expect(events.last.error, isNull);
      expect(existedDuringFileFetch, isFalse, reason: 'manifest.json must be written LAST');
      expect(await manifestFileOnDisk.exists(), isTrue);

      // Ensure zero leftover .part files exist anywhere
      final leftoverParts = <String>[];
      await for (final ent in tempRoot.list(recursive: true)) {
        if (ent.path.endsWith('.part')) leftoverParts.add(ent.path);
      }
      expect(leftoverParts, isEmpty);

      final inv = await mgr.scan();
      expect(inv.bundleManifestExists, isTrue);
      expect(inv.bundleIntegrityOk, isTrue);
      expect(inv.hasTokenizer, isTrue);
      expect(inv.senseVoiceReady, isTrue);
      expect(inv.zipVoiceReady, isTrue);
      expect(inv.zipVoiceVocoderPath, endsWith('vocos_24khz.onnx'));
      expect(inv.zipVoiceLexiconPath, endsWith('lexicon.txt'));
      expect(inv.voiceAnchorPaths['march7th'], endsWith('march7th.wav'));
      expect(inv.voiceAnchorPrompts['march7th'], '测试锚点参考文本');

      // Truncate SenseVoice model and plant a fake .gguf.part file -> scan() must detect truncation and ignore .part!
      await File('${tempRoot.path}${Platform.pathSeparator}fake_model.gguf.part')
          .writeAsBytes(List<int>.filled(128, 1));
      await File('${tempRoot.path}${Platform.pathSeparator}temp_model.gguf.tmp')
          .writeAsBytes(List<int>.filled(128, 1));
      await File(inv.senseVoiceModelPath!).writeAsBytes(svModelBytes.sublist(0, 10));

      final invAfterTruncate = await mgr.scan();
      expect(invAfterTruncate.rwkvWeights, isEmpty);
      expect(invAfterTruncate.bundleIntegrityOk, isFalse);
      expect(invAfterTruncate.bundleManifestExists, isFalse);
      expect(invAfterTruncate.senseVoiceReady, isFalse);
    });

    test('deletes .part file and omits manifest.json on SHA-256 mismatch or traversal manifest', () async {
      var serveTraversal = false;
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));

      server.listen((req) async {
        if (req.uri.path == '/mobile-bundle/manifest.json') {
          final manifest = serveTraversal
              ? {
                  'files': [
                    {'path': '../pwned.txt', 'size': 4, 'sha256': ''},
                  ],
                }
              : {
                  'files': [
                    {
                      'path': 'vocab/rwkv_vocab_v20230424.txt',
                      'size': 5,
                      'sha256': '0000000000000000000000000000000000000000000000000000000000000000',
                    },
                  ],
                };
          req.response
            ..statusCode = 200
            ..write(jsonEncode(manifest));
          await req.response.close();
          return;
        }
        req.response
          ..statusCode = 200
          ..add(utf8.encode('hello'));
        await req.response.close();
      });

      final mgr = LocalModelManager(rootDirProvider: () async => tempRoot);
      final url = 'http://${server.address.address}:${server.port}';

      final badShaEvents = await mgr.syncBundleFromServer(serverUrl: url).toList();
      expect(badShaEvents.last.done, isTrue);
      expect(badShaEvents.last.error, contains('SHA-256'));

      final sep = Platform.pathSeparator;
      expect(await File('${bundleRoot.path}${sep}vocab${sep}rwkv_vocab_v20230424.txt').exists(), isFalse);
      expect(await File('${bundleRoot.path}${sep}vocab${sep}rwkv_vocab_v20230424.txt.part').exists(), isFalse);
      expect(await File('${bundleRoot.path}${sep}manifest.json').exists(), isFalse);

      serveTraversal = true;
      final traversalEvents = await mgr.syncBundleFromServer(serverUrl: url).toList();
      expect(traversalEvents.last.done, isTrue);
      expect(traversalEvents.last.error, contains('非法或不安全'));
    });

    test('supports mid-stream sync cancellation and cleans up .part file', () async {
      final chunkSent = Completer<void>();
      final holdStream = Completer<void>();

      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() async {
        if (!holdStream.isCompleted) holdStream.complete();
        await server.close(force: true);
      });

      server.listen((req) async {
        if (req.uri.path == '/mobile-bundle/manifest.json') {
          req.response
            ..statusCode = 200
            ..write(jsonEncode({
              'files': [
                {
                  'path': 'sensevoice_int8/model.int8.onnx',
                  'size': 1024 * 1024,
                  'sha256': 'deadbeef',
                },
              ],
            }));
          await req.response.close();
          return;
        }
        req.response.statusCode = 200;
        req.response.bufferOutput = false;
        req.response.add(List<int>.filled(4096, 7));
        await req.response.flush();
        if (!chunkSent.isCompleted) chunkSent.complete();
        await holdStream.future;
        try {
          await req.response.close();
        } catch (_) {}
      });

      final mgr = LocalModelManager(rootDirProvider: () async => tempRoot);
      final received = <BundleSyncProgress>[];
      final doneCompleter = Completer<void>();
      final sub = mgr
          .syncBundleFromServer(serverUrl: 'http://${server.address.address}:${server.port}')
          .listen(
        received.add,
        onDone: () {
          if (!doneCompleter.isCompleted) doneCompleter.complete();
        },
      );

      await chunkSent.future.timeout(const Duration(seconds: 5));
      mgr.cancelActiveSync();
      await doneCompleter.future.timeout(const Duration(seconds: 5));
      await sub.cancel();

      expect(received.last.cancelled, isTrue);
      final sep = Platform.pathSeparator;
      expect(await File('${bundleRoot.path}${sep}sensevoice_int8${sep}model.int8.onnx').exists(), isFalse);
      expect(await File('${bundleRoot.path}${sep}sensevoice_int8${sep}model.int8.onnx.part').exists(), isFalse);
    });
  });
}
