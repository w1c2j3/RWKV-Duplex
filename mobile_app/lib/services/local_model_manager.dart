import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';
import 'package:rwkv_mobile_flutter/types.dart';

import 'cloud_engine.dart';

class LocalRwkvWeight {
  const LocalRwkvWeight({
    required this.name,
    required this.path,
    required this.backend,
    required this.sizeBytes,
  });

  final String name;
  final String path;
  final Backend backend;
  final int sizeBytes;

  String get sizeLabel {
    final mb = sizeBytes / (1024 * 1024);
    if (mb >= 1024) return '${(mb / 1024).toStringAsFixed(2)} GB';
    return '${mb.toStringAsFixed(1)} MB';
  }

  String get backendBadge => switch (backend) {
        Backend.qnn => 'QNN HTP NPU',
        Backend.llamacpp => 'llama.cpp',
        Backend.webRwkv => 'WebGPU',
        _ => backend.asArgument,
      };
}

class LocalModelInventory {
  const LocalModelInventory({
    required this.rootDir,
    this.rwkvWeights = const <LocalRwkvWeight>[],
    this.tokenizerPath,
    this.bundleManifestExists = false,
    this.bundleIntegrityOk = true,
    this.projectorsReady = false,
    this.senseVoiceReady = false,
    this.senseVoiceModelPath,
    this.senseVoiceTokensPath,
    this.zipVoiceReady = false,
    this.zipVoiceEncoderPath,
    this.zipVoiceDecoderPath,
    this.zipVoiceVocoderPath,
    this.zipVoiceTokensPath,
    this.zipVoiceLexiconPath,
    this.voiceAnchorPaths = const <String, String>{},
    this.voiceAnchorPrompts = const <String, String>{},
    this.qnnLibPaths = const <String, String>{},
    this.sparkWav2VecPath,
    this.sparkTokenizerPath,
    this.sparkDetokenizerPath,
  });

  final String rootDir;
  final List<LocalRwkvWeight> rwkvWeights;
  final String? tokenizerPath;
  final bool bundleManifestExists;
  final bool bundleIntegrityOk;
  final bool projectorsReady;

  final bool senseVoiceReady;
  final String? senseVoiceModelPath;
  final String? senseVoiceTokensPath;

  final bool zipVoiceReady;
  final String? zipVoiceEncoderPath;
  final String? zipVoiceDecoderPath;
  final String? zipVoiceVocoderPath;
  final String? zipVoiceTokensPath;
  final String? zipVoiceLexiconPath;

  final Map<String, String> voiceAnchorPaths;
  final Map<String, String> voiceAnchorPrompts;
  final Map<String, String> qnnLibPaths;

  final String? sparkWav2VecPath;
  final String? sparkTokenizerPath;
  final String? sparkDetokenizerPath;

  bool get hasRwkvWeight => rwkvWeights.isNotEmpty;
  bool get hasTokenizer => tokenizerPath != null && tokenizerPath!.isNotEmpty;
  bool get hasSparkTts =>
      sparkWav2VecPath != null && sparkTokenizerPath != null && sparkDetokenizerPath != null;

  LocalRwkvWeight? pickPreferredWeight({String? preferredPath}) {
    if (rwkvWeights.isEmpty) return null;
    if (preferredPath != null && preferredPath.isNotEmpty) {
      for (final w in rwkvWeights) {
        if (w.path == preferredPath) return w;
      }
    }
    // Prefer QNN HTP NPU on Snapdragon flagships (OnePlus 15 SM8850), otherwise llama.cpp GGUF
    for (final w in rwkvWeights) {
      if (w.backend == Backend.qnn) return w;
    }
    return rwkvWeights.first;
  }

  LocalRwkvWeight? pickGgufFallback({String? excludePath}) {
    for (final w in rwkvWeights) {
      if (w.backend == Backend.llamacpp && w.path != excludePath) {
        return w;
      }
    }
    return null;
  }
}

class BundleSyncProgress {
  const BundleSyncProgress({
    required this.currentFile,
    required this.completedFiles,
    required this.totalFiles,
    required this.downloadedBytes,
    required this.totalBytes,
    this.done = false,
    this.cancelled = false,
    this.error,
  });

  final String currentFile;
  final int completedFiles;
  final int totalFiles;
  final int downloadedBytes;
  final int totalBytes;
  final bool done;
  final bool cancelled;
  final String? error;

  double get fraction => totalBytes > 0 ? (downloadedBytes / totalBytes).clamp(0.0, 1.0) : 0.0;
}

class _SingleDigestSink implements Sink<Digest> {
  Digest? value;

  @override
  void add(Digest data) {
    value = data;
  }

  @override
  void close() {}
}

/// Manages local on-device model discovery (`rwkv_models/`) and atomic LAN sync of `/mobile-bundle/`.
class LocalModelManager {
  LocalModelManager({
    this.rootDirProvider,
    http.Client Function()? httpClientFactory,
    this.chunkIdleTimeout = const Duration(seconds: 20),
  }) : _httpClientFactory = httpClientFactory ?? http.Client.new;

  final Future<Directory> Function()? rootDirProvider;
  final http.Client Function() _httpClientFactory;
  final Duration chunkIdleTimeout;

  http.Client? _activeSyncClient;
  bool _cancelSyncRequested = false;

  /// Requests immediate cancellation of any active `syncBundleFromServer` stream.
  void cancelActiveSync() {
    _cancelSyncRequested = true;
    try {
      _activeSyncClient?.close();
    } catch (_) {}
    _activeSyncClient = null;
  }

  Future<Directory> getModelsRootDir() async {
    if (rootDirProvider != null) {
      final dir = await rootDirProvider!();
      if (!await dir.exists()) {
        await dir.create(recursive: true);
      }
      return dir;
    }
    Directory base;
    if (Platform.isAndroid) {
      base = (await getExternalStorageDirectory()) ?? await getApplicationDocumentsDirectory();
    } else {
      base = await getApplicationDocumentsDirectory();
    }
    final dir = Directory('${base.path}${Platform.pathSeparator}rwkv_models');
    if (!await dir.exists()) {
      await dir.create(recursive: true);
    }
    return dir;
  }

  /// Strictly validates a manifest `relPath` against traversal, reserved names,
  /// and symlink escapes outside [bundleRoot]. Returns resolved target [File] or `null` if invalid.
  static File? resolveSafeBundleTarget(String rawRelPath, Directory bundleRoot) {
    if (rawRelPath.isEmpty ||
        rawRelPath.contains('\\') ||
        rawRelPath.contains('\x00') ||
        rawRelPath.startsWith('/') ||
        rawRelPath.endsWith('/')) {
      return null;
    }

    final segments = rawRelPath.split('/');
    if (segments.isEmpty) return null;
    for (final seg in segments) {
      final lowerSeg = seg.toLowerCase();
      if (seg.isEmpty ||
          seg == '.' ||
          seg == '..' ||
          seg.contains(':') ||
          lowerSeg.endsWith('.part') ||
          lowerSeg.endsWith('.tmp')) {
        return null;
      }
    }
    if (segments.last.toLowerCase() == 'manifest.json') {
      return null;
    }

    String canonicalRoot;
    try {
      canonicalRoot = bundleRoot.existsSync()
          ? bundleRoot.resolveSymbolicLinksSync()
          : Uri.directory(bundleRoot.absolute.path).toFilePath();
    } catch (_) {
      return null;
    }
    final sep = Platform.pathSeparator;
    if (canonicalRoot.endsWith(sep) && canonicalRoot.length > 1) {
      canonicalRoot = canonicalRoot.substring(0, canonicalRoot.length - 1);
    }

    // Walk intermediate components so an existing symlink inside bundleRoot cannot escape outside
    var currentPath = canonicalRoot;
    for (var i = 0; i < segments.length; i++) {
      currentPath = '$currentPath$sep${segments[i]}';
      final entityType = FileSystemEntity.typeSync(currentPath, followLinks: false);
      if (entityType == FileSystemEntityType.link) {
        return null;
      }
      if (i < segments.length - 1 && entityType == FileSystemEntityType.directory) {
        try {
          final resolvedDir = Directory(currentPath).resolveSymbolicLinksSync();
          if (resolvedDir != canonicalRoot && !resolvedDir.startsWith('$canonicalRoot$sep')) {
            return null;
          }
        } catch (_) {
          return null;
        }
      }
    }

    final normalizedTarget = Uri.file(currentPath).toFilePath();
    if (!normalizedTarget.startsWith('$canonicalRoot$sep')) {
      return null;
    }
    return File(normalizedTarget);
  }

  Future<LocalModelInventory> scan() async {
    Directory root;
    try {
      root = await getModelsRootDir();
    } catch (_) {
      return const LocalModelInventory(rootDir: '');
    }

    final sep = Platform.pathSeparator;
    final bundleDir = Directory('${root.path}${sep}mobile_bundle');
    final manifestFile = File('${bundleDir.path}${sep}manifest.json');
    final manifestExists = await manifestFile.exists();
    final expectedBundleSizes = <String, int>{};
    var bundleIntegrityOk = true;

    if (manifestExists) {
      try {
        final rawManifest = jsonDecode(await manifestFile.readAsString());
        if (rawManifest is Map<String, dynamic>) {
          final files = rawManifest['files'];
          if (files is List) {
            for (final item in files.whereType<Map<String, dynamic>>()) {
              final rel = item['path'] as String? ?? '';
              final sz = ((item['size'] ?? item['bytes']) as num?)?.toInt() ?? -1;
              final safeTarget = resolveSafeBundleTarget(rel, bundleDir);
              if (safeTarget == null) {
                bundleIntegrityOk = false;
                continue;
              }
              if (sz >= 0) {
                expectedBundleSizes[safeTarget.path] = sz;
                if (!await safeTarget.exists() || await safeTarget.length() != sz) {
                  bundleIntegrityOk = false;
                }
              }
            }
          } else {
            bundleIntegrityOk = false;
          }
        } else {
          bundleIntegrityOk = false;
        }
      } catch (_) {
        bundleIntegrityOk = false;
      }
    }

    bool isFileValid(String path, int actualBytes) {
      if (actualBytes <= 0) return false;
      final expected = expectedBundleSizes[path];
      if (expected != null && actualBytes != expected) {
        return false;
      }
      return true;
    }

    final weights = <LocalRwkvWeight>[];
    String? tokenizerPath;
    String? sparkWav2Vec;
    String? sparkTok;
    String? sparkDetok;
    final anchors = <String, String>{};
    final anchorPrompts = <String, String>{};
    final qnnLibs = <String, String>{};

    final seenPaths = <String>{};
    await for (final entity in root.list(recursive: true, followLinks: false)) {
      if (entity is! File) continue;
      final path = entity.path;
      if (!seenPaths.add(path)) continue;
      final name = path.split(sep).last;
      final lowerName = name.toLowerCase();

      // Always ignore partial/temp download artifacts
      if (lowerName.endsWith('.part') || lowerName.endsWith('.tmp')) {
        continue;
      }

      int sizeBytes;
      try {
        sizeBytes = await entity.length();
      } catch (_) {
        continue;
      }
      if (!isFileValid(path, sizeBytes)) {
        continue;
      }

      final lower = path.toLowerCase();
      if (lowerName.startsWith('libqnn') && lowerName.endsWith('.so')) {
        qnnLibs[name] = path;
        continue;
      }

      if (lowerName.endsWith('.gguf')) {
        weights.add(LocalRwkvWeight(
          name: name,
          path: path,
          backend: Backend.llamacpp,
          sizeBytes: sizeBytes,
        ));
      } else if ((lowerName.contains('rwkv') || lowerName.contains('puff')) &&
          (lowerName.endsWith('.so') || lowerName.endsWith('.bin'))) {
        weights.add(LocalRwkvWeight(
          name: name,
          path: path,
          backend: Backend.qnn,
          sizeBytes: sizeBytes,
        ));
      } else if (lowerName.contains('rwkv_vocab') && lowerName.endsWith('.txt')) {
        tokenizerPath = path;
      } else if (lowerName.contains('wav2vec2') && lowerName.endsWith('.onnx')) {
        sparkWav2Vec = path;
      } else if (lowerName.contains('bicodec') &&
          lowerName.contains('tokenizer') &&
          !lowerName.contains('detokenizer') &&
          lowerName.endsWith('.onnx')) {
        sparkTok = path;
      } else if (lowerName.contains('bicodec') &&
          lowerName.contains('detokenizer') &&
          lowerName.endsWith('.onnx')) {
        sparkDetok = path;
      } else if (lower.contains('voices_anime8') && lowerName.endsWith('.wav')) {
        final voiceId = lowerName.substring(0, lowerName.length - 4);
        anchors[voiceId] = path;
      }
    }

    Future<String?> validBundleFile(List<String> relCandidates) async {
      for (final rel in relCandidates) {
        final f = resolveSafeBundleTarget(rel, bundleDir);
        if (f == null || !await f.exists()) continue;
        final len = await f.length();
        if (isFileValid(f.path, len)) {
          return f.path;
        }
      }
      return null;
    }

    final voicesJsonPath = await validBundleFile(const ['voices_anime8/voices.json']);
    if (voicesJsonPath != null) {
      try {
        final parsed = jsonDecode(await File(voicesJsonPath).readAsString());
        if (parsed is Map<String, dynamic>) {
          final list = parsed['voices'];
          if (list is List) {
            for (final v in list.whereType<Map<String, dynamic>>()) {
              final id = (v['id'] as String? ?? '').trim().toLowerCase();
              final prompt = (v['prompt_text'] as String? ?? '').trim();
              if (id.isNotEmpty && prompt.isNotEmpty) {
                anchorPrompts[id] = prompt;
              }
            }
          }
        }
      } catch (_) {}
    }

    final contentProj = await validBundleFile(const ['projectors/content_proj.onnx']);
    final ctrlIn = await validBundleFile(const ['projectors/ctrl_input.onnx']);
    final ctrlHead = await validBundleFile(const ['projectors/ctrl_head.onnx']);

    final svModelPath = await validBundleFile(const [
      'sensevoice_int8/model.int8.onnx',
      'sensevoice_int8/model.onnx',
    ]);
    final svTokensPath = await validBundleFile(const ['sensevoice_int8/tokens.txt']);

    final zipEncoderPath = await validBundleFile(const [
      'zipvoice_int8/encoder.int8.onnx',
      'zipvoice_int8/encoder.onnx',
    ]);
    final zipDecoderPath = await validBundleFile(const [
      'zipvoice_int8/decoder.int8.onnx',
      'zipvoice_int8/decoder.onnx',
    ]);
    final zipVocoderPath = await validBundleFile(const [
      'zipvoice_int8/vocos_24khz.onnx',
      'zipvoice_int8/vocoder.onnx',
    ]);
    final zipTokensPath = await validBundleFile(const ['zipvoice_int8/tokens.txt']);
    final zipLexiconPath = await validBundleFile(const ['zipvoice_int8/lexicon.txt']);

    weights.sort((a, b) => a.name.compareTo(b.name));

    return LocalModelInventory(
      rootDir: root.path,
      rwkvWeights: weights,
      tokenizerPath: tokenizerPath,
      bundleManifestExists: manifestExists && bundleIntegrityOk,
      bundleIntegrityOk: bundleIntegrityOk,
      projectorsReady: contentProj != null && ctrlIn != null && ctrlHead != null,
      senseVoiceReady: svModelPath != null && svTokensPath != null,
      senseVoiceModelPath: svModelPath,
      senseVoiceTokensPath: svTokensPath,
      zipVoiceReady: zipEncoderPath != null &&
          zipDecoderPath != null &&
          zipVocoderPath != null &&
          zipTokensPath != null,
      zipVoiceEncoderPath: zipEncoderPath,
      zipVoiceDecoderPath: zipDecoderPath,
      zipVoiceVocoderPath: zipVocoderPath,
      zipVoiceTokensPath: zipTokensPath,
      zipVoiceLexiconPath: zipLexiconPath,
      voiceAnchorPaths: anchors,
      voiceAnchorPrompts: anchorPrompts,
      qnnLibPaths: qnnLibs,
      sparkWav2VecPath: sparkWav2Vec,
      sparkTokenizerPath: sparkTok,
      sparkDetokenizerPath: sparkDetok,
    );
  }

  /// Atomically downloads & single-pass SHA-256 verifies all files listed in `<serverUrl>/mobile-bundle/manifest.json`.
  Stream<BundleSyncProgress> syncBundleFromServer({
    required String serverUrl,
    String authToken = '',
  }) async* {
    _cancelSyncRequested = false;
    final root = await getModelsRootDir();
    final sep = Platform.pathSeparator;
    final bundleRoot = Directory('${root.path}${sep}mobile_bundle');
    if (!await bundleRoot.exists()) {
      await bundleRoot.create(recursive: true);
    }

    final base = CloudDuplexEngine.normalizeHttpBase(serverUrl);
    final headers = <String, String>{};
    if (authToken.trim().isNotEmpty) {
      headers['Authorization'] = 'Bearer ${authToken.trim()}';
    }

    final manifestUri = base.replace(path: '${base.path}/mobile-bundle/manifest.json');
    final client = _httpClientFactory();
    _activeSyncClient = client;

    try {
      final resp = await client.get(manifestUri, headers: headers).timeout(chunkIdleTimeout);
      if (resp.statusCode != 200) {
        yield BundleSyncProgress(
          currentFile: 'manifest.json',
          completedFiles: 0,
          totalFiles: 0,
          downloadedBytes: 0,
          totalBytes: 0,
          done: true,
          error: '拉取 manifest.json 失败 (HTTP ${resp.statusCode})，请确认服务端已运行 export_mobile_bundle.py',
        );
        return;
      }

      final manifestJson = jsonDecode(resp.body) as Map<String, dynamic>;
      final files = (manifestJson['files'] as List<dynamic>? ?? const [])
          .whereType<Map<String, dynamic>>()
          .toList(growable: false);

      // Strictly validate every manifest path upfront before writing anything to disk
      final validatedEntries = <({
        String relPath,
        File target,
        String expectedSha,
        int expectedSize,
      })>[];

      for (final entry in files) {
        final rawRelPath = entry['path'] as String? ?? '';
        final safeTarget = resolveSafeBundleTarget(rawRelPath, bundleRoot);
        if (safeTarget == null) {
          yield BundleSyncProgress(
            currentFile: rawRelPath,
            completedFiles: 0,
            totalFiles: files.length,
            downloadedBytes: 0,
            totalBytes: 0,
            done: true,
            error: 'manifest.json 包含非法或不安全的文件路径：$rawRelPath',
          );
          return;
        }
        final expectedSha = (entry['sha256'] as String? ?? '').trim().toLowerCase();
        final expectedSize = ((entry['size'] ?? entry['bytes']) as num?)?.toInt() ?? 0;
        if (expectedSize < 0) {
          yield BundleSyncProgress(
            currentFile: rawRelPath,
            completedFiles: 0,
            totalFiles: files.length,
            downloadedBytes: 0,
            totalBytes: 0,
            done: true,
            error: 'manifest.json 文件大小无效：$rawRelPath ($expectedSize)',
          );
          return;
        }
        validatedEntries.add((
          relPath: rawRelPath,
          target: safeTarget,
          expectedSha: expectedSha,
          expectedSize: expectedSize,
        ));
      }

      final totalBytes = validatedEntries.fold<int>(0, (sum, e) => sum + e.expectedSize);
      var downloadedBytes = 0;
      var completedFiles = 0;

      for (final item in validatedEntries) {
        if (_cancelSyncRequested) {
          yield BundleSyncProgress(
            currentFile: '已取消同步',
            completedFiles: completedFiles,
            totalFiles: validatedEntries.length,
            downloadedBytes: downloadedBytes,
            totalBytes: totalBytes,
            done: true,
            cancelled: true,
            error: '已取消离线包同步',
          );
          return;
        }

        final relPath = item.relPath;
        final target = item.target;
        final expectedSha = item.expectedSha;
        final expectedSize = item.expectedSize;

        await target.parent.create(recursive: true);

        // Skip if already present with matching byte length & SHA-256
        if (await target.exists()) {
          final existingLen = await target.length();
          if (expectedSize > 0 && existingLen == expectedSize) {
            final existingSha = expectedSha.isEmpty ? '' : await _sha256File(target);
            if (expectedSha.isEmpty || existingSha == expectedSha) {
              downloadedBytes += existingLen;
              completedFiles++;
              yield BundleSyncProgress(
                currentFile: '$relPath (已校验)',
                completedFiles: completedFiles,
                totalFiles: validatedEntries.length,
                downloadedBytes: downloadedBytes,
                totalBytes: totalBytes,
              );
              continue;
            }
          }
        }

        yield BundleSyncProgress(
          currentFile: relPath,
          completedFiles: completedFiles,
          totalFiles: validatedEntries.length,
          downloadedBytes: downloadedBytes,
          totalBytes: totalBytes,
        );

        final encodedSegments = [
          ...base.path.split('/').where((s) => s.isNotEmpty),
          'mobile-bundle',
          ...relPath.split('/'),
        ];
        final fileUri = base.replace(pathSegments: encodedSegments);
        final req = http.Request('GET', fileUri)..headers.addAll(headers);
        final streamed = await client.send(req).timeout(chunkIdleTimeout);
        if (streamed.statusCode != 200) {
          yield BundleSyncProgress(
            currentFile: relPath,
            completedFiles: completedFiles,
            totalFiles: validatedEntries.length,
            downloadedBytes: downloadedBytes,
            totalBytes: totalBytes,
            done: true,
            error: '下载 $relPath 失败 (HTTP ${streamed.statusCode})',
          );
          return;
        }

        final partFile = File('${target.path}.part');
        IOSink? sink;
        var renamed = false;
        var fileBytes = 0;

        try {
          if (await partFile.exists()) {
            await partFile.delete();
          }
          sink = partFile.openWrite();
          final digestSink = _SingleDigestSink();
          final hasher = sha256.startChunkedConversion(digestSink);
          var lastEmit = DateTime.now();

          await for (final chunk in streamed.stream.timeout(chunkIdleTimeout)) {
            if (_cancelSyncRequested) {
              throw const _SyncCancelledException();
            }
            sink.add(chunk);
            hasher.add(chunk);
            fileBytes += chunk.length;
            downloadedBytes += chunk.length;
            final now = DateTime.now();
            if (now.difference(lastEmit).inMilliseconds >= 120) {
              lastEmit = now;
              yield BundleSyncProgress(
                currentFile: relPath,
                completedFiles: completedFiles,
                totalFiles: validatedEntries.length,
                downloadedBytes: downloadedBytes,
                totalBytes: totalBytes,
              );
            }
          }

          await sink.flush();
          await sink.close();
          sink = null;
          hasher.close();

          if (_cancelSyncRequested) {
            throw const _SyncCancelledException();
          }

          if (expectedSize > 0 && fileBytes != expectedSize) {
            yield BundleSyncProgress(
              currentFile: relPath,
              completedFiles: completedFiles,
              totalFiles: validatedEntries.length,
              downloadedBytes: downloadedBytes - fileBytes,
              totalBytes: totalBytes,
              done: true,
              error: '$relPath 字节大小不匹配 (期望 $expectedSize，实际 $fileBytes)',
            );
            return;
          }

          final actualSha = (digestSink.value?.toString() ?? '').toLowerCase();
          if (expectedSha.isNotEmpty && actualSha != expectedSha) {
            yield BundleSyncProgress(
              currentFile: relPath,
              completedFiles: completedFiles,
              totalFiles: validatedEntries.length,
              downloadedBytes: downloadedBytes - fileBytes,
              totalBytes: totalBytes,
              done: true,
              error: '$relPath SHA-256 校验失败，已清理临时文件，请重试',
            );
            return;
          }

          await partFile.rename(target.path);
          renamed = true;
        } finally {
          if (sink != null) {
            try {
              await sink.close();
            } catch (_) {}
          }
          if (!renamed) {
            try {
              if (await partFile.exists()) {
                await partFile.delete();
              }
            } catch (_) {}
          }
        }

        completedFiles++;
      }

      // Write manifest.json atomically LAST only after every single file passed verification
      final manifestTarget = File('${bundleRoot.path}${sep}manifest.json');
      final manifestPart = File('${manifestTarget.path}.part');
      await manifestPart.writeAsString(resp.body, flush: true);
      await manifestPart.rename(manifestTarget.path);

      yield BundleSyncProgress(
        currentFile: '全部文件校验完成',
        completedFiles: completedFiles,
        totalFiles: validatedEntries.length,
        downloadedBytes: totalBytes,
        totalBytes: totalBytes,
        done: true,
      );
    } on _SyncCancelledException {
      yield BundleSyncProgress(
        currentFile: '已取消同步',
        completedFiles: 0,
        totalFiles: 0,
        downloadedBytes: 0,
        totalBytes: 0,
        done: true,
        cancelled: true,
        error: '已取消离线包同步',
      );
    } catch (e) {
      if (_cancelSyncRequested) {
        yield const BundleSyncProgress(
          currentFile: '已取消同步',
          completedFiles: 0,
          totalFiles: 0,
          downloadedBytes: 0,
          totalBytes: 0,
          done: true,
          cancelled: true,
          error: '已取消离线包同步',
        );
      } else {
        yield BundleSyncProgress(
          currentFile: '',
          completedFiles: 0,
          totalFiles: 0,
          downloadedBytes: 0,
          totalBytes: 0,
          done: true,
          error: '同步异常：$e',
        );
      }
    } finally {
      if (identical(_activeSyncClient, client)) {
        _activeSyncClient = null;
      }
      client.close();
    }
  }

  Future<String> _sha256File(File file) async {
    final digest = await sha256.bind(file.openRead()).first;
    return digest.toString().toLowerCase();
  }
}

class _SyncCancelledException implements Exception {
  const _SyncCancelledException();
}
