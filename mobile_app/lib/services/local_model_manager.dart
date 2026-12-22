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
    this.projectorsReady = false,
    this.senseVoiceReady = false,
    this.zipVoiceReady = false,
    this.voiceAnchorPaths = const <String, String>{},
    this.sparkWav2VecPath,
    this.sparkTokenizerPath,
    this.sparkDetokenizerPath,
  });

  final String rootDir;
  final List<LocalRwkvWeight> rwkvWeights;
  final String? tokenizerPath;
  final bool bundleManifestExists;
  final bool projectorsReady;
  final bool senseVoiceReady;
  final bool zipVoiceReady;
  final Map<String, String> voiceAnchorPaths;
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
}

class BundleSyncProgress {
  const BundleSyncProgress({
    required this.currentFile,
    required this.completedFiles,
    required this.totalFiles,
    required this.downloadedBytes,
    required this.totalBytes,
    this.done = false,
    this.error,
  });

  final String currentFile;
  final int completedFiles;
  final int totalFiles;
  final int downloadedBytes;
  final int totalBytes;
  final bool done;
  final String? error;

  double get fraction => totalBytes > 0 ? (downloadedBytes / totalBytes).clamp(0.0, 1.0) : 0.0;
}

/// Manages local on-device model discovery (`rwkv_models/`) and 1-tap LAN sync of `/mobile-bundle/`.
class LocalModelManager {
  Future<Directory> getModelsRootDir() async {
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

  Future<LocalModelInventory> scan() async {
    Directory root;
    try {
      root = await getModelsRootDir();
    } catch (_) {
      return const LocalModelInventory(rootDir: '');
    }

    final weights = <LocalRwkvWeight>[];
    String? tokenizerPath;
    String? sparkWav2Vec;
    String? sparkTok;
    String? sparkDetok;
    final anchors = <String, String>{};

    final seenPaths = <String>{};
    await for (final entity in root.list(recursive: true, followLinks: false)) {
      if (entity is! File) continue;
      final path = entity.path;
      if (!seenPaths.add(path)) continue;
      final lower = path.toLowerCase();
      final name = path.split(Platform.pathSeparator).last;
      final lowerName = name.toLowerCase();

      if (lowerName.endsWith('.gguf')) {
        weights.add(LocalRwkvWeight(
          name: name,
          path: path,
          backend: Backend.llamacpp,
          sizeBytes: await entity.length(),
        ));
      } else if ((lowerName.contains('rwkv') || lowerName.contains('puff')) &&
          (lowerName.endsWith('.so') || lowerName.endsWith('.bin'))) {
        // Ignore raw QNN runtime shared libs like libQnnHtp.so
        if (!lowerName.startsWith('libqnn')) {
          weights.add(LocalRwkvWeight(
            name: name,
            path: path,
            backend: Backend.qnn,
            sizeBytes: await entity.length(),
          ));
        }
      } else if (lowerName.contains('rwkv_vocab') && lowerName.endsWith('.txt')) {
        tokenizerPath = path;
      } else if (lowerName.contains('wav2vec2') && lowerName.endsWith('.onnx')) {
        sparkWav2Vec = path;
      } else if (lowerName.contains('bicodec') && lowerName.contains('tokenizer') && lowerName.endsWith('.onnx')) {
        sparkTok = path;
      } else if (lowerName.contains('bicodec') && lowerName.contains('detokenizer') && lowerName.endsWith('.onnx')) {
        sparkDetok = path;
      } else if (lower.contains('voices_anime8') && lowerName.endsWith('.wav')) {
        final voiceId = lowerName.replaceAll('.wav', '');
        anchors[voiceId] = path;
      }
    }

    final sep = Platform.pathSeparator;
    final bundleDir = '${root.path}${sep}mobile_bundle';
    final manifestFile = File('$bundleDir${sep}manifest.json');
    final contentProj = File('$bundleDir${sep}projectors${sep}content_proj.onnx');
    final ctrlIn = File('$bundleDir${sep}projectors${sep}ctrl_input.onnx');
    final ctrlHead = File('$bundleDir${sep}projectors${sep}ctrl_head.onnx');
    final svModel = File('$bundleDir${sep}sensevoice_int8${sep}model.int8.onnx');
    final zipModel = File('$bundleDir${sep}zipvoice_int8${sep}decoder.int8.onnx');

    weights.sort((a, b) => a.name.compareTo(b.name));

    return LocalModelInventory(
      rootDir: root.path,
      rwkvWeights: weights,
      tokenizerPath: tokenizerPath,
      bundleManifestExists: await manifestFile.exists(),
      projectorsReady: await contentProj.exists() && await ctrlIn.exists() && await ctrlHead.exists(),
      senseVoiceReady: await svModel.exists(),
      zipVoiceReady: await zipModel.exists(),
      voiceAnchorPaths: anchors,
      sparkWav2VecPath: sparkWav2Vec,
      sparkTokenizerPath: sparkTok,
      sparkDetokenizerPath: sparkDetok,
    );
  }

  /// Downloads & SHA-256 verifies all files listed in `<serverUrl>/mobile-bundle/manifest.json`.
  Stream<BundleSyncProgress> syncBundleFromServer({
    required String serverUrl,
    String authToken = '',
  }) async* {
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
    final client = http.Client();
    try {
      final resp = await client.get(manifestUri, headers: headers).timeout(const Duration(seconds: 10));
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
      final totalBytes = files.fold<int>(
        0,
        (sum, f) => sum + (((f['size'] ?? f['bytes']) as num?)?.toInt() ?? 0),
      );

      final manifestLocal = File('${bundleRoot.path}${sep}manifest.json');
      await manifestLocal.writeAsString(resp.body);

      var downloadedBytes = 0;
      var completedFiles = 0;

      for (final entry in files) {
        final relPath = (entry['path'] as String? ?? '').replaceAll('\\', '/');
        if (relPath.isEmpty || relPath.contains('..')) continue;
        final expectedSha = (entry['sha256'] as String? ?? '').toLowerCase();
        final expectedSize = ((entry['size'] ?? entry['bytes']) as num?)?.toInt() ?? 0;

        final target = File('${bundleRoot.path}$sep${relPath.replaceAll('/', sep)}');
        await target.parent.create(recursive: true);

        // Skip if already present with matching size & SHA-256
        if (await target.exists() && await target.length() == expectedSize) {
          final existingSha = await _sha256File(target);
          if (expectedSha.isEmpty || existingSha == expectedSha) {
            downloadedBytes += expectedSize;
            completedFiles++;
            yield BundleSyncProgress(
              currentFile: '$relPath (已校验)',
              completedFiles: completedFiles,
              totalFiles: files.length,
              downloadedBytes: downloadedBytes,
              totalBytes: totalBytes,
            );
            continue;
          }
        }

        yield BundleSyncProgress(
          currentFile: relPath,
          completedFiles: completedFiles,
          totalFiles: files.length,
          downloadedBytes: downloadedBytes,
          totalBytes: totalBytes,
        );

        final fileUri = base.replace(path: '${base.path}/mobile-bundle/$relPath');
        final req = http.Request('GET', fileUri)..headers.addAll(headers);
        final streamed = await client.send(req).timeout(const Duration(seconds: 30));
        if (streamed.statusCode != 200) {
          yield BundleSyncProgress(
            currentFile: relPath,
            completedFiles: completedFiles,
            totalFiles: files.length,
            downloadedBytes: downloadedBytes,
            totalBytes: totalBytes,
            done: true,
            error: '下载 $relPath 失败 (HTTP ${streamed.statusCode})',
          );
          return;
        }

        final sink = target.openWrite();
        var fileBytes = 0;
        var lastEmit = DateTime.now();
        await for (final chunk in streamed.stream) {
          sink.add(chunk);
          fileBytes += chunk.length;
          downloadedBytes += chunk.length;
          final now = DateTime.now();
          if (now.difference(lastEmit).inMilliseconds >= 120) {
            lastEmit = now;
            yield BundleSyncProgress(
              currentFile: relPath,
              completedFiles: completedFiles,
              totalFiles: files.length,
              downloadedBytes: downloadedBytes,
              totalBytes: totalBytes,
            );
          }
        }
        await sink.flush();
        await sink.close();

        if (expectedSha.isNotEmpty) {
          final actualSha = await _sha256File(target);
          if (actualSha != expectedSha) {
            await target.delete();
            yield BundleSyncProgress(
              currentFile: relPath,
              completedFiles: completedFiles,
              totalFiles: files.length,
              downloadedBytes: downloadedBytes - fileBytes,
              totalBytes: totalBytes,
              done: true,
              error: '$relPath SHA-256 校验失败，请重试',
            );
            return;
          }
        }
        completedFiles++;
      }

      yield BundleSyncProgress(
        currentFile: '全部文件校验完成',
        completedFiles: completedFiles,
        totalFiles: files.length,
        downloadedBytes: totalBytes,
        totalBytes: totalBytes,
        done: true,
      );
    } catch (e) {
      yield BundleSyncProgress(
        currentFile: '',
        completedFiles: 0,
        totalFiles: 0,
        downloadedBytes: 0,
        totalBytes: 0,
        done: true,
        error: '同步异常：$e',
      );
    } finally {
      client.close();
    }
  }

  Future<String> _sha256File(File file) async {
    final digest = await sha256.bind(file.openRead()).first;
    return digest.toString().toLowerCase();
  }
}
