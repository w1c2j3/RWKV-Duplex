import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:web_socket_channel/io.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import '../models/duplex_models.dart';
import 'duplex_engine.dart';

/// Cloud / LAN Full-Duplex WebSocket Engine connecting to `scripts/run_v4_web.py`.
class CloudDuplexEngine implements DuplexEngine {
  CloudDuplexEngine({
    required this.serverUrl,
    this.authToken = '',
    this.initialVoice = 'march7th',
  });

  static const int pcmFrameBytes = 2560; // 80 ms @ 16 kHz mono PCM16

  String serverUrl;
  String authToken;
  String initialVoice;

  final StreamController<DuplexEvent> _events = StreamController<DuplexEvent>.broadcast();
  final List<int> _pcmAccum = <int>[];

  WebSocketChannel? _channel;
  StreamSubscription<dynamic>? _sub;
  bool _connected = false;
  bool _disposed = false;
  int _connectEpoch = 0;

  @override
  DuplexMode get mode => DuplexMode.cloud;

  @override
  bool get isConnected => _connected && !_disposed;

  @override
  Stream<DuplexEvent> get events => _events.stream;

  void _emit(DuplexEvent event) {
    if (!_disposed && !_events.isClosed) {
      _events.add(event);
    }
  }

  static Uri normalizeHttpBase(String rawUrl) {
    var trimmed = rawUrl.trim();
    if (trimmed.isEmpty) trimmed = 'http://192.168.1.100:8765';
    if (!trimmed.contains('://')) {
      trimmed = 'http://$trimmed';
    }
    if (trimmed.startsWith('ws://')) {
      trimmed = 'http://${trimmed.substring(5)}';
    } else if (trimmed.startsWith('wss://')) {
      trimmed = 'https://${trimmed.substring(6)}';
    }
    final uri = Uri.parse(trimmed);
    final cleanPath = uri.path.endsWith('/') && uri.path.length > 1
        ? uri.path.substring(0, uri.path.length - 1)
        : (uri.path == '/' ? '' : uri.path);
    return uri.replace(path: cleanPath, query: null, fragment: null);
  }

  /// Builds the `/ws` URI. On native IO (`connect()`), [includeQueryToken] defaults to `false`
  /// so Bearer tokens are sent exclusively via the `Authorization` header instead of URI query logs.
  static Uri buildWebSocketUri(
    String rawUrl, {
    String authToken = '',
    bool includeQueryToken = false,
  }) {
    final base = normalizeHttpBase(rawUrl);
    final scheme = base.scheme == 'https' ? 'wss' : 'ws';
    final wsPath = base.path.endsWith('/ws') ? base.path : '${base.path}/ws';
    final queryParams = <String, String>{};
    if (includeQueryToken && authToken.trim().isNotEmpty) {
      queryParams['token'] = authToken.trim();
    }
    return base.replace(
      scheme: scheme,
      path: wsPath,
      queryParameters: queryParams.isEmpty ? null : queryParams,
    );
  }

  static String formatCloseReason(int? closeCode, String? closeReason) {
    final trimmed = (closeReason ?? '').trim();
    if (closeCode == 1013) {
      final detail = trimmed.isNotEmpty ? trimmed : '已有其他活跃通话连接，请先挂断其他页面或客户端';
      return '服务端占线 (1013)：$detail';
    }
    if (trimmed.isNotEmpty) return trimmed;
    if (closeCode != null && closeCode != 1000 && closeCode != 1005) {
      return '服务端连接已关闭 ($closeCode)';
    }
    return '服务端已断开';
  }

  static Future<ServerProbeResult> probeServer(
    String rawUrl, {
    String authToken = '',
    Duration timeout = const Duration(seconds: 4),
  }) async {
    final sw = Stopwatch()..start();
    try {
      final base = normalizeHttpBase(rawUrl);
      final uri = base.replace(path: '${base.path}/api/info');
      final headers = <String, String>{};
      if (authToken.trim().isNotEmpty) {
        headers['Authorization'] = 'Bearer ${authToken.trim()}';
      }
      final resp = await http.get(uri, headers: headers).timeout(timeout);
      sw.stop();
      if (resp.statusCode == 401) {
        return ServerProbeResult(
          ok: false,
          authRequired: true,
          latencyMs: sw.elapsedMilliseconds,
          message: '鉴权失败 (401)：请填写正确的访问 Token',
        );
      }
      if (resp.statusCode != 200) {
        return ServerProbeResult(
          ok: false,
          latencyMs: sw.elapsedMilliseconds,
          message: '服务端返回 HTTP ${resp.statusCode}',
        );
      }
      final data = jsonDecode(resp.body) as Map<String, dynamic>;
      final voices = data['voices'] as List<dynamic>? ?? const [];
      return ServerProbeResult(
        ok: data['ok'] == true,
        protocol: data['protocol'] as String? ?? 'rwkv-duplex-v4',
        modelName: data['model_name'] as String? ?? 'RWKV-7',
        quantized: data['quantized'] == true,
        vramUsedMib: (data['vram_used_mib'] as num?)?.toDouble() ?? 0.0,
        ttsBackend: data['tts_backend'] as String? ?? 'qwen',
        ttsSize: data['tts_size'] as String? ?? '0.6B',
        ttsChunkSize: (data['tts_chunk_size'] as num?)?.toInt() ?? 4,
        busy: data['busy'] == true,
        authRequired: data['auth_required'] == true,
        voiceCount: voices.length,
        latencyMs: sw.elapsedMilliseconds,
        message: '连接成功 (${sw.elapsedMilliseconds} ms)',
      );
    } catch (e) {
      sw.stop();
      return ServerProbeResult(
        ok: false,
        latencyMs: sw.elapsedMilliseconds,
        message: '无法连接服务端：$e',
      );
    }
  }

  @override
  Future<void> connect() async {
    if (_disposed) {
      throw StateError('CloudDuplexEngine has been disposed');
    }
    if (_connected) return;

    final myEpoch = ++_connectEpoch;
    _pcmAccum.clear();

    final wsUri = buildWebSocketUri(
      serverUrl,
      authToken: authToken,
      includeQueryToken: false,
    );
    final headers = <String, dynamic>{};
    if (authToken.trim().isNotEmpty) {
      headers['Authorization'] = 'Bearer ${authToken.trim()}';
    }
    _emit(EngineNoticeEvent('正在连接云端全双工服务端：${wsUri.host}:${wsUri.port}…'));

    final ch = IOWebSocketChannel.connect(
      wsUri,
      headers: headers,
      pingInterval: const Duration(seconds: 15),
      connectTimeout: const Duration(seconds: 6),
    );

    try {
      await ch.ready;
    } catch (_) {
      try {
        await ch.sink.close();
      } catch (_) {}
      rethrow;
    }

    if (_disposed || myEpoch != _connectEpoch) {
      try {
        await ch.sink.close();
      } catch (_) {}
      return;
    }

    _channel = ch;
    _connected = true;

    _sub = ch.stream.listen(
      _onMessage,
      onError: (Object err) {
        _emit(EngineNoticeEvent('WebSocket 连接异常：$err', isError: true));
        _handleClose('连接中断');
      },
      onDone: () {
        final reason = formatCloseReason(ch.closeCode, ch.closeReason);
        _handleClose(reason);
      },
    );
  }

  void _handleClose(String reason) {
    final wasConnected = _connected;
    _connected = false;
    _pcmAccum.clear();
    _sub = null;
    _channel = null;
    if (wasConnected) {
      _emit(EngineDisconnectedEvent(reason: reason));
    }
  }

  @override
  Future<void> disconnect() async {
    _connectEpoch++;
    final wasConnected = _connected || _channel != null;
    _connected = false;
    _pcmAccum.clear();
    await _sub?.cancel();
    _sub = null;
    try {
      await _channel?.sink.close();
    } catch (_) {}
    _channel = null;
    if (wasConnected) {
      _emit(const EngineDisconnectedEvent(reason: '已挂断'));
    }
  }

  void _sendJson(Map<String, dynamic> payload) {
    if (_disposed || !_connected || _channel == null) return;
    try {
      _channel!.sink.add(jsonEncode(payload));
    } catch (_) {}
  }

  /// Frames arbitrary-sized PCM16 chunks into exact 2560-byte (80ms @ 16kHz) WebSocket binary frames.
  List<Uint8List> frameMicPcmChunks(Uint8List pcm16k) {
    if (pcm16k.isEmpty) return const <Uint8List>[];
    if (_pcmAccum.isEmpty && pcm16k.length == pcmFrameBytes) {
      return <Uint8List>[pcm16k];
    }
    _pcmAccum.addAll(pcm16k);
    if (_pcmAccum.length < pcmFrameBytes) {
      return const <Uint8List>[];
    }
    final frames = <Uint8List>[];
    var offset = 0;
    while (_pcmAccum.length - offset >= pcmFrameBytes) {
      frames.add(Uint8List.fromList(_pcmAccum.sublist(offset, offset + pcmFrameBytes)));
      offset += pcmFrameBytes;
    }
    if (offset > 0) {
      _pcmAccum.removeRange(0, offset);
    }
    return frames;
  }

  @override
  void pushMicPcm(Uint8List pcm16k, double rms) {
    if (_disposed || !_connected || _channel == null || pcm16k.isEmpty) return;
    final frames = frameMicPcmChunks(pcm16k);
    for (final frame in frames) {
      try {
        _channel!.sink.add(frame);
      } catch (_) {}
    }
  }

  @override
  Future<void> sendText(String text) async {
    final cleaned = text.trim();
    if (cleaned.isEmpty) return;
    _sendJson({'type': 'text', 'text': cleaned});
  }

  @override
  Future<void> selectVoice(String voiceId) async {
    initialVoice = voiceId;
    _sendJson({'type': 'voice', 'voice': voiceId});
  }

  @override
  Future<void> confirmPlayed(int turnId, int index) async {
    _sendJson({'type': 'played', 'id': turnId, 'index': index});
  }

  @override
  Future<void> interrupt() async {
    _sendJson({'type': 'interrupt'});
  }

  @override
  Future<void> reset() async {
    _sendJson({'type': 'reset'});
  }

  void _onMessage(dynamic raw) {
    if (_disposed || raw is! String) return;
    Map<String, dynamic> msg;
    try {
      msg = jsonDecode(raw) as Map<String, dynamic>;
    } catch (_) {
      return;
    }
    handleServerMessage(msg);
  }

  /// Exposed for deterministic unit testing of the v4.2 WebSocket protocol.
  void handleServerMessage(Map<String, dynamic> m) {
    if (_disposed) return;
    final type = m['type'] as String? ?? '';
    switch (type) {
      case 'ready':
        final name = (m['model_name'] as String? ?? '').toLowerCase();
        final layers = (m['model_layers'] as num?)?.toInt() ?? 0;
        final quant = m['quantized'] == true;
        final vram = (m['vram_used_mib'] as num?)?.toDouble() ?? 0.0;
        final parts = <String>[
          if (name.contains('1.5b') || layers == 24)
            'RWKV-7 · 1.5B'
          else if (name.contains('2.9b') || layers == 32)
            'RWKV-7 · 2.9B'
          else
            'RWKV-7',
          if (quant) 'W8A16' else if (layers > 0) 'FP16',
          if (vram > 0) '${(vram / 1024.0).toStringAsFixed(2)} GiB',
        ];
        final ttsBackend = m['tts_backend'] as String? ?? 'qwen';
        final ttsSize = m['tts_size'] as String? ?? '0.6B';
        final cs = (m['tts_chunk_size'] as num?)?.toInt() ?? 4;
        final streamBadge = ttsBackend == 'zipvoice'
            ? 'ZipVoice · 子句流式'
            : (cs > 0
                ? 'Qwen3-TTS $ttsSize · ${(cs * 1000 / 12).round()}ms 块流式'
                : 'Qwen3-TTS $ttsSize · 句级流式');
        final voicesRaw = m['voices'] as List<dynamic>? ?? const [];
        final voiceIds = voicesRaw
            .whereType<Map<dynamic, dynamic>>()
            .map((e) => (e['id'] as String? ?? '').trim())
            .where((e) => e.isNotEmpty)
            .toList(growable: false);
        final activeVoice = m['voice'] as String? ?? initialVoice;
        _emit(EngineReadyEvent(
          modelBadge: parts.join(' · '),
          streamBadge: streamBadge,
          activeVoice: activeVoice,
          searchEnabled: m['search'] == true,
          availableVoiceIds: voiceIds,
        ));
        if (initialVoice.isNotEmpty && initialVoice != activeVoice && voiceIds.contains(initialVoice)) {
          _sendJson({'type': 'voice', 'voice': initialVoice});
        }
        break;

      case 'listening':
        _emit(const EngineStageEvent(StageVisualMode.listening));
        break;

      case 'begin':
        _emit(TurnBeginEvent(
          turnId: (m['id'] as num?)?.toInt() ?? 0,
          userText: m['text'] as String? ?? '语音输入',
        ));
        break;

      case 'segment':
        _emit(SegmentEvent(
          turnId: (m['id'] as num?)?.toInt() ?? 0,
          index: (m['index'] as num?)?.toInt() ?? 0,
          text: m['text'] as String? ?? '',
          emotion: m['emotion'] as String? ?? '自然',
        ));
        break;

      case 'answer':
        final segs = (m['segments'] as List<dynamic>? ?? const [])
            .map((e) => e.toString())
            .toList(growable: false);
        final tokens = (m['tokens'] as num?)?.toInt() ?? 0;
        final decode = (m['decode'] as num?)?.toDouble() ?? 0.0;
        final tps = decode > 0 ? (1000.0 * tokens / decode) : 0.0;
        _emit(AnswerSummaryEvent(
          turnId: (m['id'] as num?)?.toInt() ?? 0,
          segments: segs,
          emotion: m['emotion'] as String? ?? '自然',
          tokens: tokens,
          prefillMs: (m['prefill'] as num?)?.toDouble() ?? 0.0,
          decodeMs: decode,
          tokensPerSec: tps,
        ));
        break;

      case 'audio':
        final b64 = m['pcm'] as String? ?? '';
        if (b64.isEmpty) break;
        final pcmBytes = Uint8List.fromList(base64Decode(b64));
        _emit(AudioChunkEvent(
          turnId: (m['id'] as num?)?.toInt() ?? 0,
          index: (m['index'] as num?)?.toInt() ?? 0,
          pcm: pcmBytes,
          isLast: m['is_last'] != false,
          sampleRate: 24000,
        ));
        break;

      case 'control':
        final rawProbs = m['probs'] as List<dynamic>? ?? const [1, 0, 0, 0, 0];
        final probs = List<double>.generate(
          5,
          (i) => i < rawProbs.length ? (rawProbs[i] as num).toDouble() : 0.0,
          growable: false,
        );
        _emit(CtrlTelemetryEvent(CtrlTelemetry(
          probs: probs,
          action: (m['action'] as num?)?.toInt() ?? 0,
          ctrlMs: (m['ms'] as num?)?.toDouble() ?? 0.0,
          gain: (m['gain'] as num?)?.toDouble() ?? 1.0,
          softDucking: m['soft_ducking'] == true,
          backchannel: m['backchannel'] == true,
          isLocalEnergyVad: false,
        )));
        break;

      case 'stop':
        _emit(StopTurnEvent(turnId: (m['id'] as num?)?.toInt() ?? 0));
        break;

      case 'finish':
        _emit(FinishTurnEvent(
          played: (m['played'] as num?)?.toInt() ?? 0,
          aborted: m['aborted'] == true,
          historyTurns: (m['history'] as num?)?.toInt() ?? 0,
          parity: (m['parity'] as num?)?.toDouble() ?? 0.0,
        ));
        break;

      case 'voice':
        final v = m['voice'] as String? ?? '';
        if (v.isNotEmpty) {
          initialVoice = v;
          _emit(VoiceChangedEvent(v, contextReset: m['context_reset'] == true));
        }
        break;

      case 'notice':
        _emit(EngineNoticeEvent(m['text'] as String? ?? ''));
        break;

      case 'idle':
        _emit(const EngineStageEvent(StageVisualMode.idle));
        break;

      case 'reset':
        _emit(const EngineResetEvent());
        break;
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
