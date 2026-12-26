import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/scheduler.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../models/duplex_models.dart';
import '../services/cloud_engine.dart';
import '../services/duplex_engine.dart';
import '../services/local_engine.dart';
import '../services/local_model_manager.dart';
import '../services/native_audio.dart';
import 'settings_sheet.dart';
import 'stage_painter.dart';

class DuplexHomePage extends StatefulWidget {
  const DuplexHomePage({super.key});

  @override
  State<DuplexHomePage> createState() => _DuplexHomePageState();
}

class _DuplexHomePageState extends State<DuplexHomePage>
    with SingleTickerProviderStateMixin, WidgetsBindingObserver {
  static const _prefServerUrl = 'rwkv_duplex_server_url';
  static const _prefAuthToken = 'rwkv_duplex_auth_token';
  static const _prefVoiceId = 'rwkv_duplex_voice_id';
  static const _prefMode = 'rwkv_duplex_mode';
  static const _prefLocalWeight = 'rwkv_duplex_local_weight';

  final NativeAudioBridge _audio = NativeAudioBridge();
  final LocalModelManager _modelManager = LocalModelManager();
  final TextEditingController _textCtrl = TextEditingController();
  final ScrollController _chatScroll = ScrollController();
  final StageVisualController _stageNotifier = StageVisualController();

  late final Ticker _ticker;
  Duration? _lastTickElapsed;
  bool _appInForeground = true;
  bool _bargeButtonHighlighted = false;

  DuplexMode _mode = DuplexMode.cloud;
  StageVisualMode _stageMode = StageVisualMode.idle;
  bool _showWaveform = false;
  bool _showTelemetry = false;
  bool _connecting = false;
  bool _connected = false;
  bool _muted = false;
  bool _speakerphone = true;

  String _serverUrl = 'http://192.168.1.100:8765';
  String _authToken = '';
  String? _preferredLocalWeight;
  String _activeVoiceId = VoicePersona.presets.first.id;
  List<VoicePersona> _voices = VoicePersona.presets;

  String _modelBadge = 'RWKV-7 · 1.5B';
  String _streamBadge = '点击下方通话按钮连接';
  String _liveCaption = '';
  int? _ttfaMs;
  double? _tokensPerSec;
  double? _parity;
  int _turnsCount = 0;
  double _lastAppliedGain = 1.0;
  int _callAttemptId = 0;

  DuplexDeviceInfo _deviceInfo = const DuplexDeviceInfo();
  CtrlTelemetry _ctrl = const CtrlTelemetry();

  final List<ChatMessage> _messages = <ChatMessage>[];
  ChatMessage? _activeTurnMsg;
  DateTime? _activeTurnStartedAt;
  bool _firstAudioMeasured = false;
  int _localMsgIdSeq = 0;

  DuplexEngine? _engine;
  StreamSubscription<DuplexEvent>? _engineSub;
  StreamSubscription<MicFrameData>? _micSub;
  StreamSubscription<PlaybackEventData>? _playSub;

  static const List<String> _quickPrompts = [
    '你好呀，用你自己的性格跟我打个招呼吧',
    '推荐一个适合周末放松的小计划',
    '聊聊你今天的心情怎么样',
  ];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _stageNotifier.voiceAccent = _currentVoice.accentColor;

    _ticker = createTicker(_onTick);
    _bootstrap();
  }

  void _onTick(Duration elapsed) {
    final prev = _lastTickElapsed;
    _lastTickElapsed = elapsed;
    final dt = prev == null
        ? 0.016
        : max(0.0, (elapsed - prev).inMicroseconds / 1e6).clamp(0.0, 0.1);
    _stageNotifier.timeSec += dt;

    if (_stageNotifier.bargeFlash > 0) {
      _stageNotifier.bargeFlash = max(0.0, _stageNotifier.bargeFlash - dt * 2.4);
      final nowHigh = _stageNotifier.bargeFlash > 0.1;
      if (nowHigh != _bargeButtonHighlighted && mounted) {
        setState(() => _bargeButtonHighlighted = nowHigh);
      }
    }

    if (!_connected) {
      _stageNotifier.userLevel *= 0.88;
      _stageNotifier.aiLevel *= 0.88;
    }

    _stageNotifier.mode = _stageMode;
    _stageNotifier.showWaveform = _showWaveform;
    _stageNotifier.voiceAccent = _currentVoice.accentColor;
    _stageNotifier.notify();

    // Pause 120Hz ticker automatically when idle & fully decayed to save battery
    final idleAndDecayed = !_connected &&
        !_connecting &&
        _stageMode == StageVisualMode.idle &&
        _stageNotifier.bargeFlash <= 0.001 &&
        _stageNotifier.userLevel < 0.002 &&
        _stageNotifier.aiLevel < 0.002;
    if (idleAndDecayed || !_appInForeground) {
      _pauseTicker();
    }
  }

  void _ensureTickerRunning() {
    if (!_appInForeground || !mounted) return;
    if (!_ticker.isActive) {
      _lastTickElapsed = null;
      _ticker.start();
    }
  }

  void _pauseTicker() {
    if (_ticker.isActive) {
      _ticker.stop();
    }
    _lastTickElapsed = null;
  }

  void _syncStageNotifier() {
    _stageNotifier.mode = _stageMode;
    _stageNotifier.showWaveform = _showWaveform;
    _stageNotifier.voiceAccent = _currentVoice.accentColor;
    _stageNotifier.notify();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final foreground = state == AppLifecycleState.resumed || state == AppLifecycleState.inactive;
    _appInForeground = foreground;
    if (!foreground) {
      _pauseTicker();
    } else if (_connected || _connecting || _stageNotifier.bargeFlash > 0.01) {
      _ensureTickerRunning();
    }
  }

  Future<void> _bootstrap() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final savedUrl = prefs.getString(_prefServerUrl);
      final savedToken = prefs.getString(_prefAuthToken);
      final savedVoice = prefs.getString(_prefVoiceId);
      final savedMode = prefs.getString(_prefMode);
      final savedWeight = prefs.getString(_prefLocalWeight);

      if (mounted) {
        setState(() {
          if (savedUrl != null && savedUrl.isNotEmpty) _serverUrl = savedUrl;
          if (savedToken != null) _authToken = savedToken;
          if (savedVoice != null && savedVoice.isNotEmpty) _activeVoiceId = savedVoice;
          if (savedMode == 'local') _mode = DuplexMode.local;
          _preferredLocalWeight = savedWeight;
        });
        _syncStageNotifier();
      }
    } catch (_) {
      // SharedPreferences may be unavailable in pure widget tests
    }

    final devMap = await _audio.getDeviceInfo();
    final rwkvHw = LocalDuplexEngine.probeRwkvHardware();
    if (!mounted) return;
    setState(() {
      _deviceInfo = DuplexDeviceInfo(
        platform: devMap['platform'] as String? ?? 'unknown',
        manufacturer: devMap['manufacturer'] as String? ?? '',
        model: devMap['model'] as String? ?? '',
        socModel: devMap['socModel'] as String? ?? '',
        ramGb: (devMap['ramGb'] as num?)?.toDouble() ?? 0.0,
        aecAvailable: devMap['aecAvailable'] == true,
        aecActive: devMap['aecActive'] == true,
        nsAvailable: devMap['nsAvailable'] == true,
        rwkvSocName: rwkvHw['soc'] ?? '',
        htpArch: rwkvHw['htp'] ?? '',
        rwkvBackends: rwkvHw['backends'] ?? '',
        nativeLibraryDir: devMap['nativeLibraryDir'] as String? ?? '',
        externalHeadsetActive: devMap['externalHeadsetActive'] == true,
      );
      if (_deviceInfo.externalHeadsetActive) {
        _speakerphone = false;
      }
    });

    _micSub = _audio.micFrames.listen(_onMicFrame);
    _playSub = _audio.playbackEvents.listen(_onPlaybackEvent);
  }

  @override
  void dispose() {
    _callAttemptId++;
    WidgetsBinding.instance.removeObserver(this);
    _ticker.dispose();
    _stageNotifier.dispose();
    _micSub?.cancel();
    _playSub?.cancel();
    _engineSub?.cancel();
    _engine?.dispose();
    _audio.stopAudio();
    _textCtrl.dispose();
    _chatScroll.dispose();
    super.dispose();
  }

  VoicePersona get _currentVoice => VoicePersona.byId(_activeVoiceId);

  Future<void> _savePrefs() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_prefServerUrl, _serverUrl);
      await prefs.setString(_prefAuthToken, _authToken);
      await prefs.setString(_prefVoiceId, _activeVoiceId);
      await prefs.setString(_prefMode, _mode == DuplexMode.local ? 'local' : 'cloud');
      if (_preferredLocalWeight != null) {
        await prefs.setString(_prefLocalWeight, _preferredLocalWeight!);
      }
    } catch (_) {}
  }

  Future<void> _switchMode(DuplexMode next) async {
    if (next == _mode) return;
    if (_connected || _connecting) {
      await _disconnectCall();
      if (!mounted) return;
    }
    setState(() {
      _mode = next;
      _ctrl = CtrlTelemetry(isLocalEnergyVad: next == DuplexMode.local);
      _modelBadge = next == DuplexMode.cloud ? 'RWKV-7 · 云端/局域网' : 'RWKV-7 · 端侧本地 NPU/CPU';
      _streamBadge = next == DuplexMode.cloud ? '点击通话连接服务端' : 'SenseVoice + ZipVoice 离线级联';
    });
    _syncStageNotifier();
    await _savePrefs();
  }

  Future<void> _toggleCall() async {
    if (_connected || _connecting) {
      await _disconnectCall();
    } else {
      await _connectCall();
    }
  }

  void _applyGainDeduped(double gain) {
    if ((gain - _lastAppliedGain).abs() <= 0.005) return;
    _lastAppliedGain = gain;
    _audio.setGain(gain);
  }

  Future<void> _connectCall() async {
    if (_connecting || _connected) return;
    final attemptId = ++_callAttemptId;
    _lastAppliedGain = 1.0;

    setState(() {
      _connecting = true;
      _stageMode = StageVisualMode.thinking;
    });
    _syncStageNotifier();
    _ensureTickerRunning();

    final hasPerm = await _audio.hasMicPermission();
    if (!mounted || attemptId != _callAttemptId) return;

    final granted = hasPerm ? true : await _audio.requestMicPermission();
    if (!mounted || attemptId != _callAttemptId) return;

    if (!granted) {
      _showSnack('未授予麦克风权限，当前仅可使用文字对话与语音播放');
    }

    final engine = _mode == DuplexMode.cloud
        ? CloudDuplexEngine(
            serverUrl: _serverUrl,
            authToken: _authToken,
            initialVoice: _activeVoiceId,
          )
        : LocalDuplexEngine(
            modelManager: _modelManager,
            preferredModelPath: _preferredLocalWeight,
            initialVoice: _activeVoiceId,
            nativeLibraryDir: _deviceInfo.nativeLibraryDir,
          );

    final sub = engine.events.listen(_onEngineEvent);
    _engine = engine;
    _engineSub = sub;

    try {
      await engine.connect();
      if (!mounted || attemptId != _callAttemptId) {
        await sub.cancel();
        await engine.dispose();
        if (identical(_engine, engine)) {
          _engine = null;
          _engineSub = null;
        }
        return;
      }

      final audioInfo = await _audio.startAudio(enableCapture: granted, foreground: granted);
      if (!mounted || attemptId != _callAttemptId) {
        await _audio.stopAudio();
        await sub.cancel();
        await engine.dispose();
        return;
      }

      final externalHeadset = audioInfo['externalHeadsetActive'] == true;
      if (externalHeadset) {
        _speakerphone = false;
      }

      await _audio.setMuted(_muted);
      if (!mounted || attemptId != _callAttemptId) return;

      if (!externalHeadset) {
        await _audio.setSpeakerphone(_speakerphone);
        if (!mounted || attemptId != _callAttemptId) return;
      }

      setState(() {
        _connecting = false;
        _connected = true;
        _stageMode = StageVisualMode.idle;
        _deviceInfo = DuplexDeviceInfo(
          platform: _deviceInfo.platform,
          manufacturer: _deviceInfo.manufacturer,
          model: _deviceInfo.model,
          socModel: _deviceInfo.socModel,
          ramGb: _deviceInfo.ramGb,
          aecAvailable: _deviceInfo.aecAvailable,
          aecActive: audioInfo['aecActive'] == true || _deviceInfo.aecActive,
          nsAvailable: _deviceInfo.nsAvailable,
          rwkvSocName: _deviceInfo.rwkvSocName,
          htpArch: _deviceInfo.htpArch,
          rwkvBackends: _deviceInfo.rwkvBackends,
          nativeLibraryDir:
              (audioInfo['nativeLibraryDir'] as String?) ?? _deviceInfo.nativeLibraryDir,
          externalHeadsetActive: externalHeadset,
        );
      });
      _syncStageNotifier();
      _ensureTickerRunning();
    } catch (e) {
      await sub.cancel();
      if (identical(_engineSub, sub)) _engineSub = null;
      await engine.dispose();
      if (identical(_engine, engine)) _engine = null;
      if (!mounted || attemptId != _callAttemptId) return;
      setState(() {
        _connecting = false;
        _connected = false;
        _stageMode = StageVisualMode.idle;
      });
      _syncStageNotifier();
      _showSnack('启动失败：$e', isError: true);
    }
  }

  Future<void> _disconnectCall() async {
    _callAttemptId++;
    _lastAppliedGain = 1.0;

    final prevSub = _engineSub;
    final prevEngine = _engine;
    _engineSub = null;
    _engine = null;

    await _audio.flush();
    await _audio.stopAudio();
    await prevSub?.cancel();
    await prevEngine?.dispose();

    if (!mounted) return;
    setState(() {
      _connecting = false;
      _connected = false;
      _stageMode = StageVisualMode.idle;
      _activeTurnMsg = null;
      _liveCaption = '';
    });
    _stageNotifier
      ..mode = StageVisualMode.idle
      ..userLevel = 0.0
      ..aiLevel = 0.0
      ..userWave = List<double>.filled(32, 0.0)
      ..aiWave = List<double>.filled(32, 0.0)
      ..notify();
  }

  void _onMicFrame(MicFrameData frame) {
    final effectiveRms = _muted ? 0.0 : frame.rms;
    _stageNotifier.userLevel = (effectiveRms * 6.5).clamp(0.0, 1.0);
    if (_muted) {
      _stageNotifier.userWave = List<double>.filled(32, 0.0);
    } else if (frame.wave.length == 32) {
      _stageNotifier.userWave = frame.wave;
    }
    _stageNotifier.notify();
    if (_connected) {
      _ensureTickerRunning();
      // Keep forwarding zeroed 2560-byte frames when muted so Cloud S_ctrl / Local VAD
      // reliably detects end-of-speech right after the user taps Mute!
      final pcmToSend = _muted
          ? Uint8List(frame.pcm.isEmpty ? CloudDuplexEngine.pcmFrameBytes : frame.pcm.length)
          : frame.pcm;
      _engine?.pushMicPcm(pcmToSend, effectiveRms);
    }
  }

  void _onPlaybackEvent(PlaybackEventData ev) {
    if (ev.type == 'ai_level') {
      _stageNotifier.aiLevel = (ev.rms * 5.2).clamp(0.0, 1.0);
      if (ev.wave.length == 32) {
        _stageNotifier.aiWave = ev.wave;
      }
      _stageNotifier.notify();
      if (ev.rms > 0.001) {
        _ensureTickerRunning();
      }
      return;
    }
    if (ev.type == 'played') {
      _engine?.confirmPlayed(ev.turnId, ev.index);
      final cur = _activeTurnMsg;
      if (cur != null && cur.id == ev.turnId && mounted) {
        setState(() {
          for (final c in cur.clauses) {
            if (c.index <= ev.index && c.status != ClauseStatus.discard) {
              c.status = ClauseStatus.played;
            } else if (c.index == ev.index + 1 && c.status == ClauseStatus.pending) {
              c.status = ClauseStatus.speaking;
            }
          }
          _refreshCaptionFromMessage(cur);
        });
      }
    }
  }

  void _onEngineEvent(DuplexEvent event) {
    if (!mounted) return;
    switch (event) {
      case EngineReadyEvent ready:
        setState(() {
          _modelBadge = ready.modelBadge;
          _streamBadge = ready.streamBadge;
          if (ready.activeVoice.isNotEmpty) _activeVoiceId = ready.activeVoice;
          if (ready.availableVoiceIds.isNotEmpty) {
            final filtered = VoicePersona.presets
                .where((v) => ready.availableVoiceIds.contains(v.id))
                .toList(growable: false);
            if (filtered.isNotEmpty) _voices = filtered;
          }
        });
        _syncStageNotifier();
        break;

      case EngineDisconnectedEvent disc:
        _lastAppliedGain = 1.0;
        _audio.flush();
        _audio.stopAudio();
        setState(() {
          _connected = false;
          _connecting = false;
          _stageMode = StageVisualMode.idle;
          _activeTurnMsg = null;
          _liveCaption = '';
        });
        _syncStageNotifier();
        if (disc.reason.isNotEmpty &&
            disc.reason != '已挂断' &&
            disc.reason != '本地引擎已释放') {
          _showSnack(disc.reason, isError: true);
        }
        break;

      case EngineStageEvent st:
        setState(() => _stageMode = st.mode);
        _syncStageNotifier();
        _ensureTickerRunning();
        break;

      case TurnBeginEvent begin:
        final userMsg = ChatMessage(
          id: -(++_localMsgIdSeq),
          isUser: true,
          senderLabel: '我',
          plainText: begin.userText,
        );
        final aiMsg = ChatMessage(
          id: begin.turnId,
          isUser: false,
          senderLabel: '${_currentVoice.name} · 思考中',
          plainText: '正在思考…',
        );
        setState(() {
          _messages.add(userMsg);
          _messages.add(aiMsg);
          _activeTurnMsg = aiMsg;
          _activeTurnStartedAt = DateTime.now();
          _firstAudioMeasured = false;
          _ttfaMs = null;
          _liveCaption = '';
          _stageMode = StageVisualMode.thinking;
        });
        _syncStageNotifier();
        _ensureTickerRunning();
        _scrollToBottom();
        break;

      case SegmentEvent seg:
        final cur = _activeTurnMsg;
        if (cur == null || cur.id != seg.turnId) break;
        setState(() {
          cur.emotion = seg.emotion;
          cur.senderLabel = '${_currentVoice.name} · ${seg.emotion}';
          cur.plainText = '';
          final existing = cur.clauses.where((c) => c.index == seg.index).firstOrNull;
          if (existing != null) {
            existing.text = seg.text;
          } else {
            cur.clauses.add(SpokenClause(
              index: seg.index,
              text: seg.text,
              status: seg.index == 0 ? ClauseStatus.speaking : ClauseStatus.pending,
            ));
          }
          _refreshCaptionFromMessage(cur);
        });
        _scrollToBottom();
        break;

      case AnswerSummaryEvent ans:
        final cur = _activeTurnMsg;
        setState(() {
          if (ans.tokensPerSec > 0) _tokensPerSec = ans.tokensPerSec;
          if (cur != null && cur.id == ans.turnId) {
            cur.emotion = ans.emotion;
            cur.senderLabel = '${_currentVoice.name} · ${ans.emotion}';
            for (var i = 0; i < ans.segments.length; i++) {
              final existing = cur.clauses.where((c) => c.index == i).firstOrNull;
              if (existing != null) {
                existing.text = ans.segments[i];
              } else {
                cur.clauses.add(SpokenClause(index: i, text: ans.segments[i]));
              }
            }
            _refreshCaptionFromMessage(cur);
          }
        });
        _scrollToBottom();
        break;

      case AudioChunkEvent chunk:
        final cur = _activeTurnMsg;
        if (cur == null || cur.id != chunk.turnId) break;
        if (!_firstAudioMeasured && _activeTurnStartedAt != null) {
          _firstAudioMeasured = true;
          _ttfaMs = DateTime.now().difference(_activeTurnStartedAt!).inMilliseconds;
        }
        _audio.playChunk(
          pcm: chunk.pcm,
          turnId: chunk.turnId,
          index: chunk.index,
          isLast: chunk.isLast,
          sampleRate: chunk.sampleRate,
        );
        setState(() {
          _stageMode = _ctrl.softDucking ? StageVisualMode.overlap : StageVisualMode.speaking;
        });
        _syncStageNotifier();
        _ensureTickerRunning();
        break;

      case CtrlTelemetryEvent ctrlEv:
        _applyGainDeduped(ctrlEv.telemetry.gain);
        final nextStage = (_activeTurnMsg != null && _firstAudioMeasured)
            ? ((ctrlEv.telemetry.softDucking || ctrlEv.telemetry.gain < 0.98)
                ? StageVisualMode.overlap
                : StageVisualMode.speaking)
            : _stageMode;
        if (_showTelemetry || nextStage != _stageMode) {
          setState(() {
            _ctrl = ctrlEv.telemetry;
            _stageMode = nextStage;
          });
        } else {
          _ctrl = ctrlEv.telemetry;
        }
        _syncStageNotifier();
        break;

      case StopTurnEvent stop:
        if (_activeTurnMsg?.id == stop.turnId) {
          _audio.flush();
        }
        _lastAppliedGain = 1.0;
        _stageNotifier.bargeFlash = 1.0;
        setState(() {
          _bargeButtonHighlighted = true;
          _liveCaption = '';
          _stageMode = StageVisualMode.barge;
        });
        _syncStageNotifier();
        _ensureTickerRunning();
        break;

      case FinishTurnEvent fin:
        final cur = _activeTurnMsg;
        _lastAppliedGain = 1.0;
        setState(() {
          if (cur != null) {
            cur.aborted = fin.aborted;
            cur.senderLabel = '${_currentVoice.name} · ${fin.aborted ? "已打断回滚" : cur.emotion}';
            if (cur.clauses.isEmpty) {
              cur.plainText = fin.aborted ? '已打断取消' : '本轮结束';
            } else {
              for (final c in cur.clauses) {
                c.status = c.index < fin.played ? ClauseStatus.played : ClauseStatus.discard;
              }
            }
          }
          _activeTurnMsg = null;
          _liveCaption = '';
          _turnsCount = fin.historyTurns;
          _parity = fin.parity;
          _stageMode = StageVisualMode.idle;
        });
        _syncStageNotifier();
        break;

      case VoiceChangedEvent vc:
        if (vc.contextReset) {
          _audio.flush();
        }
        setState(() {
          _activeVoiceId = vc.voiceId;
          if (vc.contextReset) {
            _turnsCount = 0;
            _parity = null;
            _activeTurnMsg = null;
            _liveCaption = '';
            _stageMode = StageVisualMode.idle;
          }
        });
        _syncStageNotifier();
        _savePrefs();
        break;

      case EngineNoticeEvent notice:
        _showSnack(notice.text, isError: notice.isError);
        break;

      case EngineResetEvent():
        _lastAppliedGain = 1.0;
        setState(() {
          _messages.clear();
          _activeTurnMsg = null;
          _liveCaption = '';
          _ttfaMs = null;
          _tokensPerSec = null;
          _parity = null;
          _turnsCount = 0;
          _ctrl = CtrlTelemetry(isLocalEnergyVad: _mode == DuplexMode.local);
          _stageMode = StageVisualMode.idle;
        });
        _syncStageNotifier();
        break;
    }
  }

  void _refreshCaptionFromMessage(ChatMessage msg) {
    final active = msg.clauses.where((c) => c.status == ClauseStatus.speaking).lastOrNull ??
        msg.clauses.where((c) => c.status != ClauseStatus.discard).lastOrNull;
    if (active != null && active.text.isNotEmpty) {
      _liveCaption = active.text;
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!_chatScroll.hasClients) return;
      _chatScroll.animateTo(
        _chatScroll.position.maxScrollExtent,
        duration: const Duration(milliseconds: 220),
        curve: Curves.easeOutCubic,
      );
    });
  }

  Future<void> _sendTextPrompt([String? preset]) async {
    final text = (preset ?? _textCtrl.text).trim();
    if (text.isEmpty) return;
    if (preset == null) _textCtrl.clear();
    if (!_connected) {
      await _connectCall();
      if (!mounted || !_connected) return;
    }
    await _engine?.sendText(text);
  }

  Future<void> _selectVoice(VoicePersona v) async {
    setState(() => _activeVoiceId = v.id);
    _syncStageNotifier();
    await _savePrefs();
    if (_connected) {
      await _engine?.selectVoice(v.id);
    }
  }

  Future<void> _openSettings() async {
    final res = await showModalBottomSheet<DuplexSettingsResult>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (_) => DuplexSettingsSheet(
        initialServerUrl: _serverUrl,
        initialAuthToken: _authToken,
        deviceInfo: _deviceInfo,
        modelManager: _modelManager,
        initialPreferredModelPath: _preferredLocalWeight,
      ),
    );
    if (res == null || !mounted) return;
    setState(() {
      _serverUrl = res.serverUrl;
      _authToken = res.authToken;
      _preferredLocalWeight = res.preferredModelPath;
    });
    await _savePrefs();
  }

  void _showSnack(String msg, {bool isError = false}) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).hideCurrentSnackBar();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(msg, style: const TextStyle(color: Colors.white, fontSize: 13)),
        backgroundColor: isError ? const Color(0xFF991B36) : const Color(0xFF1E293B),
        behavior: SnackBarBehavior.floating,
        duration: Duration(seconds: isError ? 4 : 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final voice = _currentVoice;

    return Scaffold(
      backgroundColor: const Color(0xFF070A12),
      body: SafeArea(
        child: Column(
          children: [
            _buildTopBar(),
            _buildStatusStrip(voice),
            _buildVoiceCarousel(),
            _buildReactiveStage(voice),
            if (_liveCaption.isNotEmpty) _buildCaptionTicker(voice),
            if (_showTelemetry) _buildTelemetryDrawer(),
            Expanded(child: _buildChatArea(voice)),
            _buildBottomDock(voice),
          ],
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    final subtitle = _mode == DuplexMode.cloud
        ? '零转写端到端 S_ctrl · 随时打断'
        : 'SenseVoice + RWKV-7 + ZipVoice 离线级联';

    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 10, 12, 6),
      child: Row(
        children: [
          Container(
            width: 30,
            height: 30,
            decoration: BoxDecoration(
              gradient: LinearGradient(
                colors: [_currentVoice.accentColor, const Color(0xFF38BDF8)],
              ),
              borderRadius: BorderRadius.circular(10),
            ),
            child: const Icon(Icons.graphic_eq_rounded, color: Colors.white, size: 18),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'RWKV-7 全双工',
                  style: TextStyle(color: Colors.white, fontSize: 15.5, fontWeight: FontWeight.w700),
                ),
                Text(
                  subtitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(color: Colors.white54, fontSize: 11),
                ),
              ],
            ),
          ),
          // Dual-Mode Switcher (Cloud / Local)
          Container(
            padding: const EdgeInsets.all(3),
            decoration: BoxDecoration(
              color: const Color(0xFF131A2B),
              borderRadius: BorderRadius.circular(999),
              border: Border.all(color: const Color(0x22FFFFFF)),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                _modeChip(DuplexMode.cloud, Icons.cloud_outlined),
                _modeChip(DuplexMode.local, Icons.memory_rounded),
              ],
            ),
          ),
          const SizedBox(width: 4),
          IconButton(
            tooltip: '连接与离线模型设置',
            onPressed: _openSettings,
            icon: const Icon(Icons.tune_rounded, color: Colors.white70, size: 22),
          ),
        ],
      ),
    );
  }

  Widget _modeChip(DuplexMode m, IconData icon) {
    final active = _mode == m;
    return GestureDetector(
      onTap: () => _switchMode(m),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
        decoration: BoxDecoration(
          color: active ? const Color(0xFF2563EB) : Colors.transparent,
          borderRadius: BorderRadius.circular(999),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, size: 13.5, color: active ? Colors.white : Colors.white54),
            const SizedBox(width: 4),
            Text(
              m.shortLabel,
              style: TextStyle(
                fontSize: 12,
                fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                color: active ? Colors.white : Colors.white60,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildStatusStrip(VoicePersona voice) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
      child: Row(
        children: [
          Container(
            width: 7,
            height: 7,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: _connected
                  ? const Color(0xFF34D399)
                  : (_connecting ? const Color(0xFFF59E0B) : Colors.white30),
            ),
          ),
          const SizedBox(width: 6),
          Expanded(
            child: Text(
              '$_modelBadge · $_streamBadge',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(color: Colors.white60, fontSize: 11.5),
            ),
          ),
          if (_ttfaMs != null)
            _miniStat('TTFA ${_ttfaMs}ms', const Color(0xFF34D399)),
          if (_tokensPerSec != null)
            _miniStat('${_tokensPerSec!.toStringAsFixed(0)} t/s', const Color(0xFF38BDF8)),
          if (_deviceInfo.aecActive)
            _miniStat('HW AEC', const Color(0xFFA78BFA)),
        ],
      ),
    );
  }

  Widget _miniStat(String text, Color color) {
    return Container(
      margin: const EdgeInsets.only(left: 5),
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(text, style: TextStyle(color: color, fontSize: 10.5, fontWeight: FontWeight.w600)),
    );
  }

  Widget _buildVoiceCarousel() {
    return SizedBox(
      height: 44,
      child: ListView.separated(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
        scrollDirection: Axis.horizontal,
        itemCount: _voices.length,
        separatorBuilder: (_, _) => const SizedBox(width: 7),
        itemBuilder: (context, idx) {
          final v = _voices[idx];
          final selected = v.id == _activeVoiceId;
          return GestureDetector(
            onTap: () => _selectVoice(v),
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 180),
              padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 4),
              decoration: BoxDecoration(
                color: selected ? v.accentColor.withValues(alpha: 0.22) : const Color(0xFF121826),
                borderRadius: BorderRadius.circular(999),
                border: Border.all(
                  color: selected ? v.accentColor : const Color(0x1EFFFFFF),
                ),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Container(
                    width: 6,
                    height: 6,
                    decoration: BoxDecoration(shape: BoxShape.circle, color: v.accentColor),
                  ),
                  const SizedBox(width: 6),
                  Text(
                    v.name,
                    style: TextStyle(
                      color: selected ? Colors.white : Colors.white70,
                      fontSize: 12.5,
                      fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
                    ),
                  ),
                  const SizedBox(width: 4),
                  Text(
                    v.tag,
                    style: TextStyle(
                      color: selected ? v.accentColor : Colors.white38,
                      fontSize: 10.5,
                    ),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildReactiveStage(VoicePersona voice) {
    return Container(
      margin: const EdgeInsets.fromLTRB(16, 4, 16, 6),
      height: 168,
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFF0E1424), Color(0xFF0B101C)],
        ),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: const Color(0x1EFFFFFF)),
      ),
      child: Stack(
        children: [
          Positioned.fill(
            child: RepaintBoundary(
              child: CustomPaint(
                painter: DuplexStagePainter(controller: _stageNotifier),
              ),
            ),
          ),
          // Top-left live stage status pill
          Positioned(
            top: 10,
            left: 12,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 3.5),
              decoration: BoxDecoration(
                color: const Color(0x99080C15),
                borderRadius: BorderRadius.circular(999),
                border: Border.all(color: const Color(0x20FFFFFF)),
              ),
              child: Text(
                '${_stageMode.label} · ${voice.name}',
                style: const TextStyle(color: Colors.white70, fontSize: 11, fontWeight: FontWeight.w500),
              ),
            ),
          ),
          // Top-right visual mode & telemetry toggle
          Positioned(
            top: 8,
            right: 10,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                _stageIconBtn(
                  icon: _showWaveform ? Icons.blur_circular_rounded : Icons.waves_rounded,
                  tooltip: _showWaveform ? '切换光球视图' : '切换双轨示波器',
                  active: _showWaveform,
                  onTap: () {
                    setState(() => _showWaveform = !_showWaveform);
                    _syncStageNotifier();
                  },
                ),
                const SizedBox(width: 6),
                _stageIconBtn(
                  icon: Icons.insights_rounded,
                  tooltip: _mode == DuplexMode.cloud ? '展开 S_ctrl 五分类实时遥测' : '展开端侧 Energy-VAD 实时遥测',
                  active: _showTelemetry,
                  onTap: () => setState(() => _showTelemetry = !_showTelemetry),
                ),
              ],
            ),
          ),
          if (_showWaveform) ...[
            const Positioned(
              top: 38,
              left: 14,
              child: Text('YOU · 16 kHz', style: TextStyle(color: Color(0x9938BDF8), fontSize: 10)),
            ),
            Positioned(
              bottom: 10,
              left: 14,
              child: Text(
                'AI · ${voice.name} · 24 kHz',
                style: TextStyle(color: voice.accentColor.withValues(alpha: 0.75), fontSize: 10),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _stageIconBtn({
    required IconData icon,
    required String tooltip,
    required bool active,
    required VoidCallback onTap,
  }) {
    return Tooltip(
      message: tooltip,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(999),
        child: Container(
          padding: const EdgeInsets.all(6),
          decoration: BoxDecoration(
            color: active ? const Color(0x3338BDF8) : const Color(0x88080C15),
            shape: BoxShape.circle,
            border: Border.all(color: active ? const Color(0xFF38BDF8) : const Color(0x22FFFFFF)),
          ),
          child: Icon(icon, size: 15, color: active ? const Color(0xFF38BDF8) : Colors.white70),
        ),
      ),
    );
  }

  Widget _buildCaptionTicker(VoicePersona voice) {
    return Container(
      margin: const EdgeInsets.fromLTRB(16, 0, 16, 6),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      decoration: BoxDecoration(
        color: voice.accentColor.withValues(alpha: 0.10),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: voice.accentColor.withValues(alpha: 0.28)),
      ),
      child: Row(
        children: [
          Icon(Icons.subtitles_rounded, size: 15, color: voice.accentColor),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              _liveCaption,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(color: Colors.white, fontSize: 13, height: 1.35),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTelemetryDrawer() {
    final isLocalVad = _mode == DuplexMode.local || _ctrl.isLocalEnergyVad;
    final headerTitle = isLocalVad ? 'Energy-VAD 端侧遥测' : 'S_ctrl 决策头';

    return Container(
      margin: const EdgeInsets.fromLTRB(16, 0, 16, 6),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFF101726),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: const Color(0x1FFFFFFF)),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Text(
                headerTitle,
                style: const TextStyle(color: Colors.white70, fontSize: 11.5, fontWeight: FontWeight.w600),
              ),
              const SizedBox(width: 8),
              _miniStat(_ctrl.actionLabel, const Color(0xFF38BDF8)),
              _miniStat('${_ctrl.ctrlMs.toStringAsFixed(2)} ms', const Color(0xFF34D399)),
              _miniStat('增益 ${_ctrl.gain.toStringAsFixed(2)}×', const Color(0xFFF59E0B)),
              const Spacer(),
              Text(
                '轮次 $_turnsCount${(!isLocalVad && _parity != null) ? " · 误差 ${_parity!.toStringAsFixed(6)}" : ""}',
                style: const TextStyle(color: Colors.white54, fontSize: 10.5),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            children: List.generate(5, (i) {
              final p = i < _ctrl.probs.length ? _ctrl.probs[i].clamp(0.0, 1.0) : 0.0;
              final isTop = i == _ctrl.action;
              return Expanded(
                child: Padding(
                  padding: EdgeInsets.only(right: i == 4 ? 0 : 6),
                  child: Column(
                    children: [
                      ClipRRect(
                        borderRadius: BorderRadius.circular(4),
                        child: LinearProgressIndicator(
                          value: p,
                          minHeight: 5,
                          backgroundColor: Colors.white12,
                          color: isTop
                              ? (i == 4 ? const Color(0xFFFF5C77) : const Color(0xFF38BDF8))
                              : Colors.white38,
                        ),
                      ),
                      const SizedBox(height: 3),
                      Text(
                        '${CtrlTelemetry.labels[i]} ${(p * 100).round()}%',
                        style: TextStyle(
                          fontSize: 9.5,
                          color: isTop ? Colors.white : Colors.white54,
                        ),
                      ),
                    ],
                  ),
                ),
              );
            }),
          ),
        ],
      ),
    );
  }

  Widget _buildChatArea(VoicePersona voice) {
    if (_messages.isEmpty) {
      return Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 8),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Text(
                _mode == DuplexMode.cloud
                    ? '云端模式：连接 PC / 服务器 GPU 零转写 S_ctrl 全双工语音引擎'
                    : '本地模式：一加 15 / 骁龙端侧 SenseVoice + RWKV-7 + ZipVoice 完全离线推理',
                textAlign: TextAlign.center,
                style: const TextStyle(color: Colors.white70, fontSize: 13.5, fontWeight: FontWeight.w500),
              ),
              const SizedBox(height: 12),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                alignment: WrapAlignment.center,
                children: _quickPrompts
                    .map(
                      (q) => ActionChip(
                        label: Text(q, style: const TextStyle(color: Colors.white70, fontSize: 12)),
                        backgroundColor: const Color(0xFF141B2D),
                        side: const BorderSide(color: Color(0x22FFFFFF)),
                        onPressed: () => _sendTextPrompt(q),
                      ),
                    )
                    .toList(growable: false),
              ),
            ],
          ),
        ),
      );
    }

    return ListView.builder(
      controller: _chatScroll,
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 10),
      itemCount: _messages.length,
      itemBuilder: (context, index) {
        final m = _messages[index];
        return Align(
          alignment: m.isUser ? Alignment.centerRight : Alignment.centerLeft,
          child: Container(
            margin: const EdgeInsets.symmetric(vertical: 4),
            padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 9),
            constraints: BoxConstraints(maxWidth: MediaQuery.of(context).size.width * 0.82),
            decoration: BoxDecoration(
              color: m.isUser ? const Color(0xFF1E3A5F) : const Color(0xFF141B2D),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(
                color: m.isUser ? const Color(0x4438BDF8) : const Color(0x1EFFFFFF),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  m.senderLabel,
                  style: TextStyle(
                    fontSize: 10.5,
                    fontWeight: FontWeight.w600,
                    color: m.isUser ? const Color(0xFF7DD3FC) : voice.accentColor,
                  ),
                ),
                const SizedBox(height: 4),
                if (m.clauses.isEmpty)
                  Text(
                    m.plainText,
                    style: const TextStyle(color: Colors.white, fontSize: 13.5, height: 1.45),
                  )
                else
                  Text.rich(
                    TextSpan(
                      children: m.clauses.map((c) {
                        final style = switch (c.status) {
                          ClauseStatus.played => const TextStyle(color: Colors.white),
                          ClauseStatus.speaking => TextStyle(
                              color: Colors.white,
                              fontWeight: FontWeight.w600,
                              backgroundColor: voice.accentColor.withValues(alpha: 0.22),
                            ),
                          ClauseStatus.pending => const TextStyle(color: Colors.white60),
                          ClauseStatus.discard => const TextStyle(
                              color: Color(0xFFCF8A98),
                              decoration: TextDecoration.lineThrough,
                              decorationColor: Color(0x88CF8A98),
                            ),
                        };
                        return TextSpan(text: c.text, style: style);
                      }).toList(growable: false),
                    ),
                    style: const TextStyle(fontSize: 13.5, height: 1.48),
                  ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildBottomDock(VoicePersona voice) {
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 8, 14, 10),
      decoration: const BoxDecoration(
        color: Color(0xFF0D1220),
        border: Border(top: BorderSide(color: Color(0x18FFFFFF))),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          // Text input bar
          Row(
            children: [
              Expanded(
                child: TextField(
                  controller: _textCtrl,
                  style: const TextStyle(color: Colors.white, fontSize: 13.5),
                  textInputAction: TextInputAction.send,
                  onSubmitted: (_) => _sendTextPrompt(),
                  decoration: InputDecoration(
                    hintText: _mode == DuplexMode.cloud
                        ? '输入文字或直接说话（支持随时打断）…'
                        : '直接说话或输入文字进行本地离线对话…',
                    hintStyle: const TextStyle(color: Colors.white38, fontSize: 12.5),
                    filled: true,
                    fillColor: const Color(0xFF151C2F),
                    contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(999),
                      borderSide: BorderSide.none,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              IconButton.filled(
                onPressed: _sendTextPrompt,
                style: IconButton.styleFrom(backgroundColor: const Color(0xFF2563EB)),
                icon: const Icon(Icons.send_rounded, size: 18, color: Colors.white),
              ),
            ],
          ),
          const SizedBox(height: 10),
          // Voice call controls
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceEvenly,
            children: [
              _circleControl(
                icon: _muted ? Icons.mic_off_rounded : Icons.mic_rounded,
                label: _muted ? '已静音' : '麦克风',
                active: _muted,
                activeColor: const Color(0xFFF59E0B),
                onTap: () {
                  setState(() => _muted = !_muted);
                  _audio.setMuted(_muted);
                },
              ),
              _circleControl(
                icon: Icons.front_hand_rounded,
                label: '打断',
                active: _bargeButtonHighlighted,
                activeColor: const Color(0xFFFF5C77),
                onTap: () {
                  if (!_connected) return;
                  _audio.flush();
                  _engine?.interrupt();
                },
              ),
              // Primary Start / Hangup Call FAB
              GestureDetector(
                onTap: _toggleCall,
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 200),
                  width: 64,
                  height: 64,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    gradient: LinearGradient(
                      colors: _connected
                          ? [const Color(0xFFFF4D6D), const Color(0xFFE11D48)]
                          : [voice.accentColor, const Color(0xFF2563EB)],
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: (_connected ? const Color(0xFFFF4D6D) : voice.accentColor)
                            .withValues(alpha: 0.42),
                        blurRadius: 18,
                        spreadRadius: 2,
                      ),
                    ],
                  ),
                  child: _connecting
                      ? const Padding(
                          padding: EdgeInsets.all(18),
                          child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2.5),
                        )
                      : Icon(
                          _connected ? Icons.call_end_rounded : Icons.call_rounded,
                          color: Colors.white,
                          size: 28,
                        ),
                ),
              ),
              _circleControl(
                icon: _speakerphone ? Icons.volume_up_rounded : Icons.hearing_rounded,
                label: _speakerphone ? '扬声器' : '听筒/耳机',
                active: _speakerphone,
                activeColor: const Color(0xFF38BDF8),
                onTap: () {
                  setState(() => _speakerphone = !_speakerphone);
                  _audio.setSpeakerphone(_speakerphone);
                },
              ),
              _circleControl(
                icon: Icons.restart_alt_rounded,
                label: '重置',
                active: false,
                activeColor: Colors.white70,
                onTap: () {
                  _audio.flush();
                  if (_connected) {
                    _engine?.reset();
                  } else {
                    setState(() {
                      _messages.clear();
                      _liveCaption = '';
                      _turnsCount = 0;
                    });
                  }
                },
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _circleControl({
    required IconData icon,
    required String label,
    required bool active,
    required Color activeColor,
    required VoidCallback onTap,
  }) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(14),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 42,
              height: 42,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: active ? activeColor.withValues(alpha: 0.22) : const Color(0xFF171E31),
                border: Border.all(
                  color: active ? activeColor : const Color(0x20FFFFFF),
                ),
              ),
              child: Icon(icon, size: 20, color: active ? activeColor : Colors.white70),
            ),
            const SizedBox(height: 3),
            Text(label, style: const TextStyle(color: Colors.white54, fontSize: 10.5)),
          ],
        ),
      ),
    );
  }
}
