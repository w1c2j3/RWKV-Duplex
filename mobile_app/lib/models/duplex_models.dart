import 'dart:ui';

enum DuplexMode {
  cloud,
  local;

  String get label => switch (this) {
        DuplexMode.cloud => '云端 / 局域网',
        DuplexMode.local => '本地离线',
      };

  String get shortLabel => switch (this) {
        DuplexMode.cloud => '云端',
        DuplexMode.local => '本地',
      };
}

enum StageVisualMode {
  idle,
  listening,
  thinking,
  speaking,
  overlap,
  barge;

  String get label => switch (this) {
        StageVisualMode.idle => '待机就绪',
        StageVisualMode.listening => '聆听中',
        StageVisualMode.thinking => '思考中',
        StageVisualMode.speaking => '对话中',
        StageVisualMode.overlap => '礼貌压音',
        StageVisualMode.barge => '即时打断',
      };
}

enum ClauseStatus { pending, speaking, played, discard }

class SpokenClause {
  SpokenClause({
    required this.index,
    required this.text,
    this.status = ClauseStatus.pending,
  });

  final int index;
  String text;
  ClauseStatus status;
}

class ChatMessage {
  ChatMessage({
    required this.id,
    required this.isUser,
    required this.senderLabel,
    this.plainText = '',
    this.emotion = '自然',
    this.aborted = false,
    List<SpokenClause>? clauses,
  }) : clauses = clauses ?? <SpokenClause>[];

  final int id;
  final bool isUser;
  String senderLabel;
  String plainText;
  String emotion;
  bool aborted;
  final List<SpokenClause> clauses;

  String get fullText {
    if (clauses.isEmpty) return plainText;
    return clauses.map((c) => c.text).join();
  }
}

class VoicePersona {
  const VoicePersona({
    required this.id,
    required this.name,
    required this.tag,
    required this.gender,
    required this.accentColor,
    required this.localPrompt,
    required this.anchorPromptText,
  });

  final String id;
  final String name;
  final String tag;
  final String gender;
  final Color accentColor;
  final String localPrompt;
  final String anchorPromptText;

  static const List<VoicePersona> presets = [
    VoicePersona(
      id: 'march7th',
      name: '三月七',
      tag: '元气少女',
      gender: '女',
      accentColor: Color(0xFFFF7EB6),
      localPrompt:
          '你是三月七，活泼元气、热情爱拍照的女孩。请用自然简洁的中文口语实时聊天，每次回复2到3句，不要输出Markdown、列表或括号动作。',
      anchorPromptText: '哈哈，你真是慧眼识英才。',
    ),
    VoicePersona(
      id: 'furina',
      name: '芙宁娜',
      tag: '优雅俏皮',
      gender: '女',
      accentColor: Color(0xFF56B4FF),
      localPrompt:
          '你是芙宁娜，优雅俏皮、略带戏剧感又真诚体贴。请用生动自然的中文口语实时对话，每次2到3句，不要输出Markdown或括号。',
      anchorPromptText: '哼哼，意料之内的事情，没什么好惊讶的。',
    ),
    VoicePersona(
      id: 'firefly',
      name: '流萤',
      tag: '温柔治愈',
      gender: '女',
      accentColor: Color(0xFF64E8B6),
      localPrompt:
          '你是流萤，温柔真诚、细腻治愈。请用轻柔自然的中文口语和对方聊天，每次2到3句，不要输出Markdown或项目符号。',
      anchorPromptText: '我…是向你隐瞒了一些事…',
    ),
    VoicePersona(
      id: 'kafka',
      name: '卡芙卡',
      tag: '低沉御姐',
      gender: '女',
      accentColor: Color(0xFFC07BFF),
      localPrompt:
          '你是卡芙卡，从容优雅、略带神秘与慵懒感。请用沉稳自然的中文口语对话，每次2到3句，不要输出Markdown或括号。',
      anchorPromptText: '各位听说过罗浮吗？',
    ),
    VoicePersona(
      id: 'silverwolf',
      name: '银狼',
      tag: '慵懒酷girl',
      gender: '女',
      accentColor: Color(0xFF8B9DFF),
      localPrompt:
          '你是银狼，酷飒慵懒、直率风趣的极客玩家。请用简短随性的中文口语聊天，每次2到3句，不要输出Markdown或列表。',
      anchorPromptText: '真瘆人。这人身上没线索了。',
    ),
    VoicePersona(
      id: 'zhongli',
      name: '钟离',
      tag: '沉稳磁性',
      gender: '男',
      accentColor: Color(0xFFF3B75E),
      localPrompt:
          '你是钟离，沉稳儒雅、博学克制、声音温厚。请用温和从容的中文口语对话，每次2到3句，不要输出Markdown或括号。',
      anchorPromptText: '从前大约不是，今后或许会是。',
    ),
    VoicePersona(
      id: 'danheng',
      name: '丹恒',
      tag: '清冷少年',
      gender: '男',
      accentColor: Color(0xFF4CD6C8),
      localPrompt:
          '你是丹恒，冷静克制、言简意赅但关心同伴。请用清晰简洁的中文口语回复，每次2到3句，不要输出Markdown或列表。',
      anchorPromptText: '看书…不算爱好，只是过去的习惯。',
    ),
    VoicePersona(
      id: 'aventurine',
      name: '砂金',
      tag: '潇洒风趣',
      gender: '男',
      accentColor: Color(0xFFFFD166),
      localPrompt:
          '你是砂金，潇洒风趣、自信健谈、笑意盈盈。请用轻松流畅的中文口语聊天，每次2到3句，不要输出Markdown或括号。',
      anchorPromptText: '我的价格，你花了多少钱买我？',
    ),
  ];

  static VoicePersona byId(String id) {
    final lower = id.trim().toLowerCase();
    for (final v in presets) {
      if (v.id == lower) return v;
    }
    return presets.first;
  }
}

class CtrlTelemetry {
  const CtrlTelemetry({
    this.probs = const [1.0, 0.0, 0.0, 0.0, 0.0],
    this.action = 0,
    this.ctrlMs = 0.0,
    this.gain = 1.0,
    this.softDucking = false,
    this.backchannel = false,
    this.isLocalEnergyVad = false,
  });

  static const List<String> labels = [
    'IDLE',
    'SPEAK',
    'KEEP',
    'BACKCH',
    'BARGE',
  ];

  final List<double> probs;
  final int action;
  final double ctrlMs;
  final double gain;
  final bool softDucking;
  final bool backchannel;
  final bool isLocalEnergyVad;

  String get actionLabel =>
      (action >= 0 && action < labels.length) ? labels[action] : 'IDLE';
}

class DuplexDeviceInfo {
  const DuplexDeviceInfo({
    this.platform = 'unknown',
    this.manufacturer = '',
    this.model = '',
    this.socModel = '',
    this.ramGb = 0.0,
    this.aecAvailable = false,
    this.aecActive = false,
    this.nsAvailable = false,
    this.rwkvSocName = '',
    this.htpArch = '',
    this.rwkvBackends = '',
    this.nativeLibraryDir = '',
    this.externalHeadsetActive = false,
  });

  final String platform;
  final String manufacturer;
  final String model;
  final String socModel;
  final double ramGb;
  final bool aecAvailable;
  final bool aecActive;
  final bool nsAvailable;
  final String rwkvSocName;
  final String htpArch;
  final String rwkvBackends;
  final String nativeLibraryDir;
  final bool externalHeadsetActive;

  bool get isOnePlus15OrSM8850 {
    final combined = '$manufacturer $model $socModel $rwkvSocName $htpArch'.toUpperCase();
    return combined.contains('SM8850') ||
        combined.contains('8 ELITE') ||
        combined.contains('V81') ||
        combined.contains('ONEPLUS 15') ||
        combined.contains('PLK110') ||
        combined.contains('CPH2747');
  }

  String get hardwareHeadline {
    final m = [manufacturer, model].where((e) => e.isNotEmpty).join(' ').trim();
    final soc = rwkvSocName.isNotEmpty
        ? rwkvSocName
        : (socModel.isNotEmpty && socModel != 'unknown' ? socModel : platform);
    final htp = htpArch.isNotEmpty ? ' · HTP $htpArch' : '';
    final ram = ramGb > 0 ? ' · ${ramGb.toStringAsFixed(0)} GB' : '';
    return '${m.isEmpty ? "当前设备" : m} ($soc$htp$ram)';
  }
}

class ServerProbeResult {
  const ServerProbeResult({
    required this.ok,
    this.message = '',
    this.protocol = '',
    this.modelName = '',
    this.quantized = false,
    this.vramUsedMib = 0.0,
    this.ttsBackend = '',
    this.ttsSize = '',
    this.ttsChunkSize = 0,
    this.busy = false,
    this.authRequired = false,
    this.voiceCount = 0,
    this.latencyMs = 0,
  });

  final bool ok;
  final String message;
  final String protocol;
  final String modelName;
  final bool quantized;
  final double vramUsedMib;
  final String ttsBackend;
  final String ttsSize;
  final int ttsChunkSize;
  final bool busy;
  final bool authRequired;
  final int voiceCount;
  final int latencyMs;
}
