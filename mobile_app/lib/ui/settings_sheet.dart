import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../models/duplex_models.dart';
import '../services/cloud_engine.dart';
import '../services/local_model_manager.dart';

class DuplexSettingsResult {
  const DuplexSettingsResult({
    required this.serverUrl,
    required this.authToken,
    this.preferredModelPath,
  });

  final String serverUrl;
  final String authToken;
  final String? preferredModelPath;
}

class DuplexSettingsSheet extends StatefulWidget {
  const DuplexSettingsSheet({
    super.key,
    required this.initialServerUrl,
    required this.initialAuthToken,
    required this.deviceInfo,
    required this.modelManager,
    this.initialPreferredModelPath,
  });

  final String initialServerUrl;
  final String initialAuthToken;
  final DuplexDeviceInfo deviceInfo;
  final LocalModelManager modelManager;
  final String? initialPreferredModelPath;

  @override
  State<DuplexSettingsSheet> createState() => _DuplexSettingsSheetState();
}

class _DuplexSettingsSheetState extends State<DuplexSettingsSheet> {
  late final TextEditingController _urlCtrl;
  late final TextEditingController _tokenCtrl;

  ServerProbeResult? _probe;
  bool _probing = false;
  LocalModelInventory? _inventory;
  String? _selectedModelPath;

  StreamSubscription<BundleSyncProgress>? _syncSub;
  BundleSyncProgress? _syncProgress;
  bool _syncing = false;

  @override
  void initState() {
    super.initState();
    _urlCtrl = TextEditingController(text: widget.initialServerUrl);
    _tokenCtrl = TextEditingController(text: widget.initialAuthToken);
    _selectedModelPath = widget.initialPreferredModelPath;
    _refreshInventory();
  }

  @override
  void dispose() {
    if (_syncing) {
      widget.modelManager.cancelActiveSync();
    }
    _syncSub?.cancel();
    _urlCtrl.dispose();
    _tokenCtrl.dispose();
    super.dispose();
  }

  Future<void> _refreshInventory() async {
    final inv = await widget.modelManager.scan();
    if (!mounted) return;
    setState(() {
      _inventory = inv;
      _selectedModelPath ??= inv.pickPreferredWeight()?.path;
    });
  }

  Future<void> _runProbe() async {
    setState(() {
      _probing = true;
      _probe = null;
    });
    final res = await CloudDuplexEngine.probeServer(
      _urlCtrl.text,
      authToken: _tokenCtrl.text,
    );
    if (!mounted) return;
    setState(() {
      _probing = false;
      _probe = res;
    });
  }

  void _startLanBundleSync() {
    if (_syncing) return;
    setState(() {
      _syncing = true;
      _syncProgress = const BundleSyncProgress(
        currentFile: '正在请求 manifest.json…',
        completedFiles: 0,
        totalFiles: 0,
        downloadedBytes: 0,
        totalBytes: 0,
      );
    });
    _syncSub?.cancel();
    _syncSub = widget.modelManager
        .syncBundleFromServer(
          serverUrl: _urlCtrl.text,
          authToken: _tokenCtrl.text,
        )
        .listen(
      (progress) {
        if (!mounted) return;
        setState(() {
          _syncProgress = progress;
          if (progress.done) {
            _syncing = false;
          }
        });
        if (progress.done && progress.error == null) {
          _refreshInventory();
        }
      },
      onDone: () {
        if (!mounted) return;
        setState(() => _syncing = false);
      },
    );
  }

  Future<void> _cancelLanBundleSync() async {
    if (!_syncing) return;
    widget.modelManager.cancelActiveSync();
    await _syncSub?.cancel();
    _syncSub = null;
    if (!mounted) return;
    setState(() {
      _syncing = false;
      _syncProgress = const BundleSyncProgress(
        currentFile: '已取消同步',
        completedFiles: 0,
        totalFiles: 0,
        downloadedBytes: 0,
        totalBytes: 0,
        done: true,
        cancelled: true,
        error: '已取消离线包同步，未完成临时文件已清理',
      );
    });
  }

  @override
  Widget build(BuildContext context) {
    final inv = _inventory;
    final dev = widget.deviceInfo;

    return DraggableScrollableSheet(
      initialChildSize: 0.86,
      minChildSize: 0.55,
      maxChildSize: 0.95,
      expand: false,
      builder: (context, scrollCtrl) {
        return Container(
          decoration: const BoxDecoration(
            color: Color(0xFF101522),
            borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
            border: Border(top: BorderSide(color: Color(0x26FFFFFF))),
          ),
          child: Column(
            children: [
              const SizedBox(height: 10),
              Container(
                width: 42,
                height: 4,
                decoration: BoxDecoration(
                  color: Colors.white24,
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 14, 16, 10),
                child: Row(
                  children: [
                    const Icon(Icons.tune_rounded, color: Color(0xFF56B4FF), size: 22),
                    const SizedBox(width: 10),
                    const Expanded(
                      child: Text(
                        '双模连接与离线模型管理',
                        style: TextStyle(fontSize: 17, fontWeight: FontWeight.w600, color: Colors.white),
                      ),
                    ),
                    TextButton.icon(
                      onPressed: () {
                        Navigator.of(context).pop(DuplexSettingsResult(
                          serverUrl: _urlCtrl.text.trim(),
                          authToken: _tokenCtrl.text.trim(),
                          preferredModelPath: _selectedModelPath,
                        ));
                      },
                      icon: const Icon(Icons.check_rounded, size: 18),
                      label: const Text('保存'),
                    ),
                  ],
                ),
              ),
              const Divider(height: 1, color: Color(0x1FFFFFFF)),
              Expanded(
                child: ListView(
                  controller: scrollCtrl,
                  padding: const EdgeInsets.fromLTRB(18, 16, 18, 28),
                  children: [
                    // 1. Hardware & OnePlus 15 NPU Card
                    _SectionCard(
                      title: '本机硬件与端侧加速',
                      icon: Icons.memory_rounded,
                      trailing: dev.isOnePlus15OrSM8850
                          ? const _PillBadge(text: '骁龙旗舰 NPU 就绪', color: Color(0xFF34D399))
                          : null,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            dev.hardwareHeadline,
                            style: const TextStyle(color: Colors.white, fontSize: 13.5, fontWeight: FontWeight.w500),
                          ),
                          const SizedBox(height: 8),
                          Wrap(
                            spacing: 8,
                            runSpacing: 6,
                            children: [
                              _PillBadge(
                                text: dev.aecAvailable ? '硬件 AEC 回声消除: 支持' : '硬件 AEC: 未知/仿真',
                                color: dev.aecAvailable ? const Color(0xFF38BDF8) : Colors.white54,
                              ),
                              if (dev.htpArch.isNotEmpty)
                                _PillBadge(text: 'Hexagon HTP ${dev.htpArch}', color: const Color(0xFFA78BFA)),
                              if (dev.rwkvBackends.isNotEmpty)
                                _PillBadge(text: '后端: ${dev.rwkvBackends}', color: const Color(0xFF64E8B6)),
                            ],
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 14),

                    // 2. Cloud / LAN Server Config
                    _SectionCard(
                      title: '云端 / 局域网全双工服务端',
                      icon: Icons.cloud_sync_rounded,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          TextField(
                            controller: _urlCtrl,
                            style: const TextStyle(color: Colors.white, fontSize: 14),
                            decoration: _inputDeco(
                              label: '服务地址 (如 http://192.168.1.100:8765)',
                              hint: '支持局域网 IP、Tailscale 或公网 WSS 域名',
                            ),
                          ),
                          const SizedBox(height: 10),
                          TextField(
                            controller: _tokenCtrl,
                            obscureText: true,
                            style: const TextStyle(color: Colors.white, fontSize: 14),
                            decoration: _inputDeco(
                              label: '访问 Token (可选，与 --token 一致)',
                              hint: '未设置时留空即可',
                            ),
                          ),
                          const SizedBox(height: 12),
                          Row(
                            children: [
                              FilledButton.tonalIcon(
                                onPressed: _probing ? null : _runProbe,
                                icon: _probing
                                    ? const SizedBox(
                                        width: 14,
                                        height: 14,
                                        child: CircularProgressIndicator(strokeWidth: 2),
                                      )
                                    : const Icon(Icons.wifi_tethering_rounded, size: 17),
                                label: Text(_probing ? '探测中…' : '一键测试连接'),
                              ),
                              const SizedBox(width: 10),
                              if (_probe != null)
                                Expanded(
                                  child: Text(
                                    _probe!.message,
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      color: _probe!.ok ? const Color(0xFF34D399) : const Color(0xFFFF7A90),
                                    ),
                                  ),
                                ),
                            ],
                          ),
                          if (_probe != null && _probe!.ok) ...[
                            const SizedBox(height: 10),
                            Wrap(
                              spacing: 6,
                              runSpacing: 6,
                              children: [
                                _PillBadge(
                                  text: _probe!.modelName.isEmpty ? 'RWKV-7' : _probe!.modelName,
                                  color: const Color(0xFF56B4FF),
                                ),
                                if (_probe!.vramUsedMib > 0)
                                  _PillBadge(
                                    text: '显存 ${(_probe!.vramUsedMib / 1024).toStringAsFixed(2)} GiB',
                                    color: const Color(0xFF34D399),
                                  ),
                                _PillBadge(
                                  text: 'TTS: ${_probe!.ttsBackend} ${_probe!.ttsSize}',
                                  color: const Color(0xFFC07BFF),
                                ),
                                _PillBadge(text: '${_probe!.voiceCount} 个内置角色声线', color: const Color(0xFFFFD166)),
                              ],
                            ),
                          ],
                        ],
                      ),
                    ),
                    const SizedBox(height: 14),

                    // 3. Offline Local Models & LAN Bundle Sync
                    _SectionCard(
                      title: '本地完全离线资源 (SenseVoice + RWKV-7 + ZipVoice)',
                      icon: Icons.offline_bolt_rounded,
                      trailing: IconButton(
                        tooltip: '重新扫描本机目录',
                        onPressed: _refreshInventory,
                        icon: const Icon(Icons.refresh_rounded, size: 18, color: Colors.white70),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          if (inv != null) ...[
                            Wrap(
                              spacing: 8,
                              runSpacing: 6,
                              children: [
                                _PillBadge(
                                  text: 'RWKV 权重: ${inv.rwkvWeights.length} 个',
                                  color: inv.hasRwkvWeight ? const Color(0xFF34D399) : const Color(0xFFF59E0B),
                                ),
                                _PillBadge(
                                  text: inv.hasTokenizer ? '词表已就绪' : '缺少词表',
                                  color: inv.hasTokenizer ? const Color(0xFF34D399) : const Color(0xFFF59E0B),
                                ),
                                _PillBadge(
                                  text: 'SenseVoice INT8: ${inv.senseVoiceReady ? "已就绪" : "未同步"}',
                                  color: inv.senseVoiceReady ? const Color(0xFF34D399) : Colors.white54,
                                ),
                                _PillBadge(
                                  text: 'ZipVoice INT8: ${inv.zipVoiceReady ? "已就绪" : "未同步"}',
                                  color: inv.zipVoiceReady ? const Color(0xFFA78BFA) : Colors.white54,
                                ),
                                _PillBadge(
                                  text: '角色锚点: ${inv.voiceAnchorPaths.length}/8',
                                  color: inv.voiceAnchorPaths.length == 8 ? const Color(0xFFFF7EB6) : Colors.white54,
                                ),
                                _PillBadge(
                                  text: '投影器 ONNX: ${inv.projectorsReady ? "已就绪" : "未同步"}',
                                  color: inv.projectorsReady ? const Color(0xFF38BDF8) : Colors.white54,
                                ),
                              ],
                            ),
                            const SizedBox(height: 10),
                            if (inv.rwkvWeights.isNotEmpty) ...[
                              const Text(
                                '选择本地推理权重（一加 15 优先 QNN .so，缺少 QNN 运行库时自动回退 .gguf）：',
                                style: TextStyle(fontSize: 12, color: Colors.white70),
                              ),
                              const SizedBox(height: 6),
                              for (final w in inv.rwkvWeights)
                                InkWell(
                                  onTap: () => setState(() => _selectedModelPath = w.path),
                                  borderRadius: BorderRadius.circular(10),
                                  child: Container(
                                    margin: const EdgeInsets.only(bottom: 6),
                                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                                    decoration: BoxDecoration(
                                      color: _selectedModelPath == w.path
                                          ? const Color(0x2856B4FF)
                                          : const Color(0x0FFFFFFF),
                                      borderRadius: BorderRadius.circular(10),
                                      border: Border.all(
                                        color: _selectedModelPath == w.path
                                            ? const Color(0xFF56B4FF)
                                            : const Color(0x18FFFFFF),
                                      ),
                                    ),
                                    child: Row(
                                      children: [
                                        Icon(
                                          _selectedModelPath == w.path
                                              ? Icons.radio_button_checked_rounded
                                              : Icons.radio_button_off_rounded,
                                          size: 18,
                                          color: _selectedModelPath == w.path
                                              ? const Color(0xFF56B4FF)
                                              : Colors.white38,
                                        ),
                                        const SizedBox(width: 8),
                                        Expanded(
                                          child: Text(
                                            w.name,
                                            style: const TextStyle(color: Colors.white, fontSize: 13),
                                            overflow: TextOverflow.ellipsis,
                                          ),
                                        ),
                                        const SizedBox(width: 6),
                                        _PillBadge(
                                          text: '${w.backendBadge} · ${w.sizeLabel}',
                                          color: const Color(0xFF64E8B6),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                            ] else
                              Container(
                                padding: const EdgeInsets.all(10),
                                decoration: BoxDecoration(
                                  color: const Color(0x16F59E0B),
                                  borderRadius: BorderRadius.circular(10),
                                  border: Border.all(color: const Color(0x40F59E0B)),
                                ),
                                child: Text(
                                  '尚未检测到本地 RWKV-7 权重。你可以先通过下方按钮从局域网一键同步 8声线+SenseVoice/ZipVoice INT8+词表包，并通过 adb push 将 RWKV-7 1.5B (.gguf 或 SM8850 QNN .so) 放入：\n${inv.rootDir}',
                                  style: const TextStyle(fontSize: 12, color: Color(0xFFFFD89B), height: 1.45),
                                ),
                              ),
                          ],
                          const SizedBox(height: 12),
                          Wrap(
                            spacing: 10,
                            runSpacing: 8,
                            crossAxisAlignment: WrapCrossAlignment.center,
                            children: [
                              FilledButton.icon(
                                onPressed: _syncing ? null : _startLanBundleSync,
                                icon: Icon(
                                  _syncing ? Icons.downloading_rounded : Icons.download_for_offline_rounded,
                                  size: 18,
                                ),
                                label: Text(_syncing ? '正在原子同步并校验 SHA-256…' : '从局域网一键同步离线基础包'),
                              ),
                              if (_syncing)
                                OutlinedButton.icon(
                                  onPressed: _cancelLanBundleSync,
                                  icon: const Icon(Icons.cancel_outlined, size: 17, color: Color(0xFFFF7A90)),
                                  label: const Text('取消同步', style: TextStyle(color: Color(0xFFFF7A90))),
                                  style: OutlinedButton.styleFrom(
                                    side: const BorderSide(color: Color(0x66FF7A90)),
                                  ),
                                ),
                            ],
                          ),
                          if (_syncProgress != null) ...[
                            const SizedBox(height: 10),
                            LinearProgressIndicator(
                              value: _syncProgress!.totalBytes > 0 ? _syncProgress!.fraction : null,
                              borderRadius: BorderRadius.circular(6),
                              backgroundColor: Colors.white12,
                              color: _syncProgress!.error != null
                                  ? const Color(0xFFFF5C77)
                                  : const Color(0xFF34D399),
                            ),
                            const SizedBox(height: 6),
                            Text(
                              _syncProgress!.error ??
                                  '${_syncProgress!.currentFile} (${_syncProgress!.completedFiles}/${_syncProgress!.totalFiles} · ${(_syncProgress!.downloadedBytes / (1024 * 1024)).toStringAsFixed(1)} / ${(_syncProgress!.totalBytes / (1024 * 1024)).toStringAsFixed(1)} MB)',
                              style: TextStyle(
                                fontSize: 12,
                                color: _syncProgress!.error != null ? const Color(0xFFFF7A90) : Colors.white70,
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  InputDecoration _inputDeco({required String label, required String hint}) {
    return InputDecoration(
      labelText: label,
      hintText: hint,
      labelStyle: const TextStyle(color: Colors.white70, fontSize: 13),
      hintStyle: const TextStyle(color: Colors.white30, fontSize: 12.5),
      filled: true,
      fillColor: const Color(0x14FFFFFF),
      contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: Color(0x26FFFFFF)),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: Color(0x26FFFFFF)),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: Color(0xFF56B4FF)),
      ),
    );
  }
}

class _SectionCard extends StatelessWidget {
  const _SectionCard({
    required this.title,
    required this.icon,
    required this.child,
    this.trailing,
  });

  final String title;
  final IconData icon;
  final Widget child;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF161D2E),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0x1EFFFFFF)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(icon, size: 17, color: const Color(0xFF56B4FF)),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  title,
                  style: const TextStyle(color: Colors.white, fontSize: 14, fontWeight: FontWeight.w600),
                ),
              ),
              ?trailing,
            ],
          ),
          const SizedBox(height: 12),
          child,
        ],
      ),
    );
  }
}

class _PillBadge extends StatelessWidget {
  const _PillBadge({required this.text, required this.color});

  final String text;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3.5),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: color.withValues(alpha: 0.35)),
      ),
      child: Text(
        text,
        style: TextStyle(color: color, fontSize: 11.5, fontWeight: FontWeight.w500),
      ),
    );
  }
}
