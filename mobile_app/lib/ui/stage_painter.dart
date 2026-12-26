import 'dart:math';

import 'package:material_ui/material_ui.dart';

import '../models/duplex_models.dart';

/// Isolated repaint controller for the 60/120fps visual stage so canvas animations
/// never trigger whole-page `StatefulWidget.setState` rebuilds.
class StageVisualController extends ChangeNotifier {
  double timeSec = 0.0;
  StageVisualMode mode = StageVisualMode.idle;
  bool showWaveform = false;
  double userLevel = 0.0;
  double aiLevel = 0.0;
  List<double> userWave = List<double>.filled(32, 0.0);
  List<double> aiWave = List<double>.filled(32, 0.0);
  Color voiceAccent = const Color(0xFFFF7EB6);
  double bargeFlash = 0.0;

  void notify() {
    notifyListeners();
  }
}

/// Full-Duplex Visual Stage driven by [StageVisualController]:
/// - Mode A: Fluid Organic Reactive Orb (inspired by Moshi / GPT-4o Realtime / Gemini Live)
/// - Mode B: Mirrored Dual-Track Live Oscilloscope (YOU 16 kHz cyan / AI 24 kHz character-tinted)
class DuplexStagePainter extends CustomPainter {
  DuplexStagePainter({
    required this.controller,
  }) : super(repaint: controller);

  final StageVisualController controller;

  @override
  void paint(Canvas canvas, Size size) {
    if (controller.showWaveform) {
      _paintWaveform(canvas, size);
    } else {
      _paintOrb(canvas, size);
    }
  }

  Color _primaryColor() {
    final mode = controller.mode;
    if (controller.bargeFlash > 0.1 || mode == StageVisualMode.barge) {
      return const Color(0xFFFF5C77);
    }
    return switch (mode) {
      StageVisualMode.idle => const Color(0xFF4F8CFF),
      StageVisualMode.listening => const Color(0xFF38BDF8),
      StageVisualMode.thinking => const Color(0xFFA78BFA),
      StageVisualMode.speaking => controller.voiceAccent,
      StageVisualMode.overlap => const Color(0xFFF59E0B),
      StageVisualMode.barge => const Color(0xFFFF5C77),
    };
  }

  Color _secondaryColor() {
    return switch (controller.mode) {
      StageVisualMode.idle => const Color(0xFF2DD4BF),
      StageVisualMode.listening => const Color(0xFF22D3EE),
      StageVisualMode.thinking => const Color(0xFF60A5FA),
      StageVisualMode.speaking => const Color(0xFF34D399),
      StageVisualMode.overlap => const Color(0xFF38BDF8),
      StageVisualMode.barge => const Color(0xFFFB7185),
    };
  }

  void _paintOrb(Canvas canvas, Size size) {
    final timeSec = controller.timeSec;
    final mode = controller.mode;
    final bargeFlash = controller.bargeFlash;
    final center = Offset(size.width / 2, size.height / 2);
    final energy = max(controller.userLevel, controller.aiLevel).clamp(0.0, 1.0);
    final baseR = min(size.width, size.height) * 0.255 + energy * 18.0;
    final c1 = _primaryColor();
    final c2 = _secondaryColor();

    // Soft ambient radial halo
    final haloPaint = Paint()
      ..shader = RadialGradient(
        colors: [
          c1.withValues(alpha: 0.34 + energy * 0.22),
          c2.withValues(alpha: 0.14),
          Colors.transparent,
        ],
        stops: const [0.0, 0.55, 1.0],
      ).createShader(Rect.fromCircle(center: center, radius: baseR * 2.15));
    canvas.drawCircle(center, baseR * 2.15, haloPaint);

    // Overlap dual-field outer ring
    if (mode == StageVisualMode.overlap) {
      final dualPaint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.0
        ..color = const Color(0xFF38BDF8).withValues(alpha: 0.55);
      canvas.drawCircle(center, baseR * 1.42 + sin(timeSec * 5) * 4, dualPaint);
    }

    // Thinking orbital dashed arc
    if (mode == StageVisualMode.thinking) {
      final orbitPaint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.2
        ..strokeCap = StrokeCap.round
        ..color = c1.withValues(alpha: 0.72);
      final orbitRect = Rect.fromCircle(center: center, radius: baseR * 1.38);
      for (var i = 0; i < 3; i++) {
        final start = timeSec * 2.3 + i * (2 * pi / 3);
        canvas.drawArc(orbitRect, start, 1.05, false, orbitPaint);
      }
    }

    // Barge-in shockwave ring
    if (bargeFlash > 0.02) {
      final shockR = baseR * (1.1 + (1.0 - bargeFlash) * 1.15);
      final shockPaint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3.0 * bargeFlash
        ..color = const Color(0xFFFF5C77).withValues(alpha: bargeFlash * 0.85);
      canvas.drawCircle(center, shockR, shockPaint);
    }

    // 3-harmonic organic morphing blob
    final path = Path();
    const steps = 72;
    for (var i = 0; i <= steps; i++) {
      final theta = (i / steps) * 2 * pi;
      final wobble = (0.045 + energy * 0.13) *
          (sin(theta * 3 + timeSec * 2.8) * 0.55 +
              cos(theta * 5 - timeSec * 2.1) * 0.30 +
              sin(theta * 2 + timeSec * 4.2) * 0.15);
      final r = baseR * (1.0 + wobble);
      final pt = Offset(center.dx + cos(theta) * r, center.dy + sin(theta) * r);
      if (i == 0) {
        path.moveTo(pt.dx, pt.dy);
      } else {
        path.lineTo(pt.dx, pt.dy);
      }
    }
    path.close();

    final orbPaint = Paint()
      ..shader = RadialGradient(
        center: Alignment(cos(timeSec) * 0.25, sin(timeSec * 0.8) * 0.25),
        colors: [
          Colors.white.withValues(alpha: 0.90),
          c1.withValues(alpha: 0.92),
          c2.withValues(alpha: 0.78),
        ],
        stops: const [0.0, 0.52, 1.0],
      ).createShader(Rect.fromCircle(center: center, radius: baseR * 1.25));
    canvas.drawPath(path, orbPaint);

    // Subtle specular glass rim
    final rimPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.4
      ..color = Colors.white.withValues(alpha: 0.28);
    canvas.drawPath(path, rimPaint);
  }

  void _paintWaveform(Canvas canvas, Size size) {
    final midY = size.height / 2;
    const padX = 14.0;
    final usableW = max(1.0, size.width - padX * 2);
    final maxAmp = size.height * 0.38;

    // Center axis hairline
    final axisPaint = Paint()
      ..color = Colors.white.withValues(alpha: 0.14)
      ..strokeWidth = 1.0;
    canvas.drawLine(Offset(padX, midY), Offset(size.width - padX, midY), axisPaint);

    // Upper track: YOU · 16 kHz (cyan)
    _drawTrackBars(
      canvas: canvas,
      bins: controller.userWave,
      padX: padX,
      usableW: usableW,
      midY: midY,
      maxAmp: maxAmp,
      direction: -1,
      color: const Color(0xFF38BDF8),
      fallbackLevel: controller.userLevel,
    );

    // Lower track: AI · 24 kHz (character accent)
    _drawTrackBars(
      canvas: canvas,
      bins: controller.aiWave,
      padX: padX,
      usableW: usableW,
      midY: midY,
      maxAmp: maxAmp,
      direction: 1,
      color: controller.bargeFlash > 0.1 ? const Color(0xFFFF5C77) : controller.voiceAccent,
      fallbackLevel: controller.aiLevel,
    );
  }

  void _drawTrackBars({
    required Canvas canvas,
    required List<double> bins,
    required double padX,
    required double usableW,
    required double midY,
    required double maxAmp,
    required int direction,
    required Color color,
    required double fallbackLevel,
  }) {
    final timeSec = controller.timeSec;
    final count = bins.isNotEmpty ? bins.length : 32;
    final step = usableW / count;
    final barW = max(2.2, step * 0.56);

    final paint = Paint()
      ..color = color.withValues(alpha: 0.88)
      ..strokeCap = StrokeCap.round
      ..strokeWidth = barW;

    for (var i = 0; i < count; i++) {
      final raw = i < bins.length ? bins[i] : 0.0;
      final breath = 0.04 * (0.5 + 0.5 * sin(timeSec * 3.0 + i * 0.35));
      final v = max(raw, fallbackLevel * 0.45).clamp(0.0, 1.0);
      final h = max(3.0, (v * 0.92 + breath) * maxAmp);
      final x = padX + (i + 0.5) * step;
      canvas.drawLine(
        Offset(x, midY + direction * 3.5),
        Offset(x, midY + direction * (3.5 + h)),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant DuplexStagePainter oldDelegate) =>
      oldDelegate.controller != controller;
}
