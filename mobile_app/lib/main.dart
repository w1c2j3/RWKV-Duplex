import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'ui/duplex_home.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setSystemUIOverlayStyle(
    const SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      statusBarIconBrightness: Brightness.light,
      systemNavigationBarColor: Color(0xFF0D1220),
      systemNavigationBarIconBrightness: Brightness.light,
    ),
  );
  runApp(const RwkvDuplexApp());
}

class RwkvDuplexApp extends StatelessWidget {
  const RwkvDuplexApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'RWKV-7 全双工语音',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF38BDF8),
          brightness: Brightness.dark,
          surface: const Color(0xFF0D1220),
        ),
        scaffoldBackgroundColor: const Color(0xFF070A12),
      ),
      home: const DuplexHomePage(),
    );
  }
}
