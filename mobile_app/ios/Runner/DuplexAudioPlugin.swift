import AVFoundation
import Flutter
import UIKit

/// Hardware-AEC Full-Duplex Audio Plugin for iOS using AVAudioSession(.voiceChat) + VoiceProcessingIO.
class DuplexAudioPlugin: NSObject, FlutterPlugin {
  static let methodChannelName = "com.rwkv.duplex/audio"
  static let micChannelName = "com.rwkv.duplex/mic_pcm"
  static let playbackChannelName = "com.rwkv.duplex/playback_events"

  private var micSink: FlutterEventSink?
  private var playbackSink: FlutterEventSink?
  private var engine: AVAudioEngine?
  private var playerNode: AVAudioPlayerNode?
  private var playbackFormat: AVAudioFormat?
  private var muted = false
  private var generation = 0
  private var captureAccum = [Int16]()

  static func register(with registrar: FlutterPluginRegistrar) {
    let instance = DuplexAudioPlugin()
    let method = FlutterMethodChannel(name: methodChannelName, binaryMessenger: registrar.messenger())
    registrar.addMethodCallDelegate(instance, channel: method)

    let micEvents = FlutterEventChannel(name: micChannelName, binaryMessenger: registrar.messenger())
    micEvents.setStreamHandler(SimpleStreamHandler(
      onListenCb: { sink in instance.micSink = sink },
      onCancelCb: { instance.micSink = nil }
    ))

    let playEvents = FlutterEventChannel(name: playbackChannelName, binaryMessenger: registrar.messenger())
    playEvents.setStreamHandler(SimpleStreamHandler(
      onListenCb: { sink in instance.playbackSink = sink },
      onCancelCb: { instance.playbackSink = nil }
    ))
  }

  func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case "getDeviceInfo":
      let ramGb = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
      result([
        "platform": "ios",
        "manufacturer": "Apple",
        "model": UIDevice.current.model,
        "device": UIDevice.current.systemVersion,
        "socModel": "Apple Silicon",
        "socManufacturer": "Apple",
        "sdkInt": 0,
        "ramGb": (ramGb * 10.0).rounded() / 10.0,
        "aecAvailable": true,
        "nsAvailable": true,
        "agcAvailable": true,
        "aecActive": engine != nil,
        "nsActive": engine != nil,
        "agcActive": engine != nil,
      ])
    case "hasMicPermission":
      result(AVAudioSession.sharedInstance().recordPermission == .granted)
    case "requestMicPermission":
      AVAudioSession.sharedInstance().requestRecordPermission { granted in
        DispatchQueue.main.async { result(granted) }
      }
    case "startAudio":
      do {
        try startEngine()
        result(["aecActive": true])
      } catch {
        result(FlutterError(code: "IOS_AUDIO_ERR", message: error.localizedDescription, details: nil))
      }
    case "stopAudio":
      stopEngine()
      result(true)
    case "playChunk":
      if let args = call.arguments as? [String: Any],
         let data = args["pcm"] as? FlutterStandardTypedData {
        let turnId = args["turnId"] as? Int ?? 0
        let index = args["index"] as? Int ?? 0
        let isLast = args["isLast"] as? Bool ?? true
        let sampleRate = args["sampleRate"] as? Int ?? 24000
        enqueuePlayback(bytes: data.data, turnId: turnId, index: index, isLast: isLast, sampleRate: sampleRate)
      }
      result(true)
    case "flush":
      generation += 1
      playerNode?.stop()
      playerNode?.play()
      result(true)
    case "setGain":
      if let args = call.arguments as? [String: Any], let g = args["gain"] as? Double {
        playerNode?.volume = Float(max(0.05, min(1.5, g)))
      }
      result(true)
    case "setMuted":
      if let args = call.arguments as? [String: Any] {
        muted = args["muted"] as? Bool ?? false
      }
      result(true)
    case "setSpeakerphone":
      if let args = call.arguments as? [String: Any], let on = args["enabled"] as? Bool {
        try? AVAudioSession.sharedInstance().overrideOutputAudioPort(on ? .speaker : .none)
      }
      result(true)
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private func startEngine() throws {
    if engine != nil { return }
    let session = AVAudioSession.sharedInstance()
    try session.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker, .allowBluetooth])
    try session.setPreferredSampleRate(24000)
    try session.setPreferredIOBufferDuration(0.02)
    try session.setActive(true)

    let eng = AVAudioEngine()
    try? eng.inputNode.setVoiceProcessingEnabled(true)
    let player = AVAudioPlayerNode()
    let fmt24 = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24000, channels: 1, interleaved: false)!
    eng.attach(player)
    eng.connect(player, to: eng.mainMixerNode, format: fmt24)

    let inputNode = eng.inputNode
    let inFmt = inputNode.outputFormat(forBus: 0)
    let targetFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    let converter = AVAudioConverter(from: inFmt, to: targetFmt)

    inputNode.installTap(onBus: 0, bufferSize: 1024, format: inFmt) { [weak self] buffer, _ in
      guard let self = self, let converter = converter else { return }
      let ratio = 16000.0 / inFmt.sampleRate
      let cap = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
      guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: cap) else { return }
      var consumed = false
      converter.convert(to: outBuf, error: nil) { _, outStatus in
        if consumed {
          outStatus.pointee = .noDataNow
          return nil
        }
        consumed = true
        outStatus.pointee = .haveData
        return buffer
      }
      if let ptr = outBuf.int16ChannelData?[0] {
        let count = Int(outBuf.frameLength)
        for i in 0..<count {
          self.captureAccum.append(self.muted ? 0 : ptr[i])
        }
        while self.captureAccum.count >= 1280 {
          let frame = Array(self.captureAccum.prefix(1280))
          self.captureAccum.removeFirst(1280)
          var sumSq = 0.0
          for s in frame {
            let v = Double(s) / 32768.0
            sumSq += v * v
          }
          let rms = sqrt(sumSq / 1280.0)
          let bytes = frame.withUnsafeBufferPointer { Data(buffer: $0) }
          DispatchQueue.main.async {
            self.micSink?(["pcm": FlutterStandardTypedData(bytes: bytes), "rms": rms, "wave": [Double](repeating: rms, count: 32)])
          }
        }
      }
    }

    try eng.start()
    player.play()
    engine = eng
    playerNode = player
    playbackFormat = fmt24
  }

  private func stopEngine() {
    generation += 1
    engine?.inputNode.removeTap(onBus: 0)
    playerNode?.stop()
    engine?.stop()
    engine = nil
    playerNode = nil
    captureAccum.removeAll()
  }

  private func enqueuePlayback(bytes: Data, turnId: Int, index: Int, isLast: Bool, sampleRate: Int) {
    guard let player = playerNode, let fmt = playbackFormat else { return }
    let inCount = bytes.count / 2
    guard inCount > 0 else { return }
    var ints = [Int16](repeating: 0, count: inCount)
    _ = ints.withUnsafeMutableBytes { bytes.copyBytes(to: $0) }
    let outCount = sampleRate == 24000 ? inCount : max(1, (inCount * 24000) / max(1, sampleRate))
    guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(outCount)) else { return }
    buf.frameLength = AVAudioFrameCount(outCount)
    if let dst = buf.floatChannelData?[0] {
      let ratio = Double(sampleRate) / 24000.0
      for i in 0..<outCount {
        let pos = Double(i) * ratio
        let idx = min(inCount - 1, Int(pos))
        dst[i] = Float(ints[idx]) / 32768.0
      }
    }
    let gen = generation
    player.scheduleBuffer(buf) { [weak self] in
      guard let self = self, isLast, self.generation == gen else { return }
      DispatchQueue.main.async {
        self.playbackSink?(["type": "played", "turnId": turnId, "index": index])
      }
    }
  }
}

private class SimpleStreamHandler: NSObject, FlutterStreamHandler {
  let onListenCb: (FlutterEventSink?) -> Void
  let onCancelCb: () -> Void
  init(onListenCb: @escaping (FlutterEventSink?) -> Void, onCancelCb: @escaping () -> Void) {
    self.onListenCb = onListenCb
    self.onCancelCb = onCancelCb
  }
  func onListen(withArguments arguments: Any?, eventSink events: @escaping FlutterEventSink) -> FlutterError? {
    onListenCb(events)
    return nil
  }
  func onCancel(withArguments arguments: Any?) -> FlutterError? {
    onCancelCb()
    return nil
  }
}
