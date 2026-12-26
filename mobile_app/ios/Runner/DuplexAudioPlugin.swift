import AVFoundation
import Flutter
import UIKit

/// Hardware-AEC Full-Duplex Audio Plugin for iOS using AVAudioSession(.voiceChat) + VoiceProcessingIO.
class DuplexAudioPlugin: NSObject, FlutterPlugin {
  static let methodChannelName = "com.rwkv.duplex/audio"
  static let micChannelName = "com.rwkv.duplex/mic_pcm"
  static let playbackChannelName = "com.rwkv.duplex/playback_events"

  private static let captureRate: Double = 16000.0
  private static let playbackRate: Double = 24000.0
  private static let frameSamples: Int = 1280 // 80 ms @ 16 kHz
  private static let sliceSamples24k: Int = 960 // 40 ms @ 24 kHz
  private static let ringCapacity: Int = 1280 * 16
  private static let waveBins: Int = 32

  private let stateLock = NSLock()
  private let audioControlQueue = DispatchQueue(label: "com.rwkv.duplex.ios.audio_ctrl")

  private var micSink: FlutterEventSink?
  private var playbackSink: FlutterEventSink?

  private var engine: AVAudioEngine?
  private var playerNode: AVAudioPlayerNode?
  private var playbackFormat: AVAudioFormat?
  private var playbackConverters = [Int: AVAudioConverter]()

  private var captureEnabled = true
  private var captureTapInstalled = false
  private var voiceProcessingActive = false
  private var muted = false
  private var speakerphonePreferred = true
  private var userForcedSpeakerOverExternal = false
  private var targetGain: Float = 1.0
  private var generation: Int = 0
  private var activeScheduledSlices: Int = 0

  // Fixed-capacity lock-guarded O(1) ring buffer for 16 kHz mic capture
  private var captureRing = [Int16](repeating: 0, count: 1280 * 16)
  private var ringReadIndex: Int = 0
  private var ringCount: Int = 0
  private var gateHoldFrames: Int = 0

  private var notificationTokens = [NSObjectProtocol]()

  static func register(with registrar: FlutterPluginRegistrar) {
    let instance = DuplexAudioPlugin()
    let method = FlutterMethodChannel(name: methodChannelName, binaryMessenger: registrar.messenger())
    registrar.addMethodCallDelegate(instance, channel: method)

    let micEvents = FlutterEventChannel(name: micChannelName, binaryMessenger: registrar.messenger())
    micEvents.setStreamHandler(SimpleStreamHandler(
      onListenCb: { [weak instance] sink in instance?.setMicSink(sink) },
      onCancelCb: { [weak instance] in instance?.setMicSink(nil) }
    ))

    let playEvents = FlutterEventChannel(name: playbackChannelName, binaryMessenger: registrar.messenger())
    playEvents.setStreamHandler(SimpleStreamHandler(
      onListenCb: { [weak instance] sink in instance?.setPlaybackSink(sink) },
      onCancelCb: { [weak instance] in instance?.setPlaybackSink(nil) }
    ))
  }

  deinit {
    stopEngine()
  }

  private func setMicSink(_ sink: FlutterEventSink?) {
    stateLock.lock()
    micSink = sink
    stateLock.unlock()
  }

  private func setPlaybackSink(_ sink: FlutterEventSink?) {
    stateLock.lock()
    playbackSink = sink
    stateLock.unlock()
  }

  private func hasRecordPermission() -> Bool {
    if #available(iOS 17.0, *) {
      return AVAudioApplication.shared.recordPermission == .granted
    } else {
      return AVAudioSession.sharedInstance().recordPermission == .granted
    }
  }

  private func requestRecordPermission(_ completion: @escaping (Bool) -> Void) {
    if #available(iOS 17.0, *) {
      AVAudioApplication.requestRecordPermission { granted in
        DispatchQueue.main.async { completion(granted) }
      }
    } else {
      AVAudioSession.sharedInstance().requestRecordPermission { granted in
        DispatchQueue.main.async { completion(granted) }
      }
    }
  }

  private func hasExternalAudioRoute(_ session: AVAudioSession = AVAudioSession.sharedInstance()) -> Bool {
    let externalTypes: Set<AVAudioSession.Port> = [
      .bluetoothHFP,
      .bluetoothA2DP,
      .bluetoothLE,
      .headphones,
      .headsetMic,
      .usbAudio,
      .carAudio,
      .airPlay,
    ]
    for port in session.currentRoute.outputs where externalTypes.contains(port.portType) {
      return true
    }
    for port in session.currentRoute.inputs where externalTypes.contains(port.portType) {
      return true
    }
    return false
  }

  private func collectDeviceInfo() -> [String: Any] {
    let ramGb = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
    stateLock.lock()
    let engActive = engine?.isRunning == true
    let vpActive = engActive && voiceProcessingActive
    stateLock.unlock()

    return [
      "platform": "ios",
      "manufacturer": "Apple",
      "model": UIDevice.current.model,
      "device": UIDevice.current.systemVersion,
      "socModel": "Apple Silicon",
      "socManufacturer": "Apple",
      "sdkInt": 0,
      "ramGb": (ramGb * 10.0).rounded() / 10.0,
      "externalHeadsetActive": hasExternalAudioRoute(),
      "aecAvailable": true,
      "nsAvailable": true,
      "agcAvailable": true,
      "aecActive": vpActive,
      "nsActive": vpActive,
      "agcActive": vpActive,
    ]
  }

  func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case "getDeviceInfo":
      result(collectDeviceInfo())

    case "hasMicPermission":
      result(hasRecordPermission())

    case "requestMicPermission":
      if hasRecordPermission() {
        result(true)
      } else {
        requestRecordPermission { granted in
          result(granted)
        }
      }

    case "startAudio":
      let args = call.arguments as? [String: Any]
      let enableCapture = args?["enableCapture"] as? Bool ?? true
      do {
        try startEngine(enableCapture: enableCapture)
        result(collectDeviceInfo())
      } catch {
        result(FlutterError(code: "IOS_AUDIO_ERR", message: error.localizedDescription, details: nil))
      }

    case "stopAudio":
      stopEngine()
      result(true)

    case "playChunk":
      if let args = call.arguments as? [String: Any],
         let data = args["pcm"] as? FlutterStandardTypedData,
         !data.data.isEmpty {
        let turnId = args["turnId"] as? Int ?? 0
        let index = args["index"] as? Int ?? 0
        let isLast = args["isLast"] as? Bool ?? true
        let sampleRate = args["sampleRate"] as? Int ?? Int(Self.playbackRate)
        enqueuePlayback(bytes: data.data, turnId: turnId, index: index, isLast: isLast, sampleRate: sampleRate)
      }
      result(true)

    case "flush":
      flushPlayback {
        result(true)
      }

    case "setGain":
      if let args = call.arguments as? [String: Any], let g = args["gain"] as? Double {
        let clamped = Float(max(0.05, min(1.0, g)))
        stateLock.lock()
        targetGain = clamped
        let player = playerNode
        stateLock.unlock()
        player?.volume = clamped
      }
      result(true)

    case "setMuted":
      if let args = call.arguments as? [String: Any] {
        let m = args["muted"] as? Bool ?? false
        stateLock.lock()
        muted = m
        stateLock.unlock()
      }
      result(true)

    case "setSpeakerphone":
      if let args = call.arguments as? [String: Any], let on = args["enabled"] as? Bool {
        stateLock.lock()
        speakerphonePreferred = on
        userForcedSpeakerOverExternal = on
        stateLock.unlock()
        applyOutputRoute()
      }
      result(true)

    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private func applyOutputRoute() {
    let session = AVAudioSession.sharedInstance()
    stateLock.lock()
    let preferSpeaker = speakerphonePreferred
    let forcedSpeaker = userForcedSpeakerOverExternal
    stateLock.unlock()

    // Never override external Bluetooth / wired headphones unless user explicitly forced speaker
    if hasExternalAudioRoute(session) && !forcedSpeaker {
      try? session.overrideOutputAudioPort(.none)
    } else {
      try? session.overrideOutputAudioPort(preferSpeaker ? .speaker : .none)
    }
  }

  private func resetRingBufferLocked() {
    ringReadIndex = 0
    ringCount = 0
    gateHoldFrames = 0
  }

  private func startEngine(enableCapture: Bool) throws {
    stateLock.lock()
    if let existing = engine, existing.isRunning {
      stateLock.unlock()
      return
    }
    stateLock.unlock()

    stopEngine()

    let canCapture = enableCapture && hasRecordPermission()
    let session = AVAudioSession.sharedInstance()
    if canCapture {
      try session.setCategory(
        .playAndRecord,
        mode: .voiceChat,
        options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP]
      )
    } else {
      try session.setCategory(.playback, mode: .spokenAudio, options: [])
    }
    try? session.setPreferredSampleRate(Self.playbackRate)
    try? session.setPreferredIOBufferDuration(0.02)
    try session.setActive(true)

    stateLock.lock()
    captureEnabled = canCapture
    userForcedSpeakerOverExternal = false
    targetGain = 1.0
    activeScheduledSlices = 0
    playbackConverters.removeAll()
    resetRingBufferLocked()
    stateLock.unlock()

    if canCapture {
      applyOutputRoute()
    }

    let eng = AVAudioEngine()
    var vpEnabled = false
    if canCapture {
      do {
        try eng.inputNode.setVoiceProcessingEnabled(true)
        vpEnabled = true
      } catch {
        vpEnabled = false
      }
    }

    let player = AVAudioPlayerNode()
    guard let fmt24 = AVAudioFormat(
      commonFormat: .pcmFormatFloat32,
      sampleRate: Self.playbackRate,
      channels: 1,
      interleaved: false
    ) else {
      throw NSError(domain: "DuplexAudioPlugin", code: -1, userInfo: [NSLocalizedDescriptionKey: "Unable to create 24kHz format"])
    }
    eng.attach(player)
    eng.connect(player, to: eng.mainMixerNode, format: fmt24)

    var tapAdded = false
    if canCapture {
      tapAdded = installCaptureTapIfValid(on: eng)
    }

    eng.prepare()
    try eng.start()
    player.volume = 1.0
    player.play()

    stateLock.lock()
    engine = eng
    playerNode = player
    playbackFormat = fmt24
    captureTapInstalled = tapAdded
    voiceProcessingActive = vpEnabled && tapAdded
    stateLock.unlock()

    registerSessionObservers(for: eng)
  }

  private func installCaptureTapIfValid(on eng: AVAudioEngine) -> Bool {
    let inputNode = eng.inputNode
    let inFmt = inputNode.outputFormat(forBus: 0)
    // Validate hardware input format before installing tap to prevent AVAudioEngine NSException
    guard inFmt.sampleRate > 0, inFmt.channelCount > 0 else {
      return false
    }
    guard let targetFmt = AVAudioFormat(
      commonFormat: .pcmFormatInt16,
      sampleRate: Self.captureRate,
      channels: 1,
      interleaved: true
    ), let converter = AVAudioConverter(from: inFmt, to: targetFmt) else {
      return false
    }

    inputNode.removeTap(onBus: 0)
    inputNode.installTap(onBus: 0, bufferSize: 1024, format: inFmt) { [weak self] buffer, _ in
      guard let self = self else { return }
      let ratio = Self.captureRate / inFmt.sampleRate
      let cap = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
      guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: cap) else { return }

      var consumed = false
      var convErr: NSError?
      converter.convert(to: outBuf, error: &convErr) { _, outStatus in
        if consumed {
          outStatus.pointee = .noDataNow
          return nil
        }
        consumed = true
        outStatus.pointee = .haveData
        return buffer
      }
      if convErr != nil || outBuf.frameLength == 0 {
        return
      }
      guard let ptr = outBuf.int16ChannelData?[0] else { return }
      self.processCapturedSamples(ptr, count: Int(outBuf.frameLength))
    }
    return true
  }

  private func processCapturedSamples(_ ptr: UnsafePointer<Int16>, count: Int) {
    var readyFrames = [[Int16]]()
    var isMutedSnapshot = false

    stateLock.lock()
    isMutedSnapshot = muted
    for i in 0..<count {
      let sample: Int16 = isMutedSnapshot ? 0 : ptr[i]
      if ringCount == Self.ringCapacity {
        // Drop oldest sample on overflow without reallocating
        ringReadIndex = (ringReadIndex + 1) % Self.ringCapacity
        ringCount -= 1
      }
      let writeIdx = (ringReadIndex + ringCount) % Self.ringCapacity
      captureRing[writeIdx] = sample
      ringCount += 1
    }

    while ringCount >= Self.frameSamples {
      var frame = [Int16](repeating: 0, count: Self.frameSamples)
      for j in 0..<Self.frameSamples {
        frame[j] = captureRing[(ringReadIndex + j) % Self.ringCapacity]
      }
      ringReadIndex = (ringReadIndex + Self.frameSamples) % Self.ringCapacity
      ringCount -= Self.frameSamples
      readyFrames.append(frame)
    }
    stateLock.unlock()

    for var frame in readyFrames {
      if isMutedSnapshot {
        stateLock.lock()
        gateHoldFrames = 0
        let sink = micSink
        stateLock.unlock()
        let bytes = frame.withUnsafeBufferPointer { Data(buffer: $0) }
        let zeroWave = [Double](repeating: 0.0, count: Self.waveBins)
        DispatchQueue.main.async {
          sink?(["pcm": FlutterStandardTypedData(bytes: bytes), "rms": 0.0, "wave": zeroWave])
        }
        continue
      }

      var sumSq = 0.0
      for s in frame {
        let v = Double(s) / 32768.0
        sumSq += v * v
      }
      let rms = sqrt(sumSq / Double(Self.frameSamples))

      stateLock.lock()
      if rms >= 0.008 {
        gateHoldFrames = 3
      } else if gateHoldFrames > 0 {
        gateHoldFrames -= 1
      } else {
        for i in 0..<Self.frameSamples {
          frame[i] = Int16((Float(frame[i]) * 0.18).rounded())
        }
      }
      let sink = micSink
      stateLock.unlock()

      let wave = Self.computeWaveBinsInt16(frame)
      let bytes = frame.withUnsafeBufferPointer { Data(buffer: $0) }
      DispatchQueue.main.async {
        sink?(["pcm": FlutterStandardTypedData(bytes: bytes), "rms": rms, "wave": wave])
      }
    }
  }

  private func registerSessionObservers(for eng: AVAudioEngine) {
    removeSessionObservers()
    let center = NotificationCenter.default

    let interruptionToken = center.addObserver(
      forName: AVAudioSession.interruptionNotification,
      object: AVAudioSession.sharedInstance(),
      queue: .main
    ) { [weak self] note in
      self?.handleAudioInterruption(note)
    }

    let routeToken = center.addObserver(
      forName: AVAudioSession.routeChangeNotification,
      object: AVAudioSession.sharedInstance(),
      queue: .main
    ) { [weak self] note in
      self?.handleRouteChange(note)
    }

    let configToken = center.addObserver(
      forName: .AVAudioEngineConfigurationChange,
      object: eng,
      queue: .main
    ) { [weak self] _ in
      self?.handleEngineConfigurationChange()
    }

    notificationTokens = [interruptionToken, routeToken, configToken]
  }

  private func removeSessionObservers() {
    let center = NotificationCenter.default
    for token in notificationTokens {
      center.removeObserver(token)
    }
    notificationTokens.removeAll()
  }

  private func handleAudioInterruption(_ notification: Notification) {
    guard let info = notification.userInfo,
          let rawType = info[AVAudioSessionInterruptionTypeKey] as? UInt,
          let type = AVAudioSession.InterruptionType(rawValue: rawType) else {
      return
    }

    switch type {
    case .began:
      stateLock.lock()
      let player = playerNode
      stateLock.unlock()
      player?.pause()

    case .ended:
      stateLock.lock()
      let eng = engine
      let player = playerNode
      let gain = targetGain
      stateLock.unlock()
      guard let eng = eng else { return }
      try? AVAudioSession.sharedInstance().setActive(true)
      applyOutputRoute()
      if !eng.isRunning {
        try? eng.start()
      }
      player?.volume = gain
      player?.play()

    @unknown default:
      break
    }
  }

  private func handleRouteChange(_ notification: Notification) {
    if let info = notification.userInfo,
       let rawReason = info[AVAudioSessionRouteChangeReasonKey] as? UInt,
       let reason = AVAudioSession.RouteChangeReason(rawValue: rawReason),
       reason == .newDeviceAvailable {
      stateLock.lock()
      userForcedSpeakerOverExternal = false
      stateLock.unlock()
    }
    applyOutputRoute()
  }

  private func handleEngineConfigurationChange() {
    stateLock.lock()
    guard let eng = engine else {
      stateLock.unlock()
      return
    }
    let wantCapture = captureEnabled
    let hadTap = captureTapInstalled
    let player = playerNode
    let gain = targetGain
    stateLock.unlock()

    if hadTap {
      eng.inputNode.removeTap(onBus: 0)
    }
    var tapReinstalled = false
    if wantCapture {
      tapReinstalled = installCaptureTapIfValid(on: eng)
    }
    applyOutputRoute()
    if !eng.isRunning {
      try? eng.start()
    }
    player?.volume = gain
    player?.play()

    stateLock.lock()
    captureTapInstalled = tapReinstalled
    stateLock.unlock()
  }

  private func stopEngine() {
    removeSessionObservers()

    stateLock.lock()
    generation += 1
    let eng = engine
    let player = playerNode
    let hadTap = captureTapInstalled
    engine = nil
    playerNode = nil
    playbackFormat = nil
    captureTapInstalled = false
    voiceProcessingActive = false
    activeScheduledSlices = 0
    playbackConverters.removeAll()
    resetRingBufferLocked()
    stateLock.unlock()

    if hadTap {
      eng?.inputNode.removeTap(onBus: 0)
    }
    player?.stop()
    eng?.stop()
    try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
  }

  private func flushPlayback(completion: @escaping () -> Void) {
    stateLock.lock()
    generation += 1
    activeScheduledSlices = 0
    let player = playerNode
    let restoreGain = targetGain
    for conv in playbackConverters.values {
      conv.reset()
    }
    let sink = playbackSink
    stateLock.unlock()

    DispatchQueue.main.async {
      sink?(["type": "ai_level", "rms": 0.0, "wave": [Double](repeating: 0.0, count: Self.waveBins)])
    }

    guard let player = player else {
      completion()
      return
    }

    audioControlQueue.async {
      if player.isPlaying {
        let startVol = max(0.0, min(1.0, player.volume))
        if startVol > 0.01 {
          let steps = 4
          for s in 1...steps {
            let frac = Float(steps - s) / Float(steps)
            player.volume = startVol * frac
            Thread.sleep(forTimeInterval: 0.005)
          }
        }
      }
      player.stop()
      player.volume = restoreGain
      player.play()
      DispatchQueue.main.async {
        completion()
      }
    }
  }

  private func convertTo24kFloatBuffer(bytes: Data, sampleRate: Int, outFormat: AVAudioFormat) -> AVAudioPCMBuffer? {
    let inCount = bytes.count / 2
    guard inCount > 0, sampleRate > 0 else { return nil }

    if sampleRate == Int(Self.playbackRate) {
      guard let buf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: AVAudioFrameCount(inCount)),
            let dst = buf.floatChannelData?[0] else {
        return nil
      }
      buf.frameLength = AVAudioFrameCount(inCount)
      bytes.withUnsafeBytes { rawBuf in
        guard let src = rawBuf.bindMemory(to: Int16.self).baseAddress else { return }
        for i in 0..<inCount {
          dst[i] = Float(Int16(littleEndian: src[i])) / 32768.0
        }
      }
      return buf
    }

    guard let inFmt = AVAudioFormat(
      commonFormat: .pcmFormatInt16,
      sampleRate: Double(sampleRate),
      channels: 1,
      interleaved: true
    ), let inBuf = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: AVAudioFrameCount(inCount)),
       let inPtr = inBuf.int16ChannelData?[0] else {
      return nil
    }
    inBuf.frameLength = AVAudioFrameCount(inCount)
    bytes.withUnsafeBytes { rawBuf in
      guard let src = rawBuf.bindMemory(to: Int16.self).baseAddress else { return }
      for i in 0..<inCount {
        inPtr[i] = Int16(littleEndian: src[i])
      }
    }

    stateLock.lock()
    var converter = playbackConverters[sampleRate]
    if converter == nil {
      converter = AVAudioConverter(from: inFmt, to: outFormat)
      if let c = converter {
        playbackConverters[sampleRate] = c
      }
    }
    stateLock.unlock()

    guard let activeConverter = converter else { return nil }
    let ratio = Self.playbackRate / Double(sampleRate)
    let outCap = AVAudioFrameCount(Double(inCount) * ratio) + 64
    guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCap) else {
      return nil
    }

    var provided = false
    var convErr: NSError?
    activeConverter.convert(to: outBuf, error: &convErr) { _, outStatus in
      if provided {
        outStatus.pointee = .noDataNow
        return nil
      }
      provided = true
      outStatus.pointee = .haveData
      return inBuf
    }
    if convErr != nil || outBuf.frameLength == 0 {
      return nil
    }
    return outBuf
  }

  private func enqueuePlayback(bytes: Data, turnId: Int, index: Int, isLast: Bool, sampleRate: Int) {
    stateLock.lock()
    let player = playerNode
    let fmt = playbackFormat
    let gen = generation
    stateLock.unlock()

    guard let player = player, let fmt = fmt else { return }
    guard let fullBuf = convertTo24kFloatBuffer(bytes: bytes, sampleRate: sampleRate, outFormat: fmt),
          let fullSamples = fullBuf.floatChannelData?[0] else {
      return
    }

    let totalFrames = Int(fullBuf.frameLength)
    guard totalFrames > 0 else { return }

    var offset = 0
    while offset < totalFrames {
      let count = min(Self.sliceSamples24k, totalFrames - offset)
      let isFinalSlice = (offset + count >= totalFrames)
      guard let sliceBuf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(count)),
            let dst = sliceBuf.floatChannelData?[0] else {
        break
      }
      sliceBuf.frameLength = AVAudioFrameCount(count)

      var sumSq = 0.0
      for i in 0..<count {
        let s = fullSamples[offset + i]
        dst[i] = s
        let d = Double(s)
        sumSq += d * d
      }
      let sliceRms = sqrt(sumSq / Double(count))
      let sliceWave = Self.computeWaveBinsFloat(dst, count: count)

      stateLock.lock()
      if generation != gen {
        stateLock.unlock()
        return
      }
      activeScheduledSlices += 1
      let gainSnapshot = Double(targetGain)
      let sinkSnapshot = playbackSink
      stateLock.unlock()

      // Emit real 32-bin AI level envelope when slice is scheduled/rendered
      DispatchQueue.main.async {
        let scaledWave = sliceWave.map { min(1.0, $0 * gainSnapshot) }
        sinkSnapshot?([
          "type": "ai_level",
          "rms": sliceRms * gainSnapshot,
          "wave": scaledWave,
        ])
      }

      let firePlayedOnComplete = isLast && isFinalSlice
      player.scheduleBuffer(sliceBuf, completionCallbackType: .dataPlayedBack) { [weak self] _ in
        guard let self = self else { return }
        self.stateLock.lock()
        let validGen = (self.generation == gen)
        if validGen && self.activeScheduledSlices > 0 {
          self.activeScheduledSlices -= 1
        }
        let drained = validGen && (self.activeScheduledSlices == 0)
        let sink = self.playbackSink
        self.stateLock.unlock()

        guard validGen else { return }
        DispatchQueue.main.async {
          if firePlayedOnComplete {
            sink?(["type": "played", "turnId": turnId, "index": index])
          }
          if drained {
            sink?(["type": "ai_level", "rms": 0.0, "wave": [Double](repeating: 0.0, count: Self.waveBins)])
          }
        }
      }

      offset += count
    }
  }

  private static func computeWaveBinsInt16(_ samples: [Int16]) -> [Double] {
    var bins = [Double](repeating: 0.0, count: waveBins)
    guard !samples.isEmpty else { return bins }
    let stride = max(1, samples.count / waveBins)
    for b in 0..<waveBins {
      let start = b * stride
      let end = min(samples.count, start + stride)
      var peak = 0.0
      if start < end {
        for i in start..<end {
          let v = abs(Double(samples[i])) / 32768.0
          if v > peak { peak = v }
        }
      }
      bins[b] = peak
    }
    return bins
  }

  private static func computeWaveBinsFloat(_ samples: UnsafePointer<Float>, count: Int) -> [Double] {
    var bins = [Double](repeating: 0.0, count: waveBins)
    guard count > 0 else { return bins }
    let stride = max(1, count / waveBins)
    for b in 0..<waveBins {
      let start = b * stride
      let end = min(count, start + stride)
      var peak = 0.0
      if start < end {
        for i in start..<end {
          let v = min(1.0, abs(Double(samples[i])))
          if v > peak { peak = v }
        }
      }
      bins[b] = peak
    }
    return bins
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
