import AVFoundation
import CryptoKit
import Foundation
#if canImport(UIKit)
import UIKit
#endif

final class AudioRecorderService {
    typealias LevelCallback = (_ rms: Double, _ peak: Double, _ elapsedMs: Int) -> Void
    typealias PCMCallback = (_ buffer: AVAudioPCMBuffer) -> Void
    typealias ChunkCompletedCallback = (_ wavInfo: WavInfo, _ chunkIndex: Int) -> Void
    typealias ForegroundSyncCallback = (_ elapsedMs: Int, _ isPaused: Bool, _ chunkIndex: Int) -> Void
    typealias WriteErrorCallback = (_ message: String) -> Void

    let outputURL: URL
    private let levelCallback: LevelCallback?
    private let maxChunkDurationMs: Int?
    private let nextChunkURLProvider: (() -> URL)?
    private let onChunkCompleted: ChunkCompletedCallback?
    private let onForegroundSync: ForegroundSyncCallback?
    private let onWriteError: WriteErrorCallback?
    private let useBluetoothMic: Bool

    private let lock = NSLock()
    private let finalizeQueue = DispatchQueue(label: "com.micahamd.openplaud.recorder.finalize")
    private let recoveryQueue = DispatchQueue(label: "com.micahamd.openplaud.recorder.recovery")

    private var _pcmCallback: PCMCallback?
    private var engine: AVAudioEngine?
    private var converter: AVAudioConverter?
    private var targetFormat: AVAudioFormat?
    private var fileHandle: FileHandle?
    private var currentOutputURL: URL
    private var _isRecording = false
    private var _isPaused = false
    private var _isRollingOver = false
    private var _isRecovering = false
    private var interruptedBySystem = false
    private var totalFrames = 0
    private var dataBytesWritten = 0
    private var _chunkIndex = 1
    private var _writeErrorCount = 0
    private var _lastWriteError: String?
    private var accumulatedActiveSeconds: TimeInterval = 0
    private var activeSegmentStartUptime: TimeInterval = 0
    private var lastBufferUptime: TimeInterval = 0
    private var lastLevelEmitUptime: TimeInterval = 0
    private var peakAccum: Double = 0
    private var sumSqAccum: Double = 0
    private var sampleCountAccum: Int = 0
    private var sessionConfigured = false
    private var watchdogTimer: DispatchSourceTimer?
    private var notificationObservers: [NSObjectProtocol] = []

    private static let wavHeaderSize = 44
    private static let levelEmitIntervalSeconds: TimeInterval = 1.0 / 15.0
    private static let watchdogIntervalSeconds: TimeInterval = 2.0
    private static let stallThresholdSeconds: TimeInterval = 2.5

    private func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    var isRecording: Bool {
        withLock { _isRecording }
    }

    var isPaused: Bool {
        withLock { _isPaused }
    }

    var currentChunkIndex: Int {
        withLock { _chunkIndex }
    }

    var writeErrorCount: Int {
        withLock { _writeErrorCount }
    }

    var lastWriteError: String? {
        withLock { _lastWriteError }
    }

    var currentElapsedMs: Int {
        let now = ProcessInfo.processInfo.systemUptime
        return withLock {
            computeElapsedMsUnlocked(now: now)
        }
    }

    init(
        outputURL: URL,
        levelCallback: LevelCallback? = nil,
        pcmCallback: PCMCallback? = nil,
        maxChunkDurationMs: Int? = nil,
        nextChunkURLProvider: (() -> URL)? = nil,
        onChunkCompleted: ChunkCompletedCallback? = nil,
        onForegroundSync: ForegroundSyncCallback? = nil,
        onWriteError: WriteErrorCallback? = nil,
        useBluetoothMic: Bool = false
    ) {
        self.outputURL = outputURL
        self.currentOutputURL = outputURL
        self.levelCallback = levelCallback
        self._pcmCallback = pcmCallback
        self.maxChunkDurationMs = maxChunkDurationMs
        self.nextChunkURLProvider = nextChunkURLProvider
        self.onChunkCompleted = onChunkCompleted
        self.onForegroundSync = onForegroundSync
        self.onWriteError = onWriteError
        self.useBluetoothMic = useBluetoothMic
    }

    deinit {
        if isRecording {
            _ = try? stop()
        }
    }

    // MARK: - File Protection

    static func applyBackgroundReadableFileProtection(to url: URL) {
        #if os(iOS)
        try? FileManager.default.setAttributes(
            [FileAttributeKey.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication],
            ofItemAtPath: url.path
        )
        #endif
    }

    // MARK: - Live PCM Callback & State

    func setPCMCallback(_ cb: PCMCallback?) {
        withLock {
            _pcmCallback = cb
        }
    }

    func currentState() -> (elapsedMs: Int, isPaused: Bool, chunkIndex: Int, writeErrorCount: Int) {
        let now = ProcessInfo.processInfo.systemUptime
        return withLock {
            (
                elapsedMs: computeElapsedMsUnlocked(now: now),
                isPaused: _isPaused,
                chunkIndex: _chunkIndex,
                writeErrorCount: _writeErrorCount
            )
        }
    }

    private func computeElapsedMsUnlocked(now: TimeInterval) -> Int {
        var totalSeconds = accumulatedActiveSeconds
        if _isRecording && !_isPaused {
            totalSeconds += max(0, now - activeSegmentStartUptime)
        }
        return max(0, Int((totalSeconds * 1000.0).rounded()))
    }

    // MARK: - Pause / Resume

    func pause() {
        let now = ProcessInfo.processInfo.systemUptime
        withLock {
            guard _isRecording && !_isPaused else { return }
            accumulatedActiveSeconds += max(0, now - activeSegmentStartUptime)
            _isPaused = true
            peakAccum = 0
            sumSqAccum = 0
            sampleCountAccum = 0
        }
    }

    func resume() {
        let now = ProcessInfo.processInfo.systemUptime
        withLock {
            guard _isRecording && _isPaused else { return }
            activeSegmentStartUptime = now
            lastBufferUptime = now
            lastLevelEmitUptime = now
            _isPaused = false
        }
    }

    // MARK: - Recording Lifecycle

    func start() throws {
        let alreadyRecording = withLock { _isRecording }
        if alreadyRecording {
            throw OpenPlaudError.ioError("Audio recorder is already recording.")
        }

        let parent = outputURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
            Self.applyBackgroundReadableFileProtection(to: parent)
        } catch {
            throw OpenPlaudError.ioError("Failed to create audio directory: \(error.localizedDescription)")
        }

        try configureAudioSessionForRecording()

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Microphone input format is unavailable.")
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: Double(OpenPlaudConstants.sampleRate),
            channels: AVAudioChannelCount(OpenPlaudConstants.channels),
            interleaved: true
        ) else {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to create canonical 16 kHz mono PCM format.")
        }

        guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to create AVAudioConverter for microphone capture.")
        }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue

        let handle: FileHandle
        do {
            handle = try Self.createAndInitializeWavFile(at: outputURL)
        } catch {
            deactivateAudioSession()
            throw error
        }

        let now = ProcessInfo.processInfo.systemUptime
        withLock {
            self.engine = engine
            self.converter = converter
            self.targetFormat = targetFormat
            self.fileHandle = handle
            self.currentOutputURL = self.outputURL
            self.totalFrames = 0
            self.dataBytesWritten = 0
            self._chunkIndex = 1
            self._writeErrorCount = 0
            self._lastWriteError = nil
            self.accumulatedActiveSeconds = 0
            self.activeSegmentStartUptime = now
            self.lastBufferUptime = now
            self.lastLevelEmitUptime = now
            self.peakAccum = 0
            self.sumSqAccum = 0
            self.sampleCountAccum = 0
            self._isPaused = false
            self._isRollingOver = false
            self._isRecovering = false
            self.interruptedBySystem = false
            self._isRecording = true
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
            self?.handleInputBuffer(buffer)
        }

        do {
            engine.prepare()
            try engine.start()
        } catch {
            inputNode.removeTap(onBus: 0)
            try? handle.close()
            try? FileManager.default.removeItem(at: outputURL)
            withLock {
                self.engine = nil
                self.converter = nil
                self.targetFormat = nil
                self.fileHandle = nil
                self._isRecording = false
            }
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to start audio capture engine: \(error.localizedDescription)")
        }

        registerObservers()
        startWatchdog()
    }

    func stop() throws -> WavInfo {
        let stopState: (
            engine: AVAudioEngine?,
            handle: FileHandle?,
            finalURL: URL,
            frames: Int,
            dataBytes: Int,
            timer: DispatchSourceTimer?,
            observers: [NSObjectProtocol]
        )? = withLock {
            guard _isRecording else { return nil }
            let now = ProcessInfo.processInfo.systemUptime
            if !_isPaused {
                accumulatedActiveSeconds += max(0, now - activeSegmentStartUptime)
            }
            _isRecording = false
            _isPaused = false
            let state = (
                engine: engine,
                handle: fileHandle,
                finalURL: currentOutputURL,
                frames: totalFrames,
                dataBytes: dataBytesWritten,
                timer: watchdogTimer,
                observers: notificationObservers
            )
            engine = nil
            converter = nil
            targetFormat = nil
            fileHandle = nil
            watchdogTimer = nil
            notificationObservers = []
            _pcmCallback = nil
            return state
        }

        guard let state = stopState else {
            throw OpenPlaudError.ioError("Audio recorder is not currently recording.")
        }

        state.timer?.cancel()
        for observer in state.observers {
            NotificationCenter.default.removeObserver(observer)
        }

        if let activeEngine = state.engine {
            activeEngine.inputNode.removeTap(onBus: 0)
            activeEngine.stop()
        }

        // Wait for any in-flight chunk header finalization to finish before returning.
        finalizeQueue.sync {}

        if let activeHandle = state.handle {
            do {
                try Self.finalizeWavHandle(
                    activeHandle,
                    dataBytes: state.dataBytes,
                    sampleRate: OpenPlaudConstants.sampleRate,
                    channels: OpenPlaudConstants.channels
                )
            } catch {
                try? activeHandle.close()
                deactivateAudioSession()
                throw OpenPlaudError.ioError("Failed to finalize WAV header: \(error.localizedDescription)")
            }
        }

        deactivateAudioSession()

        let sha256 = try SpectrogramDSP.sha256Hex(of: state.finalURL)
        let durationMs = Int((Double(state.frames) * 1000.0 / Double(OpenPlaudConstants.sampleRate)).rounded())

        return WavInfo(
            filePath: state.finalURL.path,
            sampleRate: OpenPlaudConstants.sampleRate,
            channels: OpenPlaudConstants.channels,
            durationMs: durationMs,
            sha256: sha256,
            frames: state.frames
        )
    }

    // MARK: - Tap Processing & Zero-Gap Chunk Rollover

    private func handleInputBuffer(_ buffer: AVAudioPCMBuffer) {
        let now = ProcessInfo.processInfo.systemUptime

        let snapshot: (
            converter: AVAudioConverter,
            targetFormat: AVAudioFormat,
            handle: FileHandle,
            pcmCallback: PCMCallback?
        )? = withLock {
            lastBufferUptime = now
            guard _isRecording,
                  !_isPaused,
                  let activeConverter = converter,
                  let activeTargetFormat = targetFormat,
                  let activeHandle = fileHandle else {
                return nil
            }
            return (activeConverter, activeTargetFormat, activeHandle, _pcmCallback)
        }

        guard let active = snapshot else {
            return
        }

        active.pcmCallback?(buffer)

        let ratio = active.targetFormat.sampleRate / max(1.0, buffer.format.sampleRate)
        let estimatedCapacity = AVAudioFrameCount(max(64.0, (Double(buffer.frameLength) * ratio).rounded(.up) + 64.0))
        guard let converted = AVAudioPCMBuffer(pcmFormat: active.targetFormat, frameCapacity: estimatedCapacity) else {
            return
        }

        var supplied = false
        var conversionError: NSError?
        let status = active.converter.convert(to: converted, error: &conversionError) { _, outStatus in
            if supplied {
                outStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            outStatus.pointee = .haveData
            return buffer
        }

        guard conversionError == nil,
              status != .error,
              converted.frameLength > 0,
              let channelData = converted.int16ChannelData else {
            return
        }

        let frameCount = Int(converted.frameLength)
        let samplesPtr = channelData[0]
        let byteCount = frameCount * MemoryLayout<Int16>.size
        let chunk = Data(bytes: samplesPtr, count: byteCount)

        var localPeak: Double = 0
        var localSumSq: Double = 0
        for i in 0..<frameCount {
            let norm = Double(samplesPtr[i]) / 32768.0
            let absNorm = abs(norm)
            if absNorm > localPeak {
                localPeak = absNorm
            }
            localSumSq += norm * norm
        }

        var emitPayload: (rms: Double, peak: Double, elapsedMs: Int)?
        var writeErrorMsg: String?
        var rolloverContext: (
            oldHandle: FileHandle,
            oldURL: URL,
            oldFrames: Int,
            oldDataBytes: Int,
            oldChunkIndex: Int
        )?

        let maxChunkMs = maxChunkDurationMs ?? 0
        let canRollover = (maxChunkMs > 0) && (nextChunkURLProvider != nil)

        withLock {
            if _isRecording && !_isPaused && self.fileHandle === active.handle {
                do {
                    try active.handle.write(contentsOf: chunk)
                    totalFrames += frameCount
                    dataBytesWritten += byteCount
                } catch {
                    _writeErrorCount += 1
                    let msg = "WAV write error (#\(_writeErrorCount)): \(error.localizedDescription)"
                    _lastWriteError = msg
                    writeErrorMsg = msg
                }

                if canRollover && !_isRollingOver {
                    let chunkDurationMs = Int64(totalFrames) * 1000 / Int64(OpenPlaudConstants.sampleRate)
                    if chunkDurationMs >= Int64(maxChunkMs) {
                        _isRollingOver = true
                        rolloverContext = (
                            oldHandle: active.handle,
                            oldURL: currentOutputURL,
                            oldFrames: totalFrames,
                            oldDataBytes: dataBytesWritten,
                            oldChunkIndex: _chunkIndex
                        )
                    }
                }

                if localPeak > peakAccum {
                    peakAccum = localPeak
                }
                sumSqAccum += localSumSq
                sampleCountAccum += frameCount

                if (now - lastLevelEmitUptime) >= Self.levelEmitIntervalSeconds && sampleCountAccum > 0 {
                    let rms = sqrt(sumSqAccum / Double(sampleCountAccum))
                    let peak = peakAccum
                    let elapsedMs = computeElapsedMsUnlocked(now: now)
                    emitPayload = (rms, peak, elapsedMs)
                    lastLevelEmitUptime = now
                    peakAccum = 0
                    sumSqAccum = 0
                    sampleCountAccum = 0
                }
            }
        }

        if let errorMsg = writeErrorMsg {
            onWriteError?(errorMsg)
        }

        if let ctx = rolloverContext {
            performChunkRollover(
                oldHandle: ctx.oldHandle,
                oldURL: ctx.oldURL,
                oldFrames: ctx.oldFrames,
                oldDataBytes: ctx.oldDataBytes,
                oldChunkIndex: ctx.oldChunkIndex
            )
        }

        if let payload = emitPayload {
            levelCallback?(payload.rms, payload.peak, payload.elapsedMs)
        }
    }

    private func performChunkRollover(
        oldHandle: FileHandle,
        oldURL: URL,
        oldFrames: Int,
        oldDataBytes: Int,
        oldChunkIndex: Int
    ) {
        guard let provider = nextChunkURLProvider else {
            withLock { _isRollingOver = false }
            return
        }

        let newURL = provider()
        let newHandle: FileHandle
        do {
            let parent = newURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
            Self.applyBackgroundReadableFileProtection(to: parent)
            newHandle = try Self.createAndInitializeWavFile(at: newURL)
        } catch {
            let msg = "Chunk rollover failed: \(error.localizedDescription)"
            withLock {
                _writeErrorCount += 1
                _lastWriteError = msg
                _isRollingOver = false
            }
            onWriteError?(msg)
            return
        }

        let swapped = withLock { () -> Bool in
            guard _isRecording, self.fileHandle === oldHandle else {
                _isRollingOver = false
                return false
            }
            self.fileHandle = newHandle
            self.currentOutputURL = newURL
            self.totalFrames = 0
            self.dataBytesWritten = 0
            self._chunkIndex = oldChunkIndex + 1
            self._isRollingOver = false
            return true
        }

        guard swapped else {
            try? newHandle.close()
            try? FileManager.default.removeItem(at: newURL)
            return
        }

        finalizeQueue.async { [weak self] in
            guard let self = self else {
                try? oldHandle.close()
                return
            }
            do {
                try Self.finalizeWavHandle(
                    oldHandle,
                    dataBytes: oldDataBytes,
                    sampleRate: OpenPlaudConstants.sampleRate,
                    channels: OpenPlaudConstants.channels
                )
                let sha256 = try SpectrogramDSP.sha256Hex(of: oldURL)
                let durationMs = Int((Double(oldFrames) * 1000.0 / Double(OpenPlaudConstants.sampleRate)).rounded())
                let info = WavInfo(
                    filePath: oldURL.path,
                    sampleRate: OpenPlaudConstants.sampleRate,
                    channels: OpenPlaudConstants.channels,
                    durationMs: durationMs,
                    sha256: sha256,
                    frames: oldFrames
                )
                self.onChunkCompleted?(info, oldChunkIndex)
            } catch {
                try? oldHandle.close()
                let msg = "Chunk #\(oldChunkIndex) finalization error: \(error.localizedDescription)"
                self.withLock {
                    self._writeErrorCount += 1
                    self._lastWriteError = msg
                }
                self.onWriteError?(msg)
            }
        }
    }

    // MARK: - Background & Interruption Recovery

    private func registerObservers() {
        var observers: [NSObjectProtocol] = []
        let nc = NotificationCenter.default

        #if os(iOS)
        let interruptionObserver = nc.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance(),
            queue: nil
        ) { [weak self] notification in
            self?.handleInterruption(notification)
        }
        observers.append(interruptionObserver)

        let routeObserver = nc.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: AVAudioSession.sharedInstance(),
            queue: nil
        ) { [weak self] notification in
            self?.handleRouteChange(notification)
        }
        observers.append(routeObserver)

        let resetObserver = nc.addObserver(
            forName: AVAudioSession.mediaServicesWereResetNotification,
            object: AVAudioSession.sharedInstance(),
            queue: nil
        ) { [weak self] _ in
            self?.handleMediaServicesReset()
        }
        observers.append(resetObserver)
        #endif

        let configObserver = nc.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.scheduleEngineRecovery(reason: "AVAudioEngineConfigurationChange", reactivateSession: true)
        }
        observers.append(configObserver)

        #if canImport(UIKit) && os(iOS)
        let activeObserver = nc.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self = self else { return }
            let state = self.currentState()
            if self.isRecording {
                self.onForegroundSync?(state.elapsedMs, state.isPaused, state.chunkIndex)
            }
        }
        observers.append(activeObserver)
        #endif

        withLock {
            self.notificationObservers = observers
        }
    }

    private func startWatchdog() {
        let timer = DispatchSource.makeTimerSource(queue: recoveryQueue)
        timer.schedule(
            deadline: .now() + Self.watchdogIntervalSeconds,
            repeating: Self.watchdogIntervalSeconds,
            leeway: .milliseconds(200)
        )
        timer.setEventHandler { [weak self] in
            self?.checkWatchdog()
        }
        withLock {
            self.watchdogTimer = timer
        }
        timer.resume()
    }

    private func checkWatchdog() {
        let now = ProcessInfo.processInfo.systemUptime
        let shouldRecover: Bool = withLock {
            guard _isRecording && !_isPaused && !_isRecovering else { return false }
            let stalled = (now - lastBufferUptime) > Self.stallThresholdSeconds
            let stopped = !(engine?.isRunning ?? false)
            return stalled || stopped
        }

        if shouldRecover {
            scheduleEngineRecovery(reason: "watchdog_stall_detected", reactivateSession: true)
        }
    }

    #if os(iOS)
    private func handleInterruption(_ notification: Notification) {
        guard let userInfo = notification.userInfo,
              let typeRaw = userInfo[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: typeRaw) else {
            return
        }

        switch type {
        case .began:
            withLock {
                if _isRecording {
                    interruptedBySystem = true
                }
            }
        case .ended:
            let stillRecording = withLock { () -> Bool in
                interruptedBySystem = false
                return _isRecording
            }
            if stillRecording {
                // Always attempt reactivation + rebuild even if .shouldResume is absent on minor lock chimes.
                scheduleEngineRecovery(reason: "interruption_ended", reactivateSession: true)
            }
        @unknown default:
            break
        }
    }

    private func handleRouteChange(_ notification: Notification) {
        guard let userInfo = notification.userInfo,
              let reasonRaw = userInfo[AVAudioSessionRouteChangeReasonKey] as? UInt,
              let reason = AVAudioSession.RouteChangeReason(rawValue: reasonRaw) else {
            return
        }

        switch reason {
        case .newDeviceAvailable, .oldDeviceUnavailable, .categoryChange:
            if isRecording {
                scheduleEngineRecovery(reason: "route_change_\(reasonRaw)", reactivateSession: true)
            }
        default:
            break
        }
    }

    private func handleMediaServicesReset() {
        if isRecording {
            scheduleEngineRecovery(reason: "media_services_reset", reactivateSession: true)
        }
    }
    #endif

    private func scheduleEngineRecovery(reason: String, reactivateSession: Bool) {
        recoveryQueue.async { [weak self] in
            self?.performEngineRecovery(reason: reason, reactivateSession: reactivateSession)
        }
    }

    private func performEngineRecovery(reason: String, reactivateSession: Bool) {
        let canRecover: Bool = withLock {
            guard _isRecording && !_isRecovering else { return false }
            _isRecovering = true
            return true
        }
        guard canRecover else { return }

        defer {
            withLock {
                _isRecovering = false
            }
        }

        if reactivateSession {
            do {
                try configureAudioSessionForRecording()
            } catch {
                let msg = "Audio session reactivation failed (\(reason)): \(error.localizedDescription)"
                withLock { _lastWriteError = msg }
                onWriteError?(msg)
                return
            }
        }

        guard isRecording else { return }

        let oldEngine = withLock { engine }
        if let oldEngine = oldEngine {
            oldEngine.inputNode.removeTap(onBus: 0)
            oldEngine.stop()
        }

        let newEngine = AVAudioEngine()
        let inputNode = newEngine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            let msg = "Recovery aborted (\(reason)): invalid microphone format."
            withLock { _lastWriteError = msg }
            onWriteError?(msg)
            return
        }

        guard let newTargetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: Double(OpenPlaudConstants.sampleRate),
            channels: AVAudioChannelCount(OpenPlaudConstants.channels),
            interleaved: true
        ),
        let newConverter = AVAudioConverter(from: inputFormat, to: newTargetFormat) else {
            let msg = "Recovery aborted (\(reason)): failed to create AVAudioConverter."
            withLock { _lastWriteError = msg }
            onWriteError?(msg)
            return
        }
        newConverter.sampleRateConverterQuality = AVAudioQuality.max.rawValue

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
            self?.handleInputBuffer(buffer)
        }

        let installed = withLock { () -> Bool in
            guard _isRecording else { return false }
            self.engine = newEngine
            self.converter = newConverter
            self.targetFormat = newTargetFormat
            self.lastBufferUptime = ProcessInfo.processInfo.systemUptime
            return true
        }

        guard installed else {
            inputNode.removeTap(onBus: 0)
            return
        }

        do {
            newEngine.prepare()
            try newEngine.start()
        } catch {
            inputNode.removeTap(onBus: 0)
            let msg = "Audio engine restart failed (\(reason)): \(error.localizedDescription)"
            withLock {
                _writeErrorCount += 1
                _lastWriteError = msg
            }
            onWriteError?(msg)
        }
    }

    // MARK: - Audio Session

    #if os(iOS)
    struct ResolvedAudioSessionConfig: Equatable {
        let mode: AVAudioSession.Mode
        let options: AVAudioSession.CategoryOptions
        let preferBuiltInMic: Bool
    }

    static func resolvedAudioSessionConfig(useBluetoothMic: Bool) -> ResolvedAudioSessionConfig {
        if useBluetoothMic {
            var options: AVAudioSession.CategoryOptions = [.defaultToSpeaker, .allowBluetoothHFP, .mixWithOthers]
            if #available(iOS 26.0, *) {
                options.insert(.bluetoothHighQualityRecording)
            }
            return ResolvedAudioSessionConfig(
                mode: .default,
                options: options,
                preferBuiltInMic: false
            )
        }
        return ResolvedAudioSessionConfig(
            mode: .measurement,
            options: [.defaultToSpeaker, .mixWithOthers],
            preferBuiltInMic: true
        )
    }

    static func applyCaptureAudioSession(useBluetoothMic: Bool) throws {
        let config = resolvedAudioSessionConfig(useBluetoothMic: useBluetoothMic)
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: config.mode, options: config.options)
        try? session.setPrefersNoInterruptionsFromSystemAlerts(true)
        try? session.setPreferredSampleRate(48000.0)
        try session.setActive(true, options: [])
        if config.preferBuiltInMic {
            if let builtInMic = session.availableInputs?.first(where: { $0.portType == .builtInMic }) {
                try? session.setPreferredInput(builtInMic)
            }
        } else {
            try? session.setPreferredInput(nil)
        }
    }
    #endif

    private func configureAudioSessionForRecording() throws {
        #if os(iOS)
        do {
            try Self.applyCaptureAudioSession(useBluetoothMic: useBluetoothMic)
            withLock {
                sessionConfigured = true
            }
        } catch {
            throw OpenPlaudError.ioError("Failed to configure AVAudioSession: \(error.localizedDescription)")
        }
        #endif
    }

    private func deactivateAudioSession() {
        #if os(iOS)
        let wasConfigured = withLock { () -> Bool in
            let flag = sessionConfigured
            sessionConfigured = false
            return flag
        }
        if wasConfigured {
            try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        }
        #endif
    }

    // MARK: - Audio Import

    static func importAudioToCanonicalWav(sourceURL: URL, destURL: URL) throws -> WavInfo {
        guard FileManager.default.fileExists(atPath: sourceURL.path) else {
            throw OpenPlaudError.ioError("Source audio file does not exist: \(sourceURL.lastPathComponent)")
        }

        let inputFile: AVAudioFile
        do {
            inputFile = try AVAudioFile(forReading: sourceURL)
        } catch {
            throw OpenPlaudError.ioError("Failed to open audio file for reading: \(error.localizedDescription)")
        }

        let inputFormat = inputFile.processingFormat
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw OpenPlaudError.ioError("Invalid input audio format.")
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: Double(OpenPlaudConstants.sampleRate),
            channels: AVAudioChannelCount(OpenPlaudConstants.channels),
            interleaved: true
        ) else {
            throw OpenPlaudError.ioError("Failed to create canonical output format.")
        }

        guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw OpenPlaudError.ioError("Failed to create AVAudioConverter for imported audio.")
        }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue

        let inputChunkCapacity: AVAudioFrameCount = 8192
        let outputRatio = targetFormat.sampleRate / max(1.0, inputFormat.sampleRate)
        let outputChunkCapacity = AVAudioFrameCount(max(4096.0, Double(inputChunkCapacity) * outputRatio + 1024.0))

        guard let inputBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: inputChunkCapacity),
              let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outputChunkCapacity) else {
            throw OpenPlaudError.ioError("Failed to allocate conversion buffers.")
        }

        var samples = [Int16]()
        let estimatedOutFrames = Int((Double(inputFile.length) * outputRatio).rounded(.up))
        if estimatedOutFrames > 0 {
            samples.reserveCapacity(estimatedOutFrames)
        }

        var reachedEOF = false
        var readError: Error?

        while true {
            outputBuffer.frameLength = 0
            var convError: NSError?

            let status = converter.convert(to: outputBuffer, error: &convError) { _, outStatus in
                if reachedEOF {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                do {
                    inputBuffer.frameLength = 0
                    try inputFile.read(into: inputBuffer, frameCount: inputChunkCapacity)
                    if inputBuffer.frameLength == 0 {
                        reachedEOF = true
                        outStatus.pointee = .endOfStream
                        return nil
                    }
                    outStatus.pointee = .haveData
                    return inputBuffer
                } catch {
                    readError = error
                    reachedEOF = true
                    outStatus.pointee = .endOfStream
                    return nil
                }
            }

            if let readError = readError {
                throw OpenPlaudError.ioError("Failed while reading source audio: \(readError.localizedDescription)")
            }
            if let convError = convError {
                throw OpenPlaudError.ioError("Audio conversion failed: \(convError.localizedDescription)")
            }

            if outputBuffer.frameLength > 0, let int16Data = outputBuffer.int16ChannelData {
                let ptr = int16Data[0]
                let count = Int(outputBuffer.frameLength)
                samples.append(contentsOf: UnsafeBufferPointer(start: ptr, count: count))
            }

            if status == .endOfStream {
                break
            }
            if status == .error {
                throw OpenPlaudError.ioError("AVAudioConverter reported a conversion error.")
            }
            if reachedEOF && outputBuffer.frameLength == 0 {
                break
            }
        }

        let info = try SpectrogramDSP.writeInt16Wav(
            url: destURL,
            samples: samples,
            sampleRate: OpenPlaudConstants.sampleRate
        )
        Self.applyBackgroundReadableFileProtection(to: destURL.deletingLastPathComponent())
        Self.applyBackgroundReadableFileProtection(to: destURL)
        return info
    }

    // MARK: - File & Header Helpers

    private static func createAndInitializeWavFile(at url: URL) throws -> FileHandle {
        FileManager.default.createFile(atPath: url.path, contents: nil, attributes: nil)
        Self.applyBackgroundReadableFileProtection(to: url)
        do {
            let handle = try FileHandle(forWritingTo: url)
            try handle.write(contentsOf: Self.makeWavHeader(
                dataByteCount: 0,
                sampleRate: OpenPlaudConstants.sampleRate,
                channels: OpenPlaudConstants.channels
            ))
            return handle
        } catch {
            throw OpenPlaudError.ioError("Failed to initialize WAV output file: \(error.localizedDescription)")
        }
    }

    private static func finalizeWavHandle(
        _ handle: FileHandle,
        dataBytes: Int,
        sampleRate: Int,
        channels: Int
    ) throws {
        let header = Self.makeWavHeader(
            dataByteCount: UInt32(max(0, dataBytes)),
            sampleRate: sampleRate,
            channels: channels
        )
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: header)
        try handle.synchronize()
        try handle.close()
    }

    private static func makeWavHeader(dataByteCount: UInt32, sampleRate: Int, channels: Int) -> Data {
        let bitsPerSample: UInt16 = 16
        let blockAlign = UInt16(channels) * (bitsPerSample / 8)
        let byteRate = UInt32(sampleRate) * UInt32(blockAlign)
        let riffSize = UInt32(36) &+ dataByteCount

        var data = Data()
        data.reserveCapacity(wavHeaderSize)
        data.append(contentsOf: "RIFF".utf8)
        appendUInt32LE(riffSize, to: &data)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        appendUInt32LE(16, to: &data)
        appendUInt16LE(1, to: &data)
        appendUInt16LE(UInt16(channels), to: &data)
        appendUInt32LE(UInt32(sampleRate), to: &data)
        appendUInt32LE(byteRate, to: &data)
        appendUInt16LE(blockAlign, to: &data)
        appendUInt16LE(bitsPerSample, to: &data)
        data.append(contentsOf: "data".utf8)
        appendUInt32LE(dataByteCount, to: &data)
        return data
    }

    private static func appendUInt16LE(_ value: UInt16, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
