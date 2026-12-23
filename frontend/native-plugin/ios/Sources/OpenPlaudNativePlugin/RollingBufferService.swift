import AVFoundation
import Foundation

final class PCMRingBuffer {
    let capacitySamples: Int
    let sampleRate: Int

    private let lock = NSLock()
    private var storage: [Int16]
    private var writeIndex: Int = 0
    private var count: Int = 0

    private func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    init(
        capacitySamples: Int = 30 * OpenPlaudConstants.sampleRate,
        sampleRate: Int = OpenPlaudConstants.sampleRate
    ) {
        let safeCapacity = max(1, capacitySamples)
        let safeRate = max(1, sampleRate)
        self.capacitySamples = safeCapacity
        self.sampleRate = safeRate
        self.storage = [Int16](repeating: 0, count: safeCapacity)
    }

    var bufferedSampleCount: Int {
        withLock { count }
    }

    var bufferedDurationMs: Int {
        let currentCount = withLock { count }
        return Int((Double(currentCount) * 1000.0 / Double(sampleRate)).rounded())
    }

    func append(_ samples: [Int16]) {
        guard !samples.isEmpty else { return }
        samples.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            append(ptr: base, count: buffer.count)
        }
    }

    func append(ptr: UnsafePointer<Int16>, count sampleCount: Int) {
        guard sampleCount > 0 else { return }
        withLock {
            let cap = capacitySamples
            let startOffset: Int
            let writeCount: Int
            if sampleCount >= cap {
                startOffset = sampleCount - cap
                writeCount = cap
                writeIndex = 0
                count = 0
            } else {
                startOffset = 0
                writeCount = sampleCount
            }

            let src = ptr + startOffset
            let firstChunk = min(writeCount, cap - writeIndex)
            storage.withUnsafeMutableBufferPointer { dstBuf in
                guard let dst = dstBuf.baseAddress else { return }
                (dst + writeIndex).update(from: src, count: firstChunk)
                let remainder = writeCount - firstChunk
                if remainder > 0 {
                    dst.update(from: src + firstChunk, count: remainder)
                }
            }

            writeIndex = (writeIndex + writeCount) % cap
            count = min(cap, count + writeCount)
        }
    }

    func snapshotSamples() -> [Int16] {
        withLock {
            guard count > 0 else { return [] }
            let cap = capacitySamples
            let readStart = (writeIndex - count + cap) % cap
            var result = [Int16](repeating: 0, count: count)
            storage.withUnsafeBufferPointer { srcBuf in
                guard let src = srcBuf.baseAddress else { return }
                result.withUnsafeMutableBufferPointer { dstBuf in
                    guard let dst = dstBuf.baseAddress else { return }
                    let firstChunk = min(count, cap - readStart)
                    dst.update(from: src + readStart, count: firstChunk)
                    let remainder = count - firstChunk
                    if remainder > 0 {
                        (dst + firstChunk).update(from: src, count: remainder)
                    }
                }
            }
            return result
        }
    }

    func clear() {
        withLock {
            writeIndex = 0
            count = 0
        }
    }

    func commitToWav(destURL: URL, clearAfterCommit: Bool = true) throws -> WavInfo {
        let samples = snapshotSamples()
        let parent = destURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        AudioRecorderService.applyBackgroundReadableFileProtection(to: parent)

        let info = try SpectrogramDSP.writeInt16Wav(
            url: destURL,
            samples: samples,
            sampleRate: sampleRate
        )
        AudioRecorderService.applyBackgroundReadableFileProtection(to: destURL)

        if clearAfterCommit {
            clear()
        }
        return info
    }
}

final class RollingBufferService {
    let ringBuffer: PCMRingBuffer

    private let lock = NSLock()
    private var engine: AVAudioEngine?
    private var converter: AVAudioConverter?
    private var targetFormat: AVAudioFormat?
    private var _isArmed = false
    private var sessionConfigured = false

    private func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    var isArmed: Bool {
        withLock { _isArmed }
    }

    var bufferedDurationMs: Int {
        ringBuffer.bufferedDurationMs
    }

    init(durationSeconds: Int = 30, sampleRate: Int = OpenPlaudConstants.sampleRate) {
        let safeSeconds = max(1, durationSeconds)
        let safeRate = max(1, sampleRate)
        self.ringBuffer = PCMRingBuffer(
            capacitySamples: safeSeconds * safeRate,
            sampleRate: safeRate
        )
    }

    deinit {
        stop()
    }

    func start() throws {
        let alreadyArmed = withLock { _isArmed }
        if alreadyArmed {
            return
        }

        try configureAudioSession()

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Microphone input format is unavailable for rolling buffer.")
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: Double(ringBuffer.sampleRate),
            channels: AVAudioChannelCount(OpenPlaudConstants.channels),
            interleaved: true
        ) else {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to create 16 kHz mono PCM format for rolling buffer.")
        }

        guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to create AVAudioConverter for rolling buffer.")
        }

        withLock {
            self.engine = engine
            self.converter = converter
            self.targetFormat = targetFormat
            self._isArmed = true
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
            self?.handleInputBuffer(buffer)
        }

        do {
            engine.prepare()
            try engine.start()
        } catch {
            inputNode.removeTap(onBus: 0)
            withLock {
                self.engine = nil
                self.converter = nil
                self.targetFormat = nil
                self._isArmed = false
            }
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to start rolling buffer engine: \(error.localizedDescription)")
        }
    }

    func stop() {
        let activeEngine = withLock { () -> AVAudioEngine? in
            guard _isArmed else { return nil }
            _isArmed = false
            let eng = engine
            engine = nil
            converter = nil
            targetFormat = nil
            return eng
        }

        if let activeEngine = activeEngine {
            activeEngine.inputNode.removeTap(onBus: 0)
            activeEngine.stop()
        }
        deactivateAudioSession()
    }

    func commitToWav(destURL: URL, clearAfterCommit: Bool = true) throws -> WavInfo {
        try ringBuffer.commitToWav(destURL: destURL, clearAfterCommit: clearAfterCommit)
    }

    private func handleInputBuffer(_ buffer: AVAudioPCMBuffer) {
        let snapshot: (converter: AVAudioConverter, targetFormat: AVAudioFormat)? = withLock {
            guard _isArmed, let conv = converter, let fmt = targetFormat else { return nil }
            return (conv, fmt)
        }
        guard let active = snapshot else { return }

        let ratio = active.targetFormat.sampleRate / max(1.0, buffer.format.sampleRate)
        let capacity = AVAudioFrameCount(max(64.0, (Double(buffer.frameLength) * ratio).rounded(.up) + 64.0))
        guard let converted = AVAudioPCMBuffer(pcmFormat: active.targetFormat, frameCapacity: capacity) else {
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

        ringBuffer.append(ptr: channelData[0], count: Int(converted.frameLength))
    }

    private func configureAudioSession() throws {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        let options: AVAudioSession.CategoryOptions = [.defaultToSpeaker, .allowBluetoothHFP, .mixWithOthers]
        do {
            try session.setCategory(.playAndRecord, mode: .spokenAudio, options: options)
            try session.setPreferredSampleRate(Double(ringBuffer.sampleRate))
            try session.setActive(true, options: [])
            withLock {
                sessionConfigured = true
            }
        } catch {
            throw OpenPlaudError.ioError("Failed to configure AVAudioSession for rolling buffer: \(error.localizedDescription)")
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
}
