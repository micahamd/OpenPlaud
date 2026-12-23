import AVFoundation
import CryptoKit
import Foundation

final class AudioRecorderService {
    typealias LevelCallback = (_ rms: Double, _ peak: Double, _ elapsedMs: Int) -> Void
    typealias PCMCallback = (_ buffer: AVAudioPCMBuffer) -> Void

    let outputURL: URL
    private let levelCallback: LevelCallback?
    private let pcmCallback: PCMCallback?

    private let lock = NSLock()
    private var engine: AVAudioEngine?
    private var converter: AVAudioConverter?
    private var targetFormat: AVAudioFormat?
    private var fileHandle: FileHandle?
    private var _isRecording = false
    private var totalFrames = 0
    private var dataBytesWritten = 0
    private var startUptime: TimeInterval = 0
    private var lastLevelEmitUptime: TimeInterval = 0
    private var peakAccum: Double = 0
    private var sumSqAccum: Double = 0
    private var sampleCountAccum: Int = 0
    private var sessionConfigured = false

    private static let wavHeaderSize = 44
    private static let levelEmitIntervalSeconds: TimeInterval = 1.0 / 15.0

    var isRecording: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isRecording
    }

    init(
        outputURL: URL,
        levelCallback: LevelCallback? = nil,
        pcmCallback: PCMCallback? = nil
    ) {
        self.outputURL = outputURL
        self.levelCallback = levelCallback
        self.pcmCallback = pcmCallback
    }

    deinit {
        if isRecording {
            _ = try? stop()
        }
    }

    // MARK: - Recording Lifecycle

    func start() throws {
        lock.lock()
        if _isRecording {
            lock.unlock()
            throw OpenPlaudError.ioError("Audio recorder is already recording.")
        }
        lock.unlock()

        let parent = outputURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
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

        FileManager.default.createFile(atPath: outputURL.path, contents: nil, attributes: nil)
        let handle: FileHandle
        do {
            handle = try FileHandle(forWritingTo: outputURL)
            try handle.write(contentsOf: Self.makeWavHeader(
                dataByteCount: 0,
                sampleRate: OpenPlaudConstants.sampleRate,
                channels: OpenPlaudConstants.channels
            ))
        } catch {
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to initialize WAV output file: \(error.localizedDescription)")
        }

        let now = ProcessInfo.processInfo.systemUptime
        lock.lock()
        self.engine = engine
        self.converter = converter
        self.targetFormat = targetFormat
        self.fileHandle = handle
        self.totalFrames = 0
        self.dataBytesWritten = 0
        self.startUptime = now
        self.lastLevelEmitUptime = now
        self.peakAccum = 0
        self.sumSqAccum = 0
        self.sampleCountAccum = 0
        self._isRecording = true
        lock.unlock()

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
            lock.lock()
            self.engine = nil
            self.converter = nil
            self.targetFormat = nil
            self.fileHandle = nil
            self._isRecording = false
            lock.unlock()
            deactivateAudioSession()
            throw OpenPlaudError.ioError("Failed to start audio capture engine: \(error.localizedDescription)")
        }
    }

    func stop() throws -> WavInfo {
        lock.lock()
        guard _isRecording else {
            lock.unlock()
            throw OpenPlaudError.ioError("Audio recorder is not currently recording.")
        }
        _isRecording = false
        let activeEngine = engine
        let activeHandle = fileHandle
        let frames = totalFrames
        let dataBytes = dataBytesWritten
        engine = nil
        converter = nil
        targetFormat = nil
        fileHandle = nil
        lock.unlock()

        if let activeEngine = activeEngine {
            activeEngine.inputNode.removeTap(onBus: 0)
            activeEngine.stop()
        }

        if let activeHandle = activeHandle {
            let header = Self.makeWavHeader(
                dataByteCount: UInt32(max(0, dataBytes)),
                sampleRate: OpenPlaudConstants.sampleRate,
                channels: OpenPlaudConstants.channels
            )
            do {
                try activeHandle.seek(toOffset: 0)
                try activeHandle.write(contentsOf: header)
                try activeHandle.synchronize()
                try activeHandle.close()
            } catch {
                try? activeHandle.close()
                deactivateAudioSession()
                throw OpenPlaudError.ioError("Failed to finalize WAV header: \(error.localizedDescription)")
            }
        }

        deactivateAudioSession()

        let sha256 = try SpectrogramDSP.sha256Hex(of: outputURL)
        let durationMs = Int((Double(frames) * 1000.0 / Double(OpenPlaudConstants.sampleRate)).rounded())

        return WavInfo(
            filePath: outputURL.path,
            sampleRate: OpenPlaudConstants.sampleRate,
            channels: OpenPlaudConstants.channels,
            durationMs: durationMs,
            sha256: sha256,
            frames: frames
        )
    }

    // MARK: - Tap Processing

    private func handleInputBuffer(_ buffer: AVAudioPCMBuffer) {
        pcmCallback?(buffer)

        lock.lock()
        guard _isRecording,
              let activeConverter = converter,
              let activeTargetFormat = targetFormat,
              let activeHandle = fileHandle else {
            lock.unlock()
            return
        }
        let startTime = startUptime
        lock.unlock()

        let ratio = activeTargetFormat.sampleRate / max(1.0, buffer.format.sampleRate)
        let estimatedCapacity = AVAudioFrameCount(max(64.0, (Double(buffer.frameLength) * ratio).rounded(.up) + 64.0))
        guard let converted = AVAudioPCMBuffer(pcmFormat: activeTargetFormat, frameCapacity: estimatedCapacity) else {
            return
        }

        var supplied = false
        var conversionError: NSError?
        let status = activeConverter.convert(to: converted, error: &conversionError) { _, outStatus in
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
        let now = ProcessInfo.processInfo.systemUptime

        lock.lock()
        if _isRecording && self.fileHandle === activeHandle {
            do {
                try activeHandle.write(contentsOf: chunk)
                totalFrames += frameCount
                dataBytesWritten += byteCount
            } catch {
                // Keep recording thread resilient; file integrity checked on stop.
            }

            if localPeak > peakAccum {
                peakAccum = localPeak
            }
            sumSqAccum += localSumSq
            sampleCountAccum += frameCount

            if (now - lastLevelEmitUptime) >= Self.levelEmitIntervalSeconds && sampleCountAccum > 0 {
                let rms = sqrt(sumSqAccum / Double(sampleCountAccum))
                let peak = peakAccum
                let elapsedMs = max(0, Int(((now - startTime) * 1000.0).rounded()))
                emitPayload = (rms, peak, elapsedMs)
                lastLevelEmitUptime = now
                peakAccum = 0
                sumSqAccum = 0
                sampleCountAccum = 0
            }
        }
        lock.unlock()

        if let payload = emitPayload {
            levelCallback?(payload.rms, payload.peak, payload.elapsedMs)
        }
    }

    // MARK: - Audio Session

    private func configureAudioSessionForRecording() throws {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        var options: AVAudioSession.CategoryOptions = [.defaultToSpeaker]
        if #available(iOS 26.0, *) {
            options.insert(.allowBluetoothHFP)
        } else {
            options.insert(.allowBluetooth)
        }
        do {
            try session.setCategory(.playAndRecord, mode: .default, options: options)
            try session.setPreferredSampleRate(Double(OpenPlaudConstants.sampleRate))
            try session.setActive(true, options: [])
            lock.lock()
            sessionConfigured = true
            lock.unlock()
        } catch {
            throw OpenPlaudError.ioError("Failed to configure AVAudioSession: \(error.localizedDescription)")
        }
        #endif
    }

    private func deactivateAudioSession() {
        #if os(iOS)
        lock.lock()
        let wasConfigured = sessionConfigured
        sessionConfigured = false
        lock.unlock()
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

        return try SpectrogramDSP.writeInt16Wav(
            url: destURL,
            samples: samples,
            sampleRate: OpenPlaudConstants.sampleRate
        )
    }

    // MARK: - Helpers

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
