import Accelerate
import CryptoKit
import Foundation

enum SpectrogramDSP {
    private static let headerSize = 28
    private static let fMin: Double = 20.0
    private static let fMaxDefault: Double = 8000.0
    private static let dbMin: Float = -80.0
    private static let dbMax: Float = 0.0
    private static let hashChunkBytes = 1024 * 1024

    private static let melCacheLock = NSLock()
    private static var melFilterbankCache: [String: [[Float]]] = [:]

    // MARK: - Little-Endian Helpers

    private static func readUInt16LE(_ data: Data, at offset: Int) -> UInt16 {
        let b0 = UInt16(data[offset])
        let b1 = UInt16(data[offset + 1]) << 8
        return b0 | b1
    }

    private static func readInt16LE(_ data: Data, at offset: Int) -> Int16 {
        Int16(bitPattern: readUInt16LE(data, at: offset))
    }

    private static func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
        let b0 = UInt32(data[offset])
        let b1 = UInt32(data[offset + 1]) << 8
        let b2 = UInt32(data[offset + 2]) << 16
        let b3 = UInt32(data[offset + 3]) << 24
        return b0 | b1 | b2 | b3
    }

    private static func readInt32LE(_ data: Data, at offset: Int) -> Int32 {
        Int32(bitPattern: readUInt32LE(data, at: offset))
    }

    private static func readFloat32LE(_ data: Data, at offset: Int) -> Float {
        Float(bitPattern: readUInt32LE(data, at: offset))
    }

    private static func appendUInt16LE(_ value: UInt16, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendInt16LE(_ value: Int16, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    // MARK: - Hashing

    static func sha256Hex(of url: URL) throws -> String {
        do {
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var hasher = SHA256()
            while true {
                guard let chunk = try handle.read(upToCount: hashChunkBytes), !chunk.isEmpty else {
                    break
                }
                hasher.update(data: chunk)
            }
            let digest = hasher.finalize()
            return digest.map { String(format: "%02x", $0) }.joined()
        } catch {
            throw OpenPlaudError.ioError("Failed to compute SHA-256 for \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }

    // MARK: - WAV Parsing & Writing

    private struct ParsedWav {
        var audioFormat: UInt16
        var numChannels: Int
        var sampleRate: Int
        var bitsPerSample: Int
        var dataOffset: Int
        var dataSize: Int
        var raw: Data
    }

    private static func parseWav(url: URL) throws -> ParsedWav {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw OpenPlaudError.ioError("Failed to read WAV file: \(error.localizedDescription)")
        }

        guard data.count >= 12 else {
            throw OpenPlaudError.dspError("WAV file too short: \(data.count) bytes.")
        }
        let riff = String(decoding: data[0..<4], as: UTF8.self)
        let wave = String(decoding: data[8..<12], as: UTF8.self)
        guard riff == "RIFF", wave == "WAVE" else {
            throw OpenPlaudError.dspError("Invalid WAV header (expected RIFF/WAVE).")
        }

        var audioFormat: UInt16?
        var numChannels: Int?
        var sampleRate: Int?
        var bitsPerSample: Int?
        var dataOffset: Int?
        var dataSize: Int?

        var offset = 12
        while offset + 8 <= data.count {
            let chunkId = String(decoding: data[offset..<(offset + 4)], as: UTF8.self)
            let chunkSize = Int(readUInt32LE(data, at: offset + 4))
            let payloadStart = offset + 8
            guard payloadStart <= data.count else { break }
            let clampedSize = min(chunkSize, data.count - payloadStart)

            if chunkId == "fmt " {
                guard clampedSize >= 16 else {
                    throw OpenPlaudError.dspError("Truncated WAV fmt chunk (\(clampedSize) bytes).")
                }
                var fmt = readUInt16LE(data, at: payloadStart)
                let channels = Int(readUInt16LE(data, at: payloadStart + 2))
                let sr = Int(readUInt32LE(data, at: payloadStart + 4))
                let bps = Int(readUInt16LE(data, at: payloadStart + 14))
                if fmt == 0xFFFE && clampedSize >= 40 {
                    fmt = readUInt16LE(data, at: payloadStart + 24)
                }
                audioFormat = fmt
                numChannels = channels
                sampleRate = sr
                bitsPerSample = bps
            } else if chunkId == "data" && dataOffset == nil {
                dataOffset = payloadStart
                dataSize = clampedSize
            }

            let advance = 8 + chunkSize + (chunkSize & 1)
            if advance <= 0 { break }
            offset += advance
        }

        guard let fmt = audioFormat,
              let ch = numChannels, ch > 0,
              let sr = sampleRate, sr > 0,
              let bps = bitsPerSample, bps > 0,
              let dOffset = dataOffset,
              let dSize = dataSize else {
            throw OpenPlaudError.dspError("WAV file missing valid fmt or data chunk.")
        }

        return ParsedWav(
            audioFormat: fmt,
            numChannels: ch,
            sampleRate: sr,
            bitsPerSample: bps,
            dataOffset: dOffset,
            dataSize: dSize,
            raw: data
        )
    }

    static func readCanonicalWav(url: URL) throws -> (samples: [Float], sampleRate: Int) {
        let wav = try parseWav(url: url)
        let bytesPerSample = wav.bitsPerSample / 8
        let frameSize = bytesPerSample * wav.numChannels
        guard frameSize > 0 else {
            throw OpenPlaudError.dspError("Invalid WAV frame size.")
        }
        let frameCount = wav.dataSize / frameSize
        var output = [Float]()
        output.reserveCapacity(frameCount)

        let invChannels = 1.0 / Float(wav.numChannels)
        switch (wav.audioFormat, wav.bitsPerSample) {
        case (1, 16):
            for frame in 0..<frameCount {
                let base = wav.dataOffset + frame * frameSize
                var sum: Float = 0
                for ch in 0..<wav.numChannels {
                    let s = readInt16LE(wav.raw, at: base + ch * 2)
                    sum += Float(s) / 32768.0
                }
                output.append(sum * invChannels)
            }
        case (1, 24):
            for frame in 0..<frameCount {
                let base = wav.dataOffset + frame * frameSize
                var sum: Float = 0
                for ch in 0..<wav.numChannels {
                    let p = base + ch * 3
                    let b0 = Int32(wav.raw[p])
                    let b1 = Int32(wav.raw[p + 1]) << 8
                    let b2 = Int32(Int8(bitPattern: wav.raw[p + 2])) << 16
                    sum += Float(b0 | b1 | b2) / 8388608.0
                }
                output.append(sum * invChannels)
            }
        case (1, 32):
            for frame in 0..<frameCount {
                let base = wav.dataOffset + frame * frameSize
                var sum: Float = 0
                for ch in 0..<wav.numChannels {
                    let s = readInt32LE(wav.raw, at: base + ch * 4)
                    sum += Float(Double(s) / 2147483648.0)
                }
                output.append(sum * invChannels)
            }
        case (3, 32):
            for frame in 0..<frameCount {
                let base = wav.dataOffset + frame * frameSize
                var sum: Float = 0
                for ch in 0..<wav.numChannels {
                    let s = readFloat32LE(wav.raw, at: base + ch * 4)
                    sum += s.isFinite ? s : 0
                }
                output.append(sum * invChannels)
            }
        default:
            throw OpenPlaudError.dspError(
                "Unsupported WAV format \(wav.audioFormat) with \(wav.bitsPerSample)-bit samples."
            )
        }

        return (output, wav.sampleRate)
    }

    static func readInt16Samples(url: URL) throws -> (samples: [Int16], sampleRate: Int) {
        let wav = try parseWav(url: url)
        guard wav.audioFormat == 1, wav.bitsPerSample == 16 else {
            let (floats, sr) = try readCanonicalWav(url: url)
            let ints = floats.map { s -> Int16 in
                let clamped = max(-1.0, min(1.0, s.isFinite ? s : 0.0))
                return Int16((clamped * 32767.0).rounded())
            }
            return (ints, sr)
        }

        let frameSize = 2 * wav.numChannels
        let frameCount = wav.dataSize / frameSize
        var output = [Int16]()
        output.reserveCapacity(frameCount)

        if wav.numChannels == 1 {
            for frame in 0..<frameCount {
                output.append(readInt16LE(wav.raw, at: wav.dataOffset + frame * 2))
            }
        } else {
            let invChannels = 1.0 / Float(wav.numChannels)
            for frame in 0..<frameCount {
                let base = wav.dataOffset + frame * frameSize
                var sum: Float = 0
                for ch in 0..<wav.numChannels {
                    sum += Float(readInt16LE(wav.raw, at: base + ch * 2))
                }
                let avg = max(-32768.0, min(32767.0, (sum * invChannels).rounded()))
                output.append(Int16(avg))
            }
        }
        return (output, wav.sampleRate)
    }

    static func writeInt16Wav(
        url: URL,
        samples: [Int16],
        sampleRate: Int = OpenPlaudConstants.sampleRate
    ) throws -> WavInfo {
        guard sampleRate > 0 else {
            throw OpenPlaudError.invalidArgument("Sample rate must be positive.")
        }
        let parent = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        } catch {
            throw OpenPlaudError.ioError("Failed to create directory for WAV output: \(error.localizedDescription)")
        }

        let dataByteCount = samples.count * 2
        let byteRate = UInt32(sampleRate * 2)
        let blockAlign: UInt16 = 2
        let riffSize = UInt32(36 + dataByteCount)

        var fileData = Data()
        fileData.reserveCapacity(44 + dataByteCount)
        fileData.append(contentsOf: "RIFF".utf8)
        appendUInt32LE(riffSize, to: &fileData)
        fileData.append(contentsOf: "WAVE".utf8)
        fileData.append(contentsOf: "fmt ".utf8)
        appendUInt32LE(16, to: &fileData)
        appendUInt16LE(1, to: &fileData)
        appendUInt16LE(1, to: &fileData)
        appendUInt32LE(UInt32(sampleRate), to: &fileData)
        appendUInt32LE(byteRate, to: &fileData)
        appendUInt16LE(blockAlign, to: &fileData)
        appendUInt16LE(16, to: &fileData)
        fileData.append(contentsOf: "data".utf8)
        appendUInt32LE(UInt32(dataByteCount), to: &fileData)

        for sample in samples {
            appendInt16LE(sample, to: &fileData)
        }

        do {
            try fileData.write(to: url, options: .atomic)
        } catch {
            throw OpenPlaudError.ioError("Failed to write WAV file: \(error.localizedDescription)")
        }

        let digestHex = SHA256.hash(data: fileData).map { String(format: "%02x", $0) }.joined()
        let durationMs = Int((Double(samples.count) * 1000.0 / Double(sampleRate)).rounded())

        return WavInfo(
            filePath: url.path,
            sampleRate: sampleRate,
            channels: 1,
            durationMs: durationMs,
            sha256: digestHex,
            frames: samples.count
        )
    }

    static func writeCanonicalWav(
        url: URL,
        samples: [Float],
        sampleRate: Int = OpenPlaudConstants.sampleRate
    ) throws -> WavInfo {
        let pcm16 = samples.map { s -> Int16 in
            let safe: Float
            if s.isNaN {
                safe = 0.0
            } else if s.isInfinite {
                safe = s > 0 ? 1.0 : -1.0
            } else {
                safe = s
            }
            let clamped = max(-1.0, min(1.0, safe))
            return Int16((clamped * 32767.0).rounded())
        }
        return try writeInt16Wav(url: url, samples: pcm16, sampleRate: sampleRate)
    }

    // MARK: - Mel Filterbank & OPSP Spectrogram

    private static func hzToMel(_ hz: Double) -> Double {
        2595.0 * log10(1.0 + hz / 700.0)
    }

    private static func melToHz(_ mel: Double) -> Double {
        700.0 * (pow(10.0, mel / 2595.0) - 1.0)
    }

    private static func buildMelFilterbank(
        sampleRate: Int,
        nFFT: Int,
        nMels: Int,
        fMin: Double,
        fMax: Double
    ) -> [[Float]] {
        let key = "\(sampleRate)_\(nFFT)_\(nMels)_\(fMin)_\(fMax)"
        melCacheLock.lock()
        if let cached = melFilterbankCache[key] {
            melCacheLock.unlock()
            return cached
        }
        melCacheLock.unlock()

        let nFreqs = nFFT / 2 + 1
        let nyquist = Double(sampleRate) / 2.0
        var fftFreqs = [Double](repeating: 0, count: nFreqs)
        let freqDenom = max(1, nFreqs - 1)
        for i in 0..<nFreqs {
            fftFreqs[i] = nyquist * Double(i) / Double(freqDenom)
        }

        let melMin = hzToMel(fMin)
        let melMax = hzToMel(fMax)
        var hzPoints = [Double](repeating: 0, count: nMels + 2)
        for i in 0..<(nMels + 2) {
            let mel = melMin + (melMax - melMin) * Double(i) / Double(nMels + 1)
            hzPoints[i] = melToHz(mel)
        }

        var bank = [[Float]]()
        bank.reserveCapacity(nMels)
        for m in 0..<nMels {
            let fLeft = hzPoints[m]
            let fCenter = hzPoints[m + 1]
            let fRight = hzPoints[m + 2]
            let denomUp = max(fCenter - fLeft, 1e-12)
            let denomDown = max(fRight - fCenter, 1e-12)
            var weights = [Float](repeating: 0, count: nFreqs)
            for k in 0..<nFreqs {
                let lower = (fftFreqs[k] - fLeft) / denomUp
                let upper = (fRight - fftFreqs[k]) / denomDown
                weights[k] = Float(max(0.0, min(lower, upper)))
            }
            bank.append(weights)
        }

        melCacheLock.lock()
        melFilterbankCache[key] = bank
        melCacheLock.unlock()
        return bank
    }

    private static func writeOpspFile(
        outSpecURL: URL,
        matrix: [UInt8],
        nFrames: Int,
        nMels: Int,
        sampleRate: Int,
        hopLength: Int,
        durationMs: Int
    ) throws -> SpectrogramMeta {
        guard matrix.count == nFrames * nMels else {
            throw OpenPlaudError.dspError(
                "OPSP matrix size mismatch: got \(matrix.count), expected \(nFrames * nMels)."
            )
        }

        let parent = outSpecURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        } catch {
            throw OpenPlaudError.ioError("Failed to create directory for OPSP file: \(error.localizedDescription)")
        }

        var data = Data()
        data.reserveCapacity(headerSize + matrix.count)
        data.append(contentsOf: OpenPlaudConstants.opspMagic.utf8)
        appendUInt32LE(OpenPlaudConstants.opspVersion, to: &data)
        appendUInt32LE(UInt32(sampleRate), to: &data)
        appendUInt32LE(UInt32(hopLength), to: &data)
        appendUInt32LE(UInt32(nMels), to: &data)
        appendUInt32LE(UInt32(nFrames), to: &data)
        appendUInt32LE(UInt32(max(0, durationMs)), to: &data)
        data.append(contentsOf: matrix)

        do {
            try data.write(to: outSpecURL, options: .atomic)
        } catch {
            throw OpenPlaudError.ioError("Failed to write OPSP file: \(error.localizedDescription)")
        }

        let frameMs = sampleRate > 0 ? (Double(hopLength) * 1000.0 / Double(sampleRate)) : 0.0
        return SpectrogramMeta(
            specPath: outSpecURL.path,
            sampleRate: sampleRate,
            hopLength: hopLength,
            nMels: nMels,
            nFrames: nFrames,
            durationMs: durationMs,
            frameMs: frameMs
        )
    }

    static func computeSpectrogram(wavURL: URL, outSpecURL: URL) throws -> SpectrogramMeta {
        let (samples, sr) = try readCanonicalWav(url: wavURL)
        let nFFT = OpenPlaudConstants.fftSize
        let hop = OpenPlaudConstants.hopLength
        let nMels = OpenPlaudConstants.nMels
        let halfN = nFFT / 2
        let nFreqs = halfN + 1
        let log2n = vDSP_Length(9) // 2^9 = 512

        let durationMs = sr > 0 ? Int((Double(samples.count) * 1000.0 / Double(sr)).rounded()) : 0

        // Match scipy.signal.stft(..., nperseg=512, boundary="zeros", padded=True, scaling="spectrum")
        var signal: [Float]
        if samples.count < nFFT {
            signal = [Float](repeating: 0, count: nFFT)
            if !samples.isEmpty {
                signal.replaceSubrange(0..<samples.count, with: samples)
            }
        } else {
            signal = samples
        }

        var padded = [Float]()
        padded.reserveCapacity(signal.count + nFFT + hop)
        padded.append(contentsOf: [Float](repeating: 0, count: halfN))
        padded.append(contentsOf: signal)
        padded.append(contentsOf: [Float](repeating: 0, count: halfN))

        let remainder = (padded.count - nFFT) % hop
        if remainder != 0 {
            padded.append(contentsOf: [Float](repeating: 0, count: hop - remainder))
        }

        let nFrames = max(1, (padded.count - nFFT) / hop + 1)

        // Periodic Hann window matching scipy.signal.get_window("hann", N, fftbins=True)
        var window = [Float](repeating: 0, count: nFFT)
        var windowSum: Float = 0
        for i in 0..<nFFT {
            let w = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(i) / Double(nFFT)))
            window[i] = w
            windowSum += w
        }
        // vDSP_fft_zrip scales the forward DFT output by 2.0 relative to an unscaled DFT.
        // Dividing by (2.0 * windowSum) matches scipy.signal.stft(scaling="spectrum").
        let normScale = 1.0 / max(2.0 * windowSum, 1e-12)
        let powerScale = normScale * normScale

        guard let fftSetup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
            throw OpenPlaudError.dspError("Failed to create vDSP FFT setup.")
        }
        defer { vDSP_destroy_fftsetup(fftSetup) }

        let fMax = min(fMaxDefault, Double(sr) / 2.0)
        let filterbank = buildMelFilterbank(
            sampleRate: sr,
            nFFT: nFFT,
            nMels: nMels,
            fMin: fMin,
            fMax: fMax
        )

        var matrix = [UInt8](repeating: 0, count: nFrames * nMels)
        var windowedFrame = [Float](repeating: 0, count: nFFT)
        var realBuf = [Float](repeating: 0, count: halfN)
        var imagBuf = [Float](repeating: 0, count: halfN)
        var power = [Float](repeating: 0, count: nFreqs)

        for frameIdx in 0..<nFrames {
            let start = frameIdx * hop
            let end = start + nFFT
            if end <= padded.count {
                padded.withUnsafeBufferPointer { srcPtr in
                    window.withUnsafeBufferPointer { winPtr in
                        vDSP_vmul(
                            srcPtr.baseAddress! + start, 1,
                            winPtr.baseAddress!, 1,
                            &windowedFrame, 1,
                            vDSP_Length(nFFT)
                        )
                    }
                }
            } else {
                for i in 0..<nFFT {
                    let pos = start + i
                    windowedFrame[i] = pos < padded.count ? padded[pos] * window[i] : 0
                }
            }

            realBuf.withUnsafeMutableBufferPointer { realPtr in
                imagBuf.withUnsafeMutableBufferPointer { imagPtr in
                    var split = DSPSplitComplex(
                        realp: realPtr.baseAddress!,
                        imagp: imagPtr.baseAddress!
                    )
                    windowedFrame.withUnsafeBufferPointer { framePtr in
                        framePtr.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: halfN) { complexPtr in
                            vDSP_ctoz(complexPtr, 2, &split, 1, vDSP_Length(halfN))
                        }
                    }
                    vDSP_fft_zrip(fftSetup, &split, 1, log2n, FFTDirection(FFT_FORWARD))

                    // DC and Nyquist bins are packed in realp[0] and imagp[0].
                    let dc = realPtr[0]
                    power[0] = dc * dc * powerScale
                    let nyq = imagPtr[0]
                    power[halfN] = nyq * nyq * powerScale

                    for k in 1..<halfN {
                        let re = realPtr[k]
                        let im = imagPtr[k]
                        power[k] = (re * re + im * im) * powerScale
                    }
                }
            }

            let rowBase = frameIdx * nMels
            let dbRange = dbMax - dbMin
            for m in 0..<nMels {
                var melPower: Float = 0
                filterbank[m].withUnsafeBufferPointer { fbPtr in
                    power.withUnsafeBufferPointer { pPtr in
                        vDSP_dotpr(fbPtr.baseAddress!, 1, pPtr.baseAddress!, 1, &melPower, vDSP_Length(nFreqs))
                    }
                }
                let clampedPower = max(melPower, 1e-10)
                let db = max(dbMin, min(dbMax, 10.0 * log10f(clampedPower)))
                let norm = ((db - dbMin) / dbRange) * 255.0
                let q = max(0, min(255, Int(norm.rounded())))
                matrix[rowBase + m] = UInt8(q)
            }
        }

        return try writeOpspFile(
            outSpecURL: outSpecURL,
            matrix: matrix,
            nFrames: nFrames,
            nMels: nMels,
            sampleRate: sr,
            hopLength: hop,
            durationMs: durationMs
        )
    }

    static func loadSpectrogram(specURL: URL) throws -> (meta: SpectrogramMeta, matrix: Data) {
        let data: Data
        do {
            data = try Data(contentsOf: specURL)
        } catch {
            throw OpenPlaudError.ioError("Failed to read OPSP file: \(error.localizedDescription)")
        }

        guard data.count >= headerSize else {
            throw OpenPlaudError.dspError(
                "Spectrogram file too short: \(data.count) bytes (expected >= \(headerSize))."
            )
        }

        let magic = String(decoding: data[0..<4], as: UTF8.self)
        guard magic == OpenPlaudConstants.opspMagic else {
            throw OpenPlaudError.dspError("Invalid spectrogram magic: \(magic).")
        }
        let version = readUInt32LE(data, at: 4)
        guard version == OpenPlaudConstants.opspVersion else {
            throw OpenPlaudError.dspError("Unsupported spectrogram version: \(version).")
        }

        let sampleRate = Int(readUInt32LE(data, at: 8))
        let hopLength = Int(readUInt32LE(data, at: 12))
        let nMels = Int(readUInt32LE(data, at: 16))
        let nFrames = Int(readUInt32LE(data, at: 20))
        let durationMs = Int(readUInt32LE(data, at: 24))

        let payload = data.subdata(in: headerSize..<data.count)
        let expectedBytes = nFrames * nMels
        guard payload.count == expectedBytes else {
            throw OpenPlaudError.dspError(
                "Spectrogram payload size mismatch: got \(payload.count), expected \(expectedBytes)."
            )
        }

        let frameMs = sampleRate > 0 ? (Double(hopLength) * 1000.0 / Double(sampleRate)) : 0.0
        let meta = SpectrogramMeta(
            specPath: specURL.path,
            sampleRate: sampleRate,
            hopLength: hopLength,
            nMels: nMels,
            nFrames: nFrames,
            durationMs: durationMs,
            frameMs: frameMs
        )
        return (meta, payload)
    }

    static func findSpectrogramSmartSnapFrame(
        matrix: [UInt8],
        nFrames: Int,
        nMels: Int,
        targetFrame: Int,
        frameMs: Double,
        windowMs: Int = 80
    ) -> Int {
        guard nFrames >= 2, nMels > 0 else {
            return 0
        }
        let winFrames = frameMs > 0 ? Int((Double(windowMs) / frameMs).rounded()) : 0
        let startF = max(1, targetFrame - max(0, winFrames))
        let endF = min(nFrames - 1, targetFrame + max(0, winFrames))
        if startF > endF {
            return max(1, min(nFrames - 1, targetFrame))
        }

        var bestFrame = startF
        var bestSum = Int.max
        for f in startF...endF {
            let base = f * nMels
            var rowSum = 0
            for m in 0..<nMels {
                rowSum += Int(matrix[base + m])
            }
            if rowSum < bestSum {
                bestSum = rowSum
                bestFrame = f
            }
        }
        return bestFrame
    }

    static func sliceSpectrogramBinary(
        srcSpec: URL,
        splitMs: Int,
        outPart1: URL,
        outPart2: URL,
        smartSnap: Bool = true,
        snapWindowMs: Int = 80
    ) throws -> (effectiveSplitMs: Int, splitFrame: Int, part1: SpectrogramMeta, part2: SpectrogramMeta) {
        let (meta, payload) = try loadSpectrogram(specURL: srcSpec)
        let nFrames = meta.nFrames
        let nMels = meta.nMels
        guard nFrames >= 2 else {
            throw OpenPlaudError.dspError("Cannot split spectrogram with fewer than 2 frames (got \(nFrames)).")
        }

        let matrix = [UInt8](payload)
        let rawTarget: Int
        if meta.frameMs > 0 {
            rawTarget = Int((Double(splitMs) / meta.frameMs).rounded())
        } else {
            rawTarget = Int(((Double(splitMs) / Double(max(1, meta.durationMs))) * Double(nFrames)).rounded())
        }
        let targetFrame = max(1, min(nFrames - 1, rawTarget))
        let cutFrame: Int
        if smartSnap && nFrames >= 3 {
            cutFrame = findSpectrogramSmartSnapFrame(
                matrix: matrix,
                nFrames: nFrames,
                nMels: nMels,
                targetFrame: targetFrame,
                frameMs: meta.frameMs,
                windowMs: snapWindowMs
            )
        } else {
            cutFrame = targetFrame
        }

        let rawEffectiveMs = Int((Double(cutFrame) * meta.frameMs).rounded())
        let effectiveSplitMs = max(1, min(max(1, meta.durationMs - 1), rawEffectiveMs))
        let part1Dur = effectiveSplitMs
        let part2Dur = max(1, meta.durationMs - effectiveSplitMs)

        let cutByte = cutFrame * nMels
        let part1Bytes = Array(matrix[0..<cutByte])
        let part2Bytes = Array(matrix[cutByte..<matrix.count])

        let part1Meta = try writeOpspFile(
            outSpecURL: outPart1,
            matrix: part1Bytes,
            nFrames: cutFrame,
            nMels: nMels,
            sampleRate: meta.sampleRate,
            hopLength: meta.hopLength,
            durationMs: part1Dur
        )
        let part2Meta = try writeOpspFile(
            outSpecURL: outPart2,
            matrix: part2Bytes,
            nFrames: nFrames - cutFrame,
            nMels: nMels,
            sampleRate: meta.sampleRate,
            hopLength: meta.hopLength,
            durationMs: part2Dur
        )
        return (effectiveSplitMs, cutFrame, part1Meta, part2Meta)
    }

    static func stitchSpectrogramsBinary(
        entries: [SpectrogramStitchEntry],
        outSpec: URL,
        trimDeadAir: Bool = true,
        trimMarginMs: Int = 250,
        pauseGapMs: Int = 500
    ) throws -> (meta: SpectrogramMeta, clipMappings: [ClipTimelineMapping]) {
        guard !entries.isEmpty else {
            throw OpenPlaudError.invalidArgument("entries must not be empty.")
        }

        var baseSR: Int?
        var baseHop: Int?
        var baseMels: Int?
        var baseFrameMs: Double = 0

        var merged = [UInt8]()
        var totalFrames = 0
        var cursorMs = 0
        var clipMappings: [ClipTimelineMapping] = []

        for (idx, entry) in entries.enumerated() {
            let (meta, payload) = try loadSpectrogram(specURL: entry.specPath)
            let srcDurMs = entry.durationMs ?? meta.durationMs

            if baseSR == nil {
                baseSR = meta.sampleRate
                baseHop = meta.hopLength
                baseMels = meta.nMels
                baseFrameMs = meta.frameMs
            } else if meta.sampleRate != baseSR || meta.hopLength != baseHop || meta.nMels != baseMels {
                throw OpenPlaudError.dspError(
                    "Spectrogram format mismatch for \(entry.specPath.lastPathComponent)."
                )
            }

            guard meta.nFrames > 0 else {
                throw OpenPlaudError.dspError("Spectrogram has no frames: \(entry.specPath.lastPathComponent).")
            }

            let matrix = [UInt8](payload)
            var trimStartFrame = 0
            var trimEndFrame = meta.nFrames

            if trimDeadAir,
               meta.frameMs > 0,
               let speechStartMs = entry.speechStartMs,
               let speechEndMs = entry.speechEndMs {
                let tStartMs = max(0, speechStartMs - trimMarginMs)
                let tEndMs = min(srcDurMs, speechEndMs + trimMarginMs)
                let sf = max(0, min(meta.nFrames - 1, Int((Double(tStartMs) / meta.frameMs).rounded())))
                let ef = max(sf + 1, min(meta.nFrames, Int((Double(tEndMs) / meta.frameMs).rounded())))
                if sf >= 0 && sf < ef && ef <= meta.nFrames {
                    trimStartFrame = sf
                    trimEndFrame = ef
                }
            }

            let trimStartMs = trimStartFrame == 0 ? 0 : Int((Double(trimStartFrame) * meta.frameMs).rounded())
            let trimEndMs: Int
            if trimEndFrame == meta.nFrames {
                trimEndMs = srcDurMs
            } else {
                let candidate = Int((Double(trimEndFrame) * meta.frameMs).rounded())
                trimEndMs = max(trimStartMs + 1, min(srcDurMs, candidate))
            }

            if idx > 0 && pauseGapMs > 0 && baseFrameMs > 0 {
                let gapFrames = Int((Double(pauseGapMs) / baseFrameMs).rounded())
                if gapFrames > 0 {
                    merged.append(contentsOf: [UInt8](repeating: 0, count: gapFrames * meta.nMels))
                    totalFrames += gapFrames
                    cursorMs += Int((Double(gapFrames) * baseFrameMs).rounded())
                }
            }

            let startByte = trimStartFrame * meta.nMels
            let endByte = trimEndFrame * meta.nMels
            merged.append(contentsOf: matrix[startByte..<endByte])
            totalFrames += (trimEndFrame - trimStartFrame)

            let clipDurMs = max(1, trimEndMs - trimStartMs)
            let tlStartMs = cursorMs
            let tlEndMs = tlStartMs + clipDurMs
            cursorMs = tlEndMs

            clipMappings.append(
                ClipTimelineMapping(
                    index: idx,
                    trimStartMs: trimStartMs,
                    trimEndMs: trimEndMs,
                    timelineStartMs: tlStartMs,
                    timelineEndMs: tlEndMs
                )
            )
        }

        guard let sr = baseSR, let hop = baseHop, let nMels = baseMels else {
            throw OpenPlaudError.dspError("No valid spectrogram entries.")
        }

        let outMeta = try writeOpspFile(
            outSpecURL: outSpec,
            matrix: merged,
            nFrames: totalFrames,
            nMels: nMels,
            sampleRate: sr,
            hopLength: hop,
            durationMs: cursorMs
        )
        return (outMeta, clipMappings)
    }

    // MARK: - Lossless WAV Split & Smart Stitch

    static func sliceWavRange(
        srcWav: URL,
        startMs: Int,
        endMs: Int,
        outWav: URL
    ) throws -> WavInfo {
        let (samples, sr) = try readInt16Samples(url: srcWav)
        guard !samples.isEmpty, sr > 0 else {
            throw OpenPlaudError.dspError("Source WAV is empty or has invalid sample rate.")
        }
        let s = max(0, min(samples.count - 1, Int((Double(max(0, startMs)) * Double(sr) / 1000.0).rounded())))
        let e = max(s + 1, min(samples.count, Int((Double(max(startMs, endMs)) * Double(sr) / 1000.0).rounded())))
        let slice = Array(samples[s..<e])
        return try writeInt16Wav(url: outWav, samples: slice, sampleRate: sr)
    }

    static func sliceWavLossless(
        srcWav: URL,
        splitMs: Int,
        outPart1: URL,
        outPart2: URL,
        smartSnap: Bool = true,
        snapWindowMs: Int = 80
    ) throws -> (effectiveSplitMs: Int, splitSample: Int, part1: WavInfo, part2: WavInfo) {
        let (samples, sr) = try readInt16Samples(url: srcWav)
        let n = samples.count
        guard n >= 2 else {
            throw OpenPlaudError.dspError("Source WAV must contain at least 2 samples to slice.")
        }

        let targetSample = max(1, min(n - 1, Int((Double(splitMs) * Double(sr) / 1000.0).rounded())))
        let cut: Int
        if smartSnap {
            cut = findQuietestSplitSample(
                samples: samples,
                targetSample: targetSample,
                sampleRate: sr,
                snapWindowMs: snapWindowMs
            )
        } else {
            cut = targetSample
        }

        let clampedCut = max(1, min(n - 1, cut))
        let part1Samples = Array(samples[0..<clampedCut])
        let part2Samples = Array(samples[clampedCut..<n])

        let info1 = try writeInt16Wav(url: outPart1, samples: part1Samples, sampleRate: sr)
        let info2 = try writeInt16Wav(url: outPart2, samples: part2Samples, sampleRate: sr)
        let effectiveSplitMs = Int((Double(clampedCut) * 1000.0 / Double(sr)).rounded())
        return (effectiveSplitMs, clampedCut, info1, info2)
    }

    private static func findQuietestSplitSample(
        samples: [Int16],
        targetSample: Int,
        sampleRate: Int,
        snapWindowMs: Int
    ) -> Int {
        let n = samples.count
        let win = max(0, Int((Double(snapWindowMs) * Double(sampleRate) / 1000.0).rounded()))
        let lo = max(1, targetSample - win)
        let hi = min(n - 1, targetSample + win)
        if lo > hi {
            return max(1, min(n - 1, targetSample))
        }

        // Find quietest 20 ms RMS window within [lo, hi].
        let subLen = max(1, Int((20.0 * Double(sampleRate) / 1000.0).rounded()))
        let span = hi - lo + 1

        let bestStart: Int
        let bestEnd: Int
        if span <= subLen {
            bestStart = lo
            bestEnd = hi + 1
        } else {
            var prefix = [Double](repeating: 0, count: span + 1)
            for i in 0..<span {
                let norm = Double(samples[lo + i]) / 32768.0
                prefix[i + 1] = prefix[i] + norm * norm
            }
            var minEnergy = Double.greatestFiniteMagnitude
            var bestRel = 0
            for rel in 0...(span - subLen) {
                let energy = prefix[rel + subLen] - prefix[rel]
                if energy < minEnergy {
                    minEnergy = energy
                    bestRel = rel
                }
            }
            bestStart = lo + bestRel
            bestEnd = bestStart + subLen
        }

        // Snap to zero-crossing inside the quietest window; fallback to min |sample|.
        var bestZC: Int?
        var bestZCAbs = Int.max
        var bestZCDist = Int.max
        for idx in bestStart..<bestEnd where idx > 0 && idx < n {
            let prev = Int(samples[idx - 1])
            let curr = Int(samples[idx])
            if (prev <= 0 && curr >= 0) || (prev >= 0 && curr <= 0) {
                let absVal = abs(curr)
                let dist = abs(idx - targetSample)
                if absVal < bestZCAbs || (absVal == bestZCAbs && dist < bestZCDist) {
                    bestZCAbs = absVal
                    bestZCDist = dist
                    bestZC = idx
                }
            }
        }
        if let zc = bestZC {
            return max(1, min(n - 1, zc))
        }

        var minAbs = Int.max
        var minIdx = bestStart
        for idx in bestStart..<bestEnd where idx < n {
            let a = abs(Int(samples[idx]))
            if a < minAbs {
                minAbs = a
                minIdx = idx
            }
        }
        return max(1, min(n - 1, minIdx))
    }

    private static func resampleLinear(_ samples: [Float], from origSR: Int, to targetSR: Int) -> [Float] {
        guard origSR != targetSR, origSR > 0, targetSR > 0, !samples.isEmpty else {
            return samples
        }
        let ratio = Double(origSR) / Double(targetSR)
        let outCount = max(1, Int((Double(samples.count) * Double(targetSR) / Double(origSR)).rounded()))
        var out = [Float](repeating: 0, count: outCount)
        let lastIdx = samples.count - 1
        for i in 0..<outCount {
            let srcPos = Double(i) * ratio
            let idx0 = min(lastIdx, Int(srcPos))
            let idx1 = min(lastIdx, idx0 + 1)
            let frac = Float(srcPos - Double(idx0))
            out[i] = samples[idx0] * (1.0 - frac) + samples[idx1] * frac
        }
        return out
    }

    private static func normalizeActiveRMS(_ samples: [Float], sampleRate: Int, targetRMS: Float = 0.1) -> [Float] {
        guard !samples.isEmpty else { return samples }
        var out = samples.map { $0.isFinite ? $0 : 0.0 }
        let frameLen = max(1, Int((20.0 * Double(sampleRate) / 1000.0).rounded()))
        let threshLinear = pow(10.0, -45.0 / 20.0)
        let threshMS = Float(threshLinear * threshLinear)

        let activeRMS: Float
        if out.count >= frameLen {
            let frameCount = out.count / frameLen
            var activeSum: Float = 0
            var activeCount = 0
            var totalSum: Float = 0
            for f in 0..<frameCount {
                let start = f * frameLen
                var sumSq: Float = 0
                for i in start..<(start + frameLen) {
                    sumSq += out[i] * out[i]
                }
                let meanSq = sumSq / Float(frameLen)
                totalSum += meanSq
                if meanSq > threshMS {
                    activeSum += meanSq
                    activeCount += 1
                }
            }
            if activeCount > 0 {
                activeRMS = sqrtf(activeSum / Float(activeCount))
            } else {
                activeRMS = sqrtf(totalSum / Float(max(1, frameCount)))
            }
        } else {
            var sumSq: Float = 0
            for s in out { sumSq += s * s }
            activeRMS = sqrtf(sumSq / Float(out.count))
        }

        if activeRMS.isFinite && activeRMS > 1e-12 {
            let maxGain = Float(pow(10.0, 18.0 / 20.0))
            let gain = min(targetRMS / activeRMS, maxGain)
            var g = gain
            vDSP_vsmul(out, 1, &g, &out, 1, vDSP_Length(out.count))
        }

        var peak: Float = 0
        vDSP_maxmgv(out, 1, &peak, vDSP_Length(out.count))
        if peak.isFinite && peak > 0.95 {
            var scale: Float = 0.95 / peak
            vDSP_vsmul(out, 1, &scale, &out, 1, vDSP_Length(out.count))
        }
        return out
    }

    private static func applyFades(_ samples: [Float], sampleRate: Int, fadeMs: Int) -> [Float] {
        guard !samples.isEmpty, fadeMs > 0 else { return samples }
        let fadeSamples = Int((Double(fadeMs) * Double(sampleRate) / 1000.0).rounded())
        let fadeLen = min(fadeSamples, samples.count / 4)
        guard fadeLen > 0 else { return samples }

        var out = samples
        let denom = max(1, fadeLen - 1)
        for i in 0..<fadeLen {
            let factor = Float(i) / Float(denom)
            out[i] *= factor
            out[out.count - fadeLen + i] *= (1.0 - factor)
        }
        return out
    }

    static func stitchWavsSmart(
        clips: [WavStitchEntry],
        outWav: URL,
        trimDeadAir: Bool = true,
        trimMarginMs: Int = 250,
        pauseGapMs: Int = 500,
        fadeMs: Int = 25,
        normalizeLoudness: Bool = true
    ) throws -> (wavInfo: WavInfo, clipMappings: [ClipTimelineMapping]) {
        let sr = OpenPlaudConstants.sampleRate
        let gapSamples = max(0, Int((Double(pauseGapMs) * Double(sr) / 1000.0).rounded()))
        var stitched: [Float] = []
        var mappings: [ClipTimelineMapping] = []
        var cursor = 0

        for (idx, clip) in clips.enumerated() {
            var (samples, clipSR) = try readCanonicalWav(url: clip.wavPath)
            if clipSR != sr {
                samples = resampleLinear(samples, from: clipSR, to: sr)
            }

            let n = samples.count
            let durMs = Int((Double(n) * 1000.0 / Double(sr)).rounded())
            let trimStartSample: Int
            let trimEndSample: Int
            if trimDeadAir,
               let speechStartMs = clip.speechStartMs,
               let speechEndMs = clip.speechEndMs,
               speechEndMs > speechStartMs {
                let startMs = max(0, speechStartMs - trimMarginMs)
                let endMs = min(durMs, speechEndMs + trimMarginMs)
                let s = max(0, min(n, Int((Double(startMs) * Double(sr) / 1000.0).rounded())))
                let e = max(s, min(n, Int((Double(endMs) * Double(sr) / 1000.0).rounded())))
                trimStartSample = s
                trimEndSample = e
            } else {
                trimStartSample = 0
                trimEndSample = n
            }

            var seg = Array(samples[trimStartSample..<trimEndSample])
            if normalizeLoudness && !seg.isEmpty {
                // Target -20 dBFS (0.1 linear RMS), capped at peak <= 0.95.
                seg = normalizeActiveRMS(seg, sampleRate: sr, targetRMS: 0.1)
            }
            seg = applyFades(seg, sampleRate: sr, fadeMs: fadeMs)

            let tlStartSample = cursor
            let tlEndSample = cursor + seg.count
            mappings.append(
                ClipTimelineMapping(
                    index: idx,
                    trimStartMs: Int((Double(trimStartSample) * 1000.0 / Double(sr)).rounded()),
                    trimEndMs: Int((Double(trimEndSample) * 1000.0 / Double(sr)).rounded()),
                    timelineStartMs: Int((Double(tlStartSample) * 1000.0 / Double(sr)).rounded()),
                    timelineEndMs: Int((Double(tlEndSample) * 1000.0 / Double(sr)).rounded())
                )
            )

            stitched.append(contentsOf: seg)
            cursor = tlEndSample

            if idx < clips.count - 1 && gapSamples > 0 {
                stitched.append(contentsOf: [Float](repeating: 0, count: gapSamples))
                cursor += gapSamples
            }
        }

        let info = try writeCanonicalWav(url: outWav, samples: stitched, sampleRate: sr)
        return (info, mappings)
    }
}
