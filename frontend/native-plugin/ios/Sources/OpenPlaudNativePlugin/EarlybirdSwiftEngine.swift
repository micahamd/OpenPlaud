import Accelerate
import Foundation

// MARK: - Unpacked Tensor & Model Config

struct EarlybirdTensor {
    let shape: [Int]
    let data: [Float]
}

struct EarlybirdConfig {
    let sampleRate: Int
    let frameLen: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numLayers: Int
    let numHeads: Int
    let headDim: Int
    let vocabSize: Int
    let bosTokenId: Int
    let eosTokenId: Int
    let padTokenId: Int
    let maxPositionEmbeddings: Int
    let partialRotaryFactor: Float
    let ropeTheta: Float
    let slidingBack: [Int]
    let slidingAhead: [Int]

    static func load(from url: URL) throws -> EarlybirdConfig {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw OpenPlaudError.speechError("Invalid Earlybird config.json format.")
        }
        let enc = (root["encoder_config"] as? [String: Any]) ?? [:]
        let rope = (root["rope_parameters"] as? [String: Any]) ?? [:]

        let sampleRate = (enc["sample_rate"] as? Int) ?? 16000
        let frameMs = (enc["frame_ms"] as? NSNumber)?.doubleValue ?? 5.0
        let frameLen = max(1, Int((Double(sampleRate) * frameMs / 1000.0).rounded()))

        let hiddenSize = (root["hidden_size"] as? Int) ?? (enc["hidden_size"] as? Int) ?? 320
        let intermediateSize = (root["intermediate_size"] as? Int) ?? (enc["intermediate_size"] as? Int) ?? 1280
        let numLayers = (root["num_hidden_layers"] as? Int) ?? (enc["num_hidden_layers"] as? Int) ?? 6
        let numHeads = (root["num_attention_heads"] as? Int) ?? (enc["num_attention_heads"] as? Int) ?? 8
        let headDim = (root["head_dim"] as? Int) ?? (enc["head_dim"] as? Int) ?? (hiddenSize / max(1, numHeads))
        let vocabSize = (root["vocab_size"] as? Int) ?? 19007
        let bosTokenId = (root["decoder_start_token_id"] as? Int) ?? (root["bos_token_id"] as? Int) ?? 1
        let eosTokenId = (root["eos_token_id"] as? Int) ?? 2
        let padTokenId = (root["pad_token_id"] as? Int) ?? 0
        let maxPos = (root["max_position_embeddings"] as? Int) ?? 4096
        let partialRotary = (rope["partial_rotary_factor"] as? NSNumber)?.floatValue ?? 0.8
        let ropeTheta = (rope["rope_theta"] as? NSNumber)?.floatValue ?? 10000.0

        var back: [Int] = []
        var ahead: [Int] = []
        if let rawWindows = enc["sliding_windows"] as? [[Int]] {
            for w in rawWindows {
                if w.count >= 2 {
                    back.append(w[0])
                    ahead.append(max(0, w[1] - 1))
                } else {
                    back.append(16)
                    ahead.append(0)
                }
            }
        }
        while back.count < numLayers {
            back.append(16)
            ahead.append(0)
        }

        return EarlybirdConfig(
            sampleRate: sampleRate,
            frameLen: frameLen,
            hiddenSize: hiddenSize,
            intermediateSize: intermediateSize,
            numLayers: numLayers,
            numHeads: numHeads,
            headDim: headDim,
            vocabSize: vocabSize,
            bosTokenId: bosTokenId,
            eosTokenId: eosTokenId,
            padTokenId: padTokenId,
            maxPositionEmbeddings: maxPos,
            partialRotaryFactor: partialRotary,
            ropeTheta: ropeTheta,
            slidingBack: back,
            slidingAhead: ahead
        )
    }
}

// MARK: - Pure Math & Safetensors Unpacking (internal for XCTest verification)

enum EarlybirdMath {
    private struct TensorEntry {
        let dtype: String
        let shape: [Int]
        let start: Int
        let end: Int
    }

    /// Pure bitwise IEEE-754 float16 -> float32 conversion (safe on arm64 and x86_64 simulator).
    static func float16ToFloat32(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let mant = UInt32(bits & 0x03FF)

        let outBits: UInt32
        if exp == 0 {
            if mant == 0 {
                outBits = sign
            } else {
                var m = mant
                var e = -14
                while (m & 0x0400) == 0 {
                    m <<= 1
                    e -= 1
                }
                m &= 0x03FF
                let f32Exp = UInt32(e + 127) << 23
                outBits = sign | f32Exp | (m << 13)
            }
        } else if exp == 31 {
            outBits = sign | 0x7F80_0000 | (mant << 13)
        } else {
            let f32Exp = UInt32(exp - 15 + 127) << 23
            outBits = sign | f32Exp | (mant << 13)
        }
        return Float(bitPattern: outBits)
    }

    /// Frame-level Cepstral Mean & Variance Normalization matching MoonshineStreamingFrameCMVN.
    static func cmvn(_ frame: [Float], eps: Float = 1e-6) -> [Float] {
        let count = frame.count
        guard count > 0 else { return [] }
        var mean: Float = 0
        vDSP_meanv(frame, 1, &mean, vDSP_Length(count))
        var negMean = -mean
        var centered = [Float](repeating: 0, count: count)
        vDSP_vsadd(frame, 1, &negMean, &centered, 1, vDSP_Length(count))
        var meanSq: Float = 0
        vDSP_measqv(centered, 1, &meanSq, vDSP_Length(count))
        let rms = sqrtf(meanSq + eps)
        var invRms = 1.0 / max(rms, 1e-12)
        var out = [Float](repeating: 0, count: count)
        vDSP_vsmul(centered, 1, &invRms, &out, 1, vDSP_Length(count))
        return out
    }

    /// Asinh dynamic range compression matching MoonshineStreamingAsinhCompression.
    static func asinhCompress(_ x: [Float], logK: Float) -> [Float] {
        let k = expf(logK)
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            out[i] = asinhf(k * x[i])
        }
        return out
    }

    /// LayerNorm over the last dimension. Use `unitOffset: true` for MoonshineStreamingLayerNorm (gamma + 1).
    static func layerNorm(_ x: [Float], weight: [Float], unitOffset: Bool = false, eps: Float = 1e-5) -> [Float] {
        let dim = weight.count
        guard dim > 0, x.count % dim == 0 else { return x }
        let rows = x.count / dim
        var out = [Float](repeating: 0, count: x.count)
        let offset: Float = unitOffset ? 1.0 : 0.0

        for r in 0..<rows {
            let base = r * dim
            var sum: Float = 0
            for c in 0..<dim {
                sum += x[base + c]
            }
            let mean = sum / Float(dim)
            var varSum: Float = 0
            for c in 0..<dim {
                let d = x[base + c] - mean
                varSum += d * d
            }
            let invStd = 1.0 / sqrtf(varSum / Float(dim) + eps)
            for c in 0..<dim {
                out[base + c] = (x[base + c] - mean) * invStd * (weight[c] + offset)
            }
        }
        return out
    }

    /// Exact GELU activation: 0.5 * x * (1 + erf(x / sqrt(2))).
    static func gelu(_ x: [Float]) -> [Float] {
        let invSqrt2: Float = 0.7071067811865476
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            let v = x[i]
            out[i] = 0.5 * v * (1.0 + erff(v * invSqrt2))
        }
        return out
    }

    /// SiLU activation: x / (1 + exp(-x)).
    static func silu(_ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            let v = x[i]
            if v >= 0 {
                let e = expf(-v)
                out[i] = v / (1.0 + e)
            } else {
                let e = expf(v)
                out[i] = (v * e) / (1.0 + e)
            }
        }
        return out
    }

    /// SwiGLU matching MoonshineStreamingDecoderMLP: val = first half, gate = second half, silu(gate) * val.
    static func swiglu(_ x: [Float]) -> [Float] {
        guard x.count >= 2 && x.count % 2 == 0 else { return [] }
        let half = x.count / 2
        var out = [Float](repeating: 0, count: half)
        for i in 0..<half {
            let val = x[i]
            let gate = x[half + i]
            let sig: Float
            if gate >= 0 {
                sig = 1.0 / (1.0 + expf(-gate))
            } else {
                let e = expf(gate)
                sig = e / (1.0 + e)
            }
            out[i] = (gate * sig) * val
        }
        return out
    }

    /// Interleaved partial RoPE matching `earlybird.py._rope`.
    static func applyPartialRoPE(_ x: [Float], pos: Int, invFreq: [Float]) -> [Float] {
        var out = x
        let pairs = min(invFreq.count, x.count / 2)
        let fPos = Float(pos)
        for i in 0..<pairs {
            let freq = fPos * invFreq[i]
            let c = cosf(freq)
            let s = sinf(freq)
            let x0 = x[2 * i]
            let x1 = x[2 * i + 1]
            out[2 * i] = x0 * c - x1 * s
            out[2 * i + 1] = x1 * c + x0 * s
        }
        return out
    }

    static func computeInvFreq(headDim: Int, partialRotaryFactor: Float, ropeTheta: Float) -> [Float] {
        let rotDim = Int(Double(headDim) * Double(partialRotaryFactor))
        let count = max(0, rotDim / 2)
        var invFreq = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let exponent = Double(2 * i) / Double(max(1, rotDim))
            invFreq[i] = Float(1.0 / pow(Double(ropeTheta), exponent))
        }
        return invFreq
    }

    static func logSoftmax(_ logits: [Float]) -> [Float] {
        guard !logits.isEmpty else { return [] }
        var maxVal: Float = -.greatestFiniteMagnitude
        vDSP_maxv(logits, 1, &maxVal, vDSP_Length(logits.count))
        var sumExp: Double = 0
        for i in 0..<logits.count {
            sumExp += exp(Double(logits[i] - maxVal))
        }
        let logZ = maxVal + Float(log(max(sumExp, 1e-30)))
        var out = [Float](repeating: 0, count: logits.count)
        for i in 0..<logits.count {
            out[i] = logits[i] - logZ
        }
        return out
    }

    static func unpackEarlybirdSafetensors(at url: URL) throws -> [String: EarlybirdTensor] {
        let fileData: Data
        do {
            fileData = try Data(contentsOf: url)
        } catch {
            throw OpenPlaudError.speechError("Failed to read Earlybird weights: \(error.localizedDescription)")
        }
        guard fileData.count >= 8 else {
            throw OpenPlaudError.speechError("Earlybird safetensors file is truncated.")
        }

        let headerLen = readUInt64LE(fileData, at: 0)
        guard headerLen > 0, headerLen <= UInt64(fileData.count - 8) else {
            throw OpenPlaudError.speechError("Invalid Earlybird safetensors header length.")
        }
        let headerEnd = 8 + Int(headerLen)
        let headerData = fileData.subdata(in: 8..<headerEnd)
        guard let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw OpenPlaudError.speechError("Invalid Earlybird safetensors JSON header.")
        }

        guard let metadata = header["__metadata__"] as? [String: Any],
              let ebJson = metadata["earlybird"] as? String,
              let ebData = ebJson.data(using: .utf8),
              let rawMeta = try JSONSerialization.jsonObject(with: ebData) as? [String: [String: Any]] else {
            throw OpenPlaudError.speechError("Missing earlybird quantization metadata in safetensors header.")
        }

        var entries: [String: TensorEntry] = [:]
        for (key, value) in header where key != "__metadata__" {
            guard let dict = value as? [String: Any],
                  let dtype = dict["dtype"] as? String,
                  let shape = dict["shape"] as? [Int],
                  let offsets = dict["data_offsets"] as? [Int],
                  offsets.count == 2,
                  offsets[0] >= 0,
                  offsets[1] >= offsets[0],
                  headerEnd + offsets[1] <= fileData.count else {
                throw OpenPlaudError.speechError("Malformed tensor entry '\(key)' in earlybird.safetensors.")
            }
            entries[key] = TensorEntry(
                dtype: dtype,
                shape: shape,
                start: headerEnd + offsets[0],
                end: headerEnd + offsets[1]
            )
        }

        var out: [String: EarlybirdTensor] = [:]
        out.reserveCapacity(rawMeta.count)

        for (name, mDict) in rawMeta {
            let bits = (mDict["bits"] as? Int) ?? 16
            let shape = (mDict["shape"] as? [Int]) ?? []
            if bits == 16 {
                guard let entry = entries[name] else {
                    throw OpenPlaudError.speechError("Missing FP16/FP32 tensor '\(name)'.")
                }
                let floats = try readFloatTensor(fileData, entry: entry)
                out[name] = EarlybirdTensor(shape: shape.isEmpty ? entry.shape : shape, data: floats)
            } else if bits == 4 || bits == 8 {
                let n = (mDict["n"] as? Int) ?? 0
                let group = (mDict["group"] as? Int) ?? 128
                let expectedCodes = (mDict["codes"] as? Int) ?? 0
                guard n > 0, group > 0, expectedCodes > 0 else {
                    throw OpenPlaudError.speechError("Invalid quantization metadata for '\(name)'.")
                }
                guard let qEntry = entries[name + ".q"],
                      let sEntry = entries[name + ".s"],
                      let zEntry = entries[name + ".z"] else {
                    throw OpenPlaudError.speechError("Missing quantized tensors for '\(name)'.")
                }
                guard qEntry.dtype == "U8" else {
                    throw OpenPlaudError.speechError("Expected U8 dtype for '\(name).q', got \(qEntry.dtype).")
                }
                guard sEntry.shape.count == 2, zEntry.shape == sEntry.shape else {
                    throw OpenPlaudError.speechError("Mismatched scale/zero shapes for '\(name)'.")
                }

                let rows = sEntry.shape[0]
                let numGroups = sEntry.shape[1]
                guard rows * n == expectedCodes else {
                    throw OpenPlaudError.speechError("Quantized code count mismatch for '\(name)'.")
                }

                let scales = try readFloatTensor(fileData, entry: sEntry)
                let zeros = try readFloatTensor(fileData, entry: zEntry)
                let qByteCount = qEntry.end - qEntry.start
                var unpacked = [Float](repeating: 0, count: expectedCodes)

                fileData.withUnsafeBytes { rawPtr in
                    let bytes = rawPtr.bindMemory(to: UInt8.self)
                    if bits == 4 {
                        var idx = 0
                        for byteOffset in 0..<qByteCount {
                            let b = bytes[qEntry.start + byteOffset]
                            if idx < expectedCodes {
                                let r = idx / n
                                let c = idx % n
                                let g = min(numGroups - 1, c / group)
                                let gi = r * numGroups + g
                                unpacked[idx] = Float(b & 0x0F) * scales[gi] + zeros[gi]
                                idx += 1
                            }
                            if idx < expectedCodes {
                                let r = idx / n
                                let c = idx % n
                                let g = min(numGroups - 1, c / group)
                                let gi = r * numGroups + g
                                unpacked[idx] = Float(b >> 4) * scales[gi] + zeros[gi]
                                idx += 1
                            }
                        }
                    } else {
                        let count = min(expectedCodes, qByteCount)
                        for idx in 0..<count {
                            let b = bytes[qEntry.start + idx]
                            let r = idx / n
                            let c = idx % n
                            let g = min(numGroups - 1, c / group)
                            let gi = r * numGroups + g
                            unpacked[idx] = Float(b) * scales[gi] + zeros[gi]
                        }
                    }
                }
                out[name] = EarlybirdTensor(shape: shape, data: unpacked)
            } else {
                throw OpenPlaudError.speechError("Unsupported quantization bit-width \(bits) for '\(name)'.")
            }
        }

        return out
    }

    private static func readUInt64LE(_ data: Data, at offset: Int) -> UInt64 {
        var value: UInt64 = 0
        for i in 0..<8 {
            value |= UInt64(data[offset + i]) << UInt64(i * 8)
        }
        return value
    }

    private static func readFloatTensor(_ fileData: Data, entry: TensorEntry) throws -> [Float] {
        let count = entry.shape.isEmpty ? 1 : entry.shape.reduce(1, *)
        let byteCount = entry.end - entry.start
        switch entry.dtype {
        case "F16":
            guard byteCount == count * 2 else {
                throw OpenPlaudError.speechError("F16 byte size mismatch: got \(byteCount), expected \(count * 2).")
            }
            var out = [Float](repeating: 0, count: count)
            fileData.withUnsafeBytes { rawPtr in
                let bytes = rawPtr.bindMemory(to: UInt8.self)
                for i in 0..<count {
                    let lo = UInt16(bytes[entry.start + i * 2])
                    let hi = UInt16(bytes[entry.start + i * 2 + 1]) << 8
                    out[i] = float16ToFloat32(lo | hi)
                }
            }
            return out
        case "F32":
            guard byteCount == count * 4 else {
                throw OpenPlaudError.speechError("F32 byte size mismatch: got \(byteCount), expected \(count * 4).")
            }
            var out = [Float](repeating: 0, count: count)
            fileData.withUnsafeBytes { rawPtr in
                let bytes = rawPtr.bindMemory(to: UInt8.self)
                for i in 0..<count {
                    let base = entry.start + i * 4
                    let u = UInt32(bytes[base])
                        | (UInt32(bytes[base + 1]) << 8)
                        | (UInt32(bytes[base + 2]) << 16)
                        | (UInt32(bytes[base + 3]) << 24)
                    out[i] = Float(bitPattern: u)
                }
            }
            return out
        default:
            throw OpenPlaudError.speechError("Unsupported float tensor dtype: \(entry.dtype).")
        }
    }

    static func transpose2D(_ matrix: [Float], rows: Int, cols: Int) -> [Float] {
        guard rows > 0, cols > 0, matrix.count == rows * cols else { return matrix }
        var out = [Float](repeating: 0, count: matrix.count)
        vDSP_mtrans(matrix, 1, &out, 1, vDSP_Length(cols), vDSP_Length(rows))
        return out
    }
}

// MARK: - Tokenizer

final class EarlybirdTokenizer {
    private let idToToken: [String]
    private let specialIds: Set<Int>

    init(tokenizerURL: URL) throws {
        let data = try Data(contentsOf: tokenizerURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw OpenPlaudError.speechError("Invalid Earlybird tokenizer.json format.")
        }

        var specials = Set<Int>()
        var tokenMap: [Int: String] = [:]

        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let id = item["id"] as? Int, let content = item["content"] as? String {
                    tokenMap[id] = content
                    if (item["special"] as? Bool) == true {
                        specials.insert(id)
                    }
                }
            }
        }

        if let model = root["model"] as? [String: Any] {
            if let vocabDict = model["vocab"] as? [String: Int] {
                for (tok, id) in vocabDict where id >= 0 {
                    tokenMap[id] = tok
                }
            } else if let vocabList = model["vocab"] as? [[Any]] {
                for (id, entry) in vocabList.enumerated() {
                    if let tok = entry.first as? String {
                        tokenMap[id] = tok
                    }
                }
            }
        }

        guard let maxId = tokenMap.keys.max() else {
            throw OpenPlaudError.speechError("Earlybird tokenizer vocabulary is empty.")
        }
        var table = [String](repeating: "", count: maxId + 1)
        for (id, tok) in tokenMap where id >= 0 && id <= maxId {
            table[id] = tok
        }

        self.idToToken = table
        self.specialIds = specials
    }

    func isWordStart(_ tokenId: Int) -> Bool {
        guard tokenId >= 0 && tokenId < idToToken.count else { return false }
        return idToToken[tokenId].hasPrefix("\u{2581}")
    }

    func decodeTokens(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)

        for id in ids {
            guard id >= 0 && id < idToToken.count, !specialIds.contains(id) else {
                continue
            }
            let tok = idToToken[id]
            if tok.isEmpty { continue }
            if let byteVal = Self.parseByteFallback(tok) {
                bytes.append(byteVal)
            } else {
                let replaced = tok.replacingOccurrences(of: "\u{2581}", with: " ")
                bytes.append(contentsOf: replaced.utf8)
            }
        }

        var decoded = String(decoding: bytes, as: UTF8.self)
        if decoded.hasPrefix(" ") {
            decoded.removeFirst()
        }
        return decoded
    }

    func groupTokensIntoWords(
        ids: [Int],
        probs: [Float],
        segStartMs: Int,
        segEndMs: Int
    ) -> [WordResultItem] {
        guard !ids.isEmpty else { return [] }
        let count = min(ids.count, probs.count)
        guard count > 0 else { return [] }

        var rawWords: [(text: String, conf: Double)] = []
        var start = 0
        for i in 1...count {
            if i == count || isWordStart(ids[i]) {
                let sliceIds = Array(ids[start..<i])
                let text = decodeTokens(sliceIds).trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty {
                    var prod: Double = 1.0
                    for j in start..<i {
                        let p = Double(max(0.0, min(1.0, probs[j])))
                        prod *= p
                    }
                    rawWords.append((text: text, conf: max(0.0, min(1.0, prod))))
                }
                start = i
            }
        }

        guard !rawWords.isEmpty else { return [] }
        let sMs = max(0, segStartMs)
        let eMs = max(sMs, segEndMs)
        let span = max(0, eMs - sMs)
        let total = rawWords.count

        return rawWords.enumerated().map { idx, item in
            let wStart = sMs + Int((Double(span) * Double(idx) / Double(total)).rounded())
            let wEnd = max(wStart, sMs + Int((Double(span) * Double(idx + 1) / Double(total)).rounded()))
            return WordResultItem(
                word: item.text,
                startMs: wStart,
                endMs: min(eMs, wEnd),
                confidence: item.conf,
                timingSource: "earlybird_stream"
            )
        }
    }

    private static func parseByteFallback(_ token: String) -> UInt8? {
        guard token.count == 6,
              token.hasPrefix("<0x"),
              token.hasSuffix(">") else {
            return nil
        }
        let hexStart = token.index(token.startIndex, offsetBy: 3)
        let hexEnd = token.index(token.endIndex, offsetBy: -1)
        let hexStr = token[hexStart..<hexEnd]
        return UInt8(hexStr, radix: 16)
    }
}

// MARK: - Adaptive Energy VAD

struct VADSegment: Equatable {
    let startSample: Int
    let endSample: Int
    let startMs: Int
    let endMs: Int
}

enum AdaptiveEnergyVAD {
    static func detectSpeechSegments(
        samples: [Float],
        sampleRate: Int = 16000,
        frameMs: Int = 20,
        minSilenceMs: Int = 650,
        speechPadMs: Int = 200,
        maxSegmentMs: Int = 25000
    ) -> [VADSegment] {
        guard sampleRate > 0, !samples.isEmpty else { return [] }
        let frameLen = max(1, Int((Double(sampleRate) * Double(frameMs) / 1000.0).rounded()))
        let numFrames = samples.count / frameLen
        guard numFrames > 0 else { return [] }

        var rmsValues = [Float](repeating: 0, count: numFrames)
        for f in 0..<numFrames {
            let base = f * frameLen
            var meanSq: Float = 0
            samples.withUnsafeBufferPointer { ptr in
                vDSP_measqv(ptr.baseAddress! + base, 1, &meanSq, vDSP_Length(frameLen))
            }
            rmsValues[f] = sqrtf(max(0.0, meanSq))
        }

        let sortedRms = rmsValues.sorted()
        let p15Idx = min(sortedRms.count - 1, max(0, Int(Double(sortedRms.count - 1) * 0.15)))
        let noiseFloor = max(Float(0.002), sortedRms[p15Idx] * 2.2)
        let onThreshold = noiseFloor * 1.8
        let offThreshold = noiseFloor * 1.2

        let minSilenceFrames = max(1, Int((Double(minSilenceMs) / Double(frameMs)).rounded()))
        let padFrames = max(0, Int((Double(speechPadMs) / Double(frameMs)).rounded()))
        let maxFrames = max(1, Int((Double(maxSegmentMs) / Double(frameMs)).rounded()))
        let splitSearchFrames = max(1, Int((3000.0 / Double(frameMs)).rounded()))

        var rawRanges: [(Int, Int)] = []
        var inSpeech = false
        var segStart = 0
        var lastSpeechFrame = 0
        var silenceCount = 0

        for f in 0..<numFrames {
            let rms = rmsValues[f]
            if !inSpeech {
                if rms >= onThreshold {
                    inSpeech = true
                    segStart = f
                    lastSpeechFrame = f
                    silenceCount = 0
                }
            } else {
                if rms >= offThreshold {
                    lastSpeechFrame = f
                    silenceCount = 0
                } else {
                    silenceCount += 1
                    if silenceCount >= minSilenceFrames {
                        rawRanges.append((segStart, lastSpeechFrame + 1))
                        inSpeech = false
                        silenceCount = 0
                    }
                }
            }
        }
        if inSpeech {
            rawRanges.append((segStart, lastSpeechFrame + 1))
        }

        guard !rawRanges.isEmpty else { return [] }

        // Pad and split long segments at the quietest frame within the trailing 3 seconds.
        var finalRanges: [(Int, Int)] = []
        for (rawS, rawE) in rawRanges {
            var curS = max(0, rawS - padFrames)
            let totalE = min(numFrames, rawE + padFrames)
            while totalE - curS > maxFrames {
                let winEnd = min(totalE - 1, curS + maxFrames)
                let winStart = max(curS + 1, winEnd - splitSearchFrames)
                var quietIdx = winEnd
                var quietRms = Float.greatestFiniteMagnitude
                for k in winStart...winEnd {
                    if rmsValues[k] < quietRms {
                        quietRms = rmsValues[k]
                        quietIdx = k
                    }
                }
                finalRanges.append((curS, quietIdx))
                curS = quietIdx
            }
            if totalE > curS {
                finalRanges.append((curS, totalE))
            }
        }

        // Merge any tiny overlap caused by padding.
        var merged: [(Int, Int)] = []
        for (s, e) in finalRanges {
            if let last = merged.last, s <= last.1, (e - last.0) <= maxFrames {
                merged[merged.count - 1] = (last.0, max(last.1, e))
            } else {
                merged.append((s, e))
            }
        }

        return merged.map { sFrame, eFrame in
            let sSample = min(samples.count, sFrame * frameLen)
            let eSample = min(samples.count, eFrame * frameLen)
            let sMs = Int((Double(sSample) * 1000.0 / Double(sampleRate)).rounded())
            let eMs = max(sMs, Int((Double(eSample) * 1000.0 / Double(sampleRate)).rounded()))
            return VADSegment(startSample: sSample, endSample: eSample, startMs: sMs, endMs: eMs)
        }
    }
}

// MARK: - Model Manager

final class EarlybirdModelManager {
    static let requiredFiles = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "earlybird.safetensors"
    ]
    static let baseURLString = "https://huggingface.co/sahilmahendrakar/Earlybird-29M/resolve/main/"
    static let minWeightsBytes: Int64 = 10_000_000

    let modelDir: URL

    init(baseURL: URL) {
        self.modelDir = baseURL
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent("earlybird-29m", isDirectory: true)
    }

    func status() -> EarlybirdModelStatus {
        let fm = FileManager.default
        var allPresent = true
        var totalBytes: Int64 = 0
        var weightsBytes: Int64 = 0

        for name in Self.requiredFiles {
            let fileURL = modelDir.appendingPathComponent(name)
            guard fm.fileExists(atPath: fileURL.path),
                  let attrs = try? fm.attributesOfItem(atPath: fileURL.path),
                  let size = (attrs[.size] as? NSNumber)?.int64Value,
                  size > 0 else {
                allPresent = false
                continue
            }
            totalBytes += size
            if name == "earlybird.safetensors" {
                weightsBytes = size
            }
        }

        let installed = allPresent && weightsBytes >= Self.minWeightsBytes
        let message: String
        if installed {
            let mb = String(format: "%.1f", Double(totalBytes) / (1024.0 * 1024.0))
            message = "Earlybird-29M is installed (\(mb) MB) and ready offline."
        } else {
            message = "Earlybird-29M is available for on-demand download (~17 MB)."
        }

        return EarlybirdModelStatus(
            available: true,
            installed: installed,
            sizeBytes: installed ? totalBytes : 0,
            message: message
        )
    }

    func downloadModel() async throws -> EarlybirdModelStatus {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: modelDir, withIntermediateDirectories: true)
            AudioRecorderService.applyBackgroundReadableFileProtection(to: modelDir)
        } catch {
            throw OpenPlaudError.ioError("Failed to create Earlybird model directory: \(error.localizedDescription)")
        }

        for name in Self.requiredFiles {
            guard let remoteURL = URL(string: Self.baseURLString + name) else {
                throw OpenPlaudError.speechError("Invalid download URL for Earlybird file: \(name)")
            }
            let (tempDownloadedURL, response) = try await URLSession.shared.download(from: remoteURL)
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                try? fm.removeItem(at: tempDownloadedURL)
                throw OpenPlaudError.speechError("Failed to download \(name): HTTP \(http.statusCode)")
            }

            if name == "earlybird.safetensors" {
                let attrs = try fm.attributesOfItem(atPath: tempDownloadedURL.path)
                let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
                if size < Self.minWeightsBytes {
                    try? fm.removeItem(at: tempDownloadedURL)
                    throw OpenPlaudError.speechError(
                        "Downloaded earlybird.safetensors is unexpectedly small (\(size) bytes)."
                    )
                }
            }

            let destURL = modelDir.appendingPathComponent(name)
            let stagingURL = modelDir.appendingPathComponent("\(name).tmp")
            try? fm.removeItem(at: stagingURL)
            do {
                try fm.moveItem(at: tempDownloadedURL, to: stagingURL)
                if fm.fileExists(atPath: destURL.path) {
                    try fm.removeItem(at: destURL)
                }
                try fm.moveItem(at: stagingURL, to: destURL)
                AudioRecorderService.applyBackgroundReadableFileProtection(to: destURL)
            } catch {
                try? fm.removeItem(at: stagingURL)
                try? fm.removeItem(at: tempDownloadedURL)
                throw OpenPlaudError.ioError("Failed to store Earlybird file \(name): \(error.localizedDescription)")
            }
        }

        return status()
    }

    func deleteModel() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: modelDir.path) {
            try fm.removeItem(at: modelDir)
        }
    }
}

// MARK: - Pure-Swift Accelerate Earlybird-29M Inference Engine

final class EarlybirdSwiftEngine {
    private struct LinearWeight {
        let inDim: Int
        let outDim: Int
        /// Pre-transposed row-major [inDim, outDim] for single-call vDSP_mmul.
        let weightT: [Float]
        let bias: [Float]?

        func forward(_ input: [Float], rows: Int) -> [Float] {
            var out = [Float](repeating: 0, count: rows * outDim)
            guard rows > 0 else { return out }
            input.withUnsafeBufferPointer { aPtr in
                weightT.withUnsafeBufferPointer { bPtr in
                    vDSP_mmul(
                        aPtr.baseAddress!, 1,
                        bPtr.baseAddress!, 1,
                        &out, 1,
                        vDSP_Length(rows),
                        vDSP_Length(outDim),
                        vDSP_Length(inDim)
                    )
                }
            }
            if let bias = bias {
                for r in 0..<rows {
                    let base = r * outDim
                    for c in 0..<outDim {
                        out[base + c] += bias[c]
                    }
                }
            }
            return out
        }
    }

    private struct CausalConv1dWeight {
        let inChannels: Int
        let outChannels: Int
        let kernelSize: Int
        let stride: Int
        /// Pre-transposed shape [inChannels * kernelSize, outChannels]
        let weightT: [Float]
        let bias: [Float]
    }

    private struct EncoderLayerWeights {
        let inputNormGamma: [Float]
        let postAttnNormGamma: [Float]
        let qProj: LinearWeight
        let kProj: LinearWeight
        let vProj: LinearWeight
        let oProj: LinearWeight
        let fc1: LinearWeight
        let fc2: LinearWeight
        let backWindow: Int
        let aheadWindow: Int
    }

    private struct DecoderLayerWeights {
        let inputNormWeight: [Float]
        let postAttnNormWeight: [Float]
        let finalNormWeight: [Float]
        let selfQ: LinearWeight
        let selfK: LinearWeight
        let selfV: LinearWeight
        let selfO: LinearWeight
        let crossK: LinearWeight
        let crossV: LinearWeight
        let crossQ: LinearWeight
        let crossO: LinearWeight
        let fc1: LinearWeight
        let fc2: LinearWeight
    }

    let config: EarlybirdConfig
    let tokenizer: EarlybirdTokenizer

    private let compLogK: Float
    private let embedLinear: LinearWeight
    private let conv1: CausalConv1dWeight
    private let conv2: CausalConv1dWeight
    private let encoderLayers: [EncoderLayerWeights]
    private let encoderFinalNormGamma: [Float]

    /// Transposed tied embedding matrix [hiddenSize, vocabSize].
    private let embedTokensT: [Float]
    private let posEmb: [Float]
    private let posEmbRows: Int
    private let decoderLayers: [DecoderLayerWeights]
    private let decoderNormWeight: [Float]
    private let invFreq: [Float]

    init(modelDir: URL) throws {
        let configURL = modelDir.appendingPathComponent("config.json")
        let tokenizerURL = modelDir.appendingPathComponent("tokenizer.json")
        let weightsURL = modelDir.appendingPathComponent("earlybird.safetensors")

        let cfg = try EarlybirdConfig.load(from: configURL)
        let tok = try EarlybirdTokenizer(tokenizerURL: tokenizerURL)
        let tensors = try EarlybirdMath.unpackEarlybirdSafetensors(at: weightsURL)

        func requireTensor(_ key: String) throws -> EarlybirdTensor {
            guard let t = tensors[key] else {
                throw OpenPlaudError.speechError("Missing tensor '\(key)' in earlybird.safetensors.")
            }
            return t
        }

        func makeLinear(_ prefix: String, hasBias: Bool) throws -> LinearWeight {
            let w = try requireTensor(prefix + ".weight")
            guard w.shape.count == 2 else {
                throw OpenPlaudError.speechError("Expected 2D weight for '\(prefix).weight'.")
            }
            let outDim = w.shape[0]
            let inDim = w.shape[1]
            let weightT = EarlybirdMath.transpose2D(w.data, rows: outDim, cols: inDim)
            let bias: [Float]? = hasBias ? try requireTensor(prefix + ".bias").data : nil
            return LinearWeight(inDim: inDim, outDim: outDim, weightT: weightT, bias: bias)
        }

        func makeConv(_ prefix: String, stride: Int) throws -> CausalConv1dWeight {
            let w = try requireTensor(prefix + ".weight")
            let b = try requireTensor(prefix + ".bias")
            guard w.shape.count == 3 else {
                throw OpenPlaudError.speechError("Expected 3D conv weight for '\(prefix).weight'.")
            }
            let outC = w.shape[0]
            let inC = w.shape[1]
            let k = w.shape[2]
            let weightT = EarlybirdMath.transpose2D(w.data, rows: outC, cols: inC * k)
            return CausalConv1dWeight(
                inChannels: inC,
                outChannels: outC,
                kernelSize: k,
                stride: stride,
                weightT: weightT,
                bias: b.data
            )
        }

        let logKTensor = try requireTensor("model.encoder.embedder.comp.log_k")
        guard let logKVal = logKTensor.data.first else {
            throw OpenPlaudError.speechError("Empty tensor for comp.log_k.")
        }

        var encLayers: [EncoderLayerWeights] = []
        encLayers.reserveCapacity(cfg.numLayers)
        for i in 0..<cfg.numLayers {
            let p = "model.encoder.layers.\(i)"
            encLayers.append(
                EncoderLayerWeights(
                    inputNormGamma: try requireTensor("\(p).input_layernorm.gamma").data,
                    postAttnNormGamma: try requireTensor("\(p).post_attention_layernorm.gamma").data,
                    qProj: try makeLinear("\(p).self_attn.q_proj", hasBias: false),
                    kProj: try makeLinear("\(p).self_attn.k_proj", hasBias: false),
                    vProj: try makeLinear("\(p).self_attn.v_proj", hasBias: false),
                    oProj: try makeLinear("\(p).self_attn.o_proj", hasBias: false),
                    fc1: try makeLinear("\(p).mlp.fc1", hasBias: true),
                    fc2: try makeLinear("\(p).mlp.fc2", hasBias: true),
                    backWindow: cfg.slidingBack[i],
                    aheadWindow: cfg.slidingAhead[i]
                )
            )
        }

        var decLayers: [DecoderLayerWeights] = []
        decLayers.reserveCapacity(cfg.numLayers)
        for i in 0..<cfg.numLayers {
            let p = "model.decoder.layers.\(i)"
            decLayers.append(
                DecoderLayerWeights(
                    inputNormWeight: try requireTensor("\(p).input_layernorm.weight").data,
                    postAttnNormWeight: try requireTensor("\(p).post_attention_layernorm.weight").data,
                    finalNormWeight: try requireTensor("\(p).final_layernorm.weight").data,
                    selfQ: try makeLinear("\(p).self_attn.q_proj", hasBias: false),
                    selfK: try makeLinear("\(p).self_attn.k_proj", hasBias: false),
                    selfV: try makeLinear("\(p).self_attn.v_proj", hasBias: false),
                    selfO: try makeLinear("\(p).self_attn.o_proj", hasBias: false),
                    crossK: try makeLinear("\(p).encoder_attn.k_proj", hasBias: false),
                    crossV: try makeLinear("\(p).encoder_attn.v_proj", hasBias: false),
                    crossQ: try makeLinear("\(p).encoder_attn.q_proj", hasBias: false),
                    crossO: try makeLinear("\(p).encoder_attn.o_proj", hasBias: false),
                    fc1: try makeLinear("\(p).mlp.fc1", hasBias: true),
                    fc2: try makeLinear("\(p).mlp.fc2", hasBias: true)
                )
            )
        }

        let embedTensor = try requireTensor("model.decoder.embed_tokens.weight")
        guard embedTensor.shape.count == 2,
              embedTensor.shape[0] == cfg.vocabSize,
              embedTensor.shape[1] == cfg.hiddenSize else {
            throw OpenPlaudError.speechError("Unexpected embed_tokens.weight shape.")
        }

        let posEmbTensor = try requireTensor("model.decoder.pos_emb.weight")
        guard posEmbTensor.shape.count == 2, posEmbTensor.shape[1] == cfg.hiddenSize else {
            throw OpenPlaudError.speechError("Unexpected decoder.pos_emb.weight shape.")
        }

        self.config = cfg
        self.tokenizer = tok
        self.compLogK = logKVal
        self.embedLinear = try makeLinear("model.encoder.embedder.linear", hasBias: false)
        self.conv1 = try makeConv("model.encoder.embedder.conv1", stride: 2)
        self.conv2 = try makeConv("model.encoder.embedder.conv2", stride: 2)
        self.encoderLayers = encLayers
        self.encoderFinalNormGamma = try requireTensor("model.encoder.final_norm.gamma").data
        self.embedTokensT = EarlybirdMath.transpose2D(
            embedTensor.data,
            rows: cfg.vocabSize,
            cols: cfg.hiddenSize
        )
        self.posEmb = posEmbTensor.data
        self.posEmbRows = posEmbTensor.shape[0]
        self.decoderLayers = decLayers
        self.decoderNormWeight = try requireTensor("model.decoder.norm.weight").data
        self.invFreq = EarlybirdMath.computeInvFreq(
            headDim: cfg.headDim,
            partialRotaryFactor: cfg.partialRotaryFactor,
            ropeTheta: cfg.ropeTheta
        )
    }

    // MARK: - Public Transcription API

    func transcribeFile(
        wavURL: URL,
        durationMs: Int,
        progressCb: ((Int, Int, SegmentResultItem) -> Void)? = nil
    ) throws -> [SegmentResultItem] {
        var (samples, sr) = try SpectrogramDSP.readCanonicalWav(url: wavURL)
        guard !samples.isEmpty else { return [] }
        if sr != config.sampleRate {
            samples = Self.resampleLinear(samples, from: sr, to: config.sampleRate)
        }

        let vadSegments = AdaptiveEnergyVAD.detectSpeechSegments(
            samples: samples,
            sampleRate: config.sampleRate,
            frameMs: 20,
            minSilenceMs: 650,
            speechPadMs: 200,
            maxSegmentMs: 25000
        )
        guard !vadSegments.isEmpty else { return [] }

        var allWords: [WordResultItem] = []
        let upperBoundMs = durationMs > 0 ? durationMs : Int.max

        for seg in vadSegments {
            let chunk = Array(samples[seg.startSample..<seg.endSample])
            let durationSec = Double(chunk.count) / Double(config.sampleRate)
            if durationSec < 0.12 { continue }

            let (tokenIds, tokenProbs) = transcribeChunk(samples: chunk)
            let clampedSegStart = max(0, min(upperBoundMs, seg.startMs))
            let clampedSegEnd = max(clampedSegStart, min(upperBoundMs, seg.endMs))
            let words = tokenizer.groupTokensIntoWords(
                ids: tokenIds,
                probs: tokenProbs,
                segStartMs: clampedSegStart,
                segEndMs: clampedSegEnd
            )
            if words.isEmpty { continue }
            allWords.append(contentsOf: words)
        }

        guard let first = allWords.first, let last = allWords.last else {
            return []
        }

        let startMs = max(0, min(upperBoundMs, first.startMs))
        let endMs = max(startMs, min(upperBoundMs, last.endMs))
        let unifiedText = allWords
            .map { $0.word }
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !unifiedText.isEmpty else {
            return []
        }

        let unifiedSegment = SegmentResultItem(
            startMs: startMs,
            endMs: endMs,
            text: unifiedText,
            pauseBeforeMs: startMs,
            words: allWords
        )
        progressCb?(0, 1, unifiedSegment)
        return [unifiedSegment]
    }

    func transcribeChunk(samples: [Float]) -> (tokenIds: [Int], tokenProbs: [Float]) {
        let encOut = encode(samples: samples)
        guard encOut.seqLen > 0 else { return ([], []) }
        let durationSec = Double(samples.count) / Double(config.sampleRate)
        let maxNew = min(256, max(4, Int(durationSec * 6.5) + 4))
        return decode(encoderHidden: encOut.hidden, encSeqLen: encOut.seqLen, maxNewTokens: maxNew)
    }

    // MARK: - Encoder

    private func encode(samples: [Float]) -> (hidden: [Float], seqLen: Int) {
        let frameLen = config.frameLen
        let numFrames = samples.count / frameLen
        guard numFrames > 0 else { return ([], 0) }

        let d = config.hiddenSize
        var feat = [Float](repeating: 0, count: numFrames * frameLen)
        for f in 0..<numFrames {
            let base = f * frameLen
            let frameSlice = Array(samples[base..<(base + frameLen)])
            let normed = EarlybirdMath.cmvn(frameSlice)
            let comp = EarlybirdMath.asinhCompress(normed, logK: compLogK)
            feat.replaceSubrange(base..<(base + frameLen), with: comp)
        }

        let h = EarlybirdMath.silu(embedLinear.forward(feat, rows: numFrames))

        // Causal Conv1d #1 + trailing silence padding matching earlybird.py._pad_frames().
        let c1Out = runCausalConv1dWithTrailingPad(input: h, inputLen: numFrames, conv: conv1)
        let c1Act = EarlybirdMath.silu(c1Out.output)

        // Causal Conv1d #2 + trailing silence padding matching earlybird.py._pad_frames().
        let c2Out = runCausalConv1dWithTrailingPad(input: c1Act, inputLen: c1Out.outputLen, conv: conv2)
        var x = c2Out.output
        let seqLen = c2Out.outputLen
        guard seqLen > 0 else { return ([], 0) }

        let numHeads = config.numHeads
        let headDim = config.headDim
        let scale = 1.0 / sqrtf(Float(headDim))

        for layer in encoderLayers {
            let norm1 = EarlybirdMath.layerNorm(x, weight: layer.inputNormGamma, unitOffset: true)
            let q = layer.qProj.forward(norm1, rows: seqLen)
            let k = layer.kProj.forward(norm1, rows: seqLen)
            let v = layer.vProj.forward(norm1, rows: seqLen)

            var attnCtx = [Float](repeating: 0, count: seqLen * d)
            var scores = [Float](repeating: 0, count: seqLen)

            for head in 0..<numHeads {
                let hOffset = head * headDim
                for qi in 0..<seqLen {
                    let kStart = max(0, qi - layer.backWindow + 1)
                    let kEnd = min(seqLen - 1, qi + layer.aheadWindow)
                    let count = kEnd - kStart + 1
                    guard count > 0 else { continue }

                    let qBase = qi * d + hOffset
                    var maxScore: Float = -.greatestFiniteMagnitude
                    for ki in kStart...kEnd {
                        let kBase = ki * d + hOffset
                        var dot: Float = 0
                        q.withUnsafeBufferPointer { qPtr in
                            k.withUnsafeBufferPointer { kPtr in
                                vDSP_dotpr(
                                    qPtr.baseAddress! + qBase, 1,
                                    kPtr.baseAddress! + kBase, 1,
                                    &dot,
                                    vDSP_Length(headDim)
                                )
                            }
                        }
                        let s = dot * scale
                        scores[ki - kStart] = s
                        if s > maxScore { maxScore = s }
                    }

                    var sumExp: Float = 0
                    for idx in 0..<count {
                        let w = expf(scores[idx] - maxScore)
                        scores[idx] = w
                        sumExp += w
                    }
                    let invSum = 1.0 / max(sumExp, 1e-12)

                    let outBase = qi * d + hOffset
                    for ki in kStart...kEnd {
                        let weight = scores[ki - kStart] * invSum
                        let vBase = ki * d + hOffset
                        for dimIdx in 0..<headDim {
                            attnCtx[outBase + dimIdx] += weight * v[vBase + dimIdx]
                        }
                    }
                }
            }

            let oProj = layer.oProj.forward(attnCtx, rows: seqLen)
            for i in 0..<(seqLen * d) {
                x[i] += oProj[i]
            }

            let norm2 = EarlybirdMath.layerNorm(x, weight: layer.postAttnNormGamma, unitOffset: true)
            let mlpMid = EarlybirdMath.gelu(layer.fc1.forward(norm2, rows: seqLen))
            let mlpOut = layer.fc2.forward(mlpMid, rows: seqLen)
            for i in 0..<(seqLen * d) {
                x[i] += mlpOut[i]
            }
        }

        let finalEnc = EarlybirdMath.layerNorm(x, weight: encoderFinalNormGamma, unitOffset: true)
        return (finalEnc, seqLen)
    }

    /// Runs a causal Conv1d over time-major input `[inputLen, inChannels]` with left pad `k - 1`
    /// and trailing silence frames matching `earlybird.py._pad_frames()`, returning `[outputLen, outChannels]`.
    private func runCausalConv1dWithTrailingPad(
        input: [Float],
        inputLen: Int,
        conv: CausalConv1dWeight
    ) -> (output: [Float], outputLen: Int) {
        guard inputLen > 0 else { return ([], 0) }
        let k = conv.kernelSize
        let s = conv.stride
        let inC = conv.inChannels
        let outC = conv.outChannels
        let leftPad = k - 1
        let outLen = (inputLen + k - 2) / s + 1
        let needRight = max(0, s * (outLen - 1) + 1 - inputLen)
        let totalLen = leftPad + inputLen + needRight

        // Build column matrix [outLen, inC * k] for im2col + vDSP_mmul.
        // Weight shape is [outC, inC * k], so transpose or compute via im2col * weight^T.
        let patchDim = inC * k
        var padded = [Float](repeating: 0, count: totalLen * inC)
        padded.replaceSubrange((leftPad * inC)..<((leftPad + inputLen) * inC), with: input)

        // PyTorch conv1d weights are [outC, inC, k] (channel-major, kernel-minor).
        var im2col = [Float](repeating: 0, count: outLen * patchDim)
        for t in 0..<outLen {
            let tStart = t * s
            let rowBase = t * patchDim
            for c in 0..<inC {
                let cBase = rowBase + c * k
                for ki in 0..<k {
                    im2col[cBase + ki] = padded[(tStart + ki) * inC + c]
                }
            }
        }

        var out = [Float](repeating: 0, count: outLen * outC)
        im2col.withUnsafeBufferPointer { aPtr in
            conv.weightT.withUnsafeBufferPointer { bPtr in
                vDSP_mmul(
                    aPtr.baseAddress!, 1,
                    bPtr.baseAddress!, 1,
                    &out, 1,
                    vDSP_Length(outLen),
                    vDSP_Length(outC),
                    vDSP_Length(patchDim)
                )
            }
        }
        for t in 0..<outLen {
            let base = t * outC
            for oc in 0..<outC {
                out[base + oc] += conv.bias[oc]
            }
        }
        return (out, outLen)
    }

    // MARK: - Decoder

    private func decode(
        encoderHidden: [Float],
        encSeqLen: Int,
        maxNewTokens: Int
    ) -> (tokenIds: [Int], tokenProbs: [Float]) {
        let d = config.hiddenSize
        let numHeads = config.numHeads
        let headDim = config.headDim
        let scale = 1.0 / sqrtf(Float(headDim))

        // Add decoder positional embeddings to encoder output once per segment.
        var encPos = [Float](repeating: 0, count: encSeqLen * d)
        for t in 0..<encSeqLen {
            let pIdx = min(t, max(0, posEmbRows - 1))
            let encBase = t * d
            let posBase = pIdx * d
            for c in 0..<d {
                encPos[encBase + c] = encoderHidden[encBase + c] + posEmb[posBase + c]
            }
        }

        // Precompute cross-attention K and V reshaped as [H, encSeqLen, headDim].
        var crossK: [[[Float]]] = []
        var crossV: [[[Float]]] = []
        crossK.reserveCapacity(config.numLayers)
        crossV.reserveCapacity(config.numLayers)

        for layer in decoderLayers {
            let rawK = layer.crossK.forward(encPos, rows: encSeqLen)
            let rawV = layer.crossV.forward(encPos, rows: encSeqLen)
            var headK = [[Float]](repeating: [Float](repeating: 0, count: encSeqLen * headDim), count: numHeads)
            var headV = [[Float]](repeating: [Float](repeating: 0, count: encSeqLen * headDim), count: numHeads)
            for t in 0..<encSeqLen {
                for h in 0..<numHeads {
                    let src = t * d + h * headDim
                    let dst = t * headDim
                    for j in 0..<headDim {
                        headK[h][dst + j] = rawK[src + j]
                        headV[h][dst + j] = rawV[src + j]
                    }
                }
            }
            crossK.append(headK)
            crossV.append(headV)
        }

        // Self-attention KV cache per layer and head: [layer][head] flat [seq, headDim].
        var kCache = Array(repeating: Array(repeating: [Float](), count: numHeads), count: config.numLayers)
        var vCache = Array(repeating: Array(repeating: [Float](), count: numHeads), count: config.numLayers)
        for l in 0..<config.numLayers {
            for h in 0..<numHeads {
                kCache[l][h].reserveCapacity((maxNewTokens + 1) * headDim)
                vCache[l][h].reserveCapacity((maxNewTokens + 1) * headDim)
            }
        }

        var tokenIds: [Int] = []
        var tokenProbs: [Float] = []
        var currentToken = config.bosTokenId
        var scores = [Float](repeating: 0, count: max(encSeqLen, maxNewTokens + 2))
        var logits = [Float](repeating: 0, count: config.vocabSize)

        for pos in 0..<maxNewTokens {
            var h = lookupEmbedding(tokenId: currentToken)

            for (layerIdx, layer) in decoderLayers.enumerated() {
                let norm1 = EarlybirdMath.layerNorm(h, weight: layer.inputNormWeight, unitOffset: false)
                let qAll = layer.selfQ.forward(norm1, rows: 1)
                let kAll = layer.selfK.forward(norm1, rows: 1)
                let vAll = layer.selfV.forward(norm1, rows: 1)

                var selfCtx = [Float](repeating: 0, count: d)
                let cacheLen = pos + 1

                for head in 0..<numHeads {
                    let hOff = head * headDim
                    let qHead = EarlybirdMath.applyPartialRoPE(
                        Array(qAll[hOff..<(hOff + headDim)]),
                        pos: pos,
                        invFreq: invFreq
                    )
                    let kHead = EarlybirdMath.applyPartialRoPE(
                        Array(kAll[hOff..<(hOff + headDim)]),
                        pos: pos,
                        invFreq: invFreq
                    )
                    let vHead = Array(vAll[hOff..<(hOff + headDim)])

                    kCache[layerIdx][head].append(contentsOf: kHead)
                    vCache[layerIdx][head].append(contentsOf: vHead)

                    var maxScore: Float = -.greatestFiniteMagnitude
                    for t in 0..<cacheLen {
                        let base = t * headDim
                        var dot: Float = 0
                        qHead.withUnsafeBufferPointer { qPtr in
                            kCache[layerIdx][head].withUnsafeBufferPointer { kPtr in
                                vDSP_dotpr(
                                    qPtr.baseAddress!, 1,
                                    kPtr.baseAddress! + base, 1,
                                    &dot,
                                    vDSP_Length(headDim)
                                )
                            }
                        }
                        let s = dot * scale
                        scores[t] = s
                        if s > maxScore { maxScore = s }
                    }

                    var sumExp: Float = 0
                    for t in 0..<cacheLen {
                        let w = expf(scores[t] - maxScore)
                        scores[t] = w
                        sumExp += w
                    }
                    let invSum = 1.0 / max(sumExp, 1e-12)

                    for t in 0..<cacheLen {
                        let w = scores[t] * invSum
                        let base = t * headDim
                        for j in 0..<headDim {
                            selfCtx[hOff + j] += w * vCache[layerIdx][head][base + j]
                        }
                    }
                }

                let selfOut = layer.selfO.forward(selfCtx, rows: 1)
                for i in 0..<d {
                    h[i] += selfOut[i]
                }

                // Cross-attention
                let norm2 = EarlybirdMath.layerNorm(h, weight: layer.postAttnNormWeight, unitOffset: false)
                let cqAll = layer.crossQ.forward(norm2, rows: 1)
                var crossCtx = [Float](repeating: 0, count: d)

                for head in 0..<numHeads {
                    let hOff = head * headDim
                    var maxScore: Float = -.greatestFiniteMagnitude
                    for t in 0..<encSeqLen {
                        let base = t * headDim
                        var dot: Float = 0
                        cqAll.withUnsafeBufferPointer { qPtr in
                            crossK[layerIdx][head].withUnsafeBufferPointer { kPtr in
                                vDSP_dotpr(
                                    qPtr.baseAddress! + hOff, 1,
                                    kPtr.baseAddress! + base, 1,
                                    &dot,
                                    vDSP_Length(headDim)
                                )
                            }
                        }
                        let s = dot * scale
                        scores[t] = s
                        if s > maxScore { maxScore = s }
                    }

                    var sumExp: Float = 0
                    for t in 0..<encSeqLen {
                        let w = expf(scores[t] - maxScore)
                        scores[t] = w
                        sumExp += w
                    }
                    let invSum = 1.0 / max(sumExp, 1e-12)

                    for t in 0..<encSeqLen {
                        let w = scores[t] * invSum
                        let base = t * headDim
                        for j in 0..<headDim {
                            crossCtx[hOff + j] += w * crossV[layerIdx][head][base + j]
                        }
                    }
                }

                let crossOut = layer.crossO.forward(crossCtx, rows: 1)
                for i in 0..<d {
                    h[i] += crossOut[i]
                }

                // SwiGLU MLP
                let norm3 = EarlybirdMath.layerNorm(h, weight: layer.finalNormWeight, unitOffset: false)
                let mlp1 = layer.fc1.forward(norm3, rows: 1)
                let mlpAct = EarlybirdMath.swiglu(mlp1)
                let mlpOut = layer.fc2.forward(mlpAct, rows: 1)
                for i in 0..<d {
                    h[i] += mlpOut[i]
                }
            }

            let finalNorm = EarlybirdMath.layerNorm(h, weight: decoderNormWeight, unitOffset: false)
            finalNorm.withUnsafeBufferPointer { hPtr in
                embedTokensT.withUnsafeBufferPointer { ePtr in
                    vDSP_mmul(
                        hPtr.baseAddress!, 1,
                        ePtr.baseAddress!, 1,
                        &logits, 1,
                        1,
                        vDSP_Length(config.vocabSize),
                        vDSP_Length(d)
                    )
                }
            }

            let logp = EarlybirdMath.logSoftmax(logits)
            var bestId = 0
            var bestLogP: Float = -.greatestFiniteMagnitude
            for v in 0..<config.vocabSize {
                if logp[v] > bestLogP {
                    bestLogP = logp[v]
                    bestId = v
                }
            }

            if bestId == config.eosTokenId {
                break
            }
            tokenIds.append(bestId)
            tokenProbs.append(expf(bestLogP))
            currentToken = bestId
        }

        return (tokenIds, tokenProbs)
    }

    private func lookupEmbedding(tokenId: Int) -> [Float] {
        let clampedId = max(0, min(config.vocabSize - 1, tokenId))
        let d = config.hiddenSize
        let v = config.vocabSize
        var out = [Float](repeating: 0, count: d)
        for i in 0..<d {
            out[i] = embedTokensT[i * v + clampedId]
        }
        return out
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
}
