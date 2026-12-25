import Foundation
#if canImport(llama)
import llama
#endif

// MARK: - Chat Template Formatter

enum GGUFChatTemplateFormatter {
    enum DetectedFamily: Equatable {
        case spark2_5
        case chatMLThinking
        case genericTemplate
        case chatMLFallback
    }

    static func detectFamily(template: String?, modelName: String?) -> DetectedFamily {
        let tmpl = template ?? ""
        let lowerModel = (modelName ?? "").lowercased()

        if tmpl.contains("<|Bot|>") || tmpl.contains("spark2_5") || lowerModel.contains("spark") {
            return .spark2_5
        }
        if tmpl.contains("<|im_start|>") && tmpl.contains("<think>") {
            return .chatMLThinking
        }
        if !tmpl.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return .genericTemplate
        }
        return .chatMLFallback
    }

    static func formatPrompt(
        family: DetectedFamily,
        systemPrompt: String,
        userPrompt: String,
        thinkingEnabled: Bool
    ) -> String {
        switch family {
        case .spark2_5:
            let bos = "<\u{FF5C}start\u{2581}of\u{2581}sentence\u{FF5C}>"
            let eos = "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>"
            let systemBlock = "\(bos)<|System|>\nyou are a helpful assistant.\n\n\(systemPrompt)\(eos)"
            let userBlock = "\(bos)<|User|>\(userPrompt)\(eos)"
            let genBlock = thinkingEnabled ? "\(bos)<|Bot|><think>" : "\(bos)<|Bot|></think>"
            return systemBlock + userBlock + genBlock

        case .chatMLThinking:
            let prefix = "<|im_start|>system\n\(systemPrompt)<|im_end|>\n<|im_start|>user\n\(userPrompt)<|im_end|>\n<|im_start|>assistant\n"
            return prefix + (thinkingEnabled ? "<think>\n" : "<think>\n\n</think>\n")

        case .genericTemplate, .chatMLFallback:
            return "<|im_start|>system\n\(systemPrompt)<|im_end|>\n<|im_start|>user\n\(userPrompt)<|im_end|>\n<|im_start|>assistant\n"
        }
    }
}

// MARK: - Response Cleaner

enum GGUFResponseCleaner {
    private static let thinkBlockRegex = try! NSRegularExpression(
        pattern: #"<think>.*?</think>"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )
    private static let leadingOrphanCloseThinkRegex = try! NSRegularExpression(
        pattern: #"^\s*</think>\s*"#,
        options: [.caseInsensitive]
    )

    static func stripThinkingTags(_ raw: String) -> String {
        var result = raw

        let fullRange = NSRange(result.startIndex..<result.endIndex, in: result)
        result = thinkBlockRegex.stringByReplacingMatches(
            in: result,
            options: [],
            range: fullRange,
            withTemplate: ""
        )

        if let unclosedRange = result.range(of: "<think>", options: .caseInsensitive) {
            let prefix = String(result[..<unclosedRange.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            result = prefix.isEmpty ? "" : prefix
        }

        let orphanRange = NSRange(result.startIndex..<result.endIndex, in: result)
        result = leadingOrphanCloseThinkRegex.stringByReplacingMatches(
            in: result,
            options: [],
            range: orphanRange,
            withTemplate: ""
        )

        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func cleanOutput(_ raw: String, originalChunk: String) -> String {
        let stripped = stripThinkingTags(raw)
        return AppleFoundationRefinementProvider.sanitizePlainStringResponse(
            stripped,
            originalChunk: originalChunk
        )
    }
}

// MARK: - Local GGUF Refinement Provider

final class LocalGGUFRefinementProvider: RefinementProviderProtocol {
    static let minContextTokens: UInt32 = 2048
    static let maxContextTokens: UInt32 = 16384
    static let thinkingBudgetTokens: Int = 512
    static let maxWordsPerChunk: Int = 5000

    static func computeDynamicContextTokens(
        estimatedInputTokens: Int,
        thinkingEnabled: Bool,
        modelMaxCtx: Int
    ) -> UInt32 {
        let safeInput = max(0, estimatedInputTokens)
        let outputBudget = max(256, Int((Double(safeInput) * 1.35).rounded(.up)) + 128)
        let thinkBudget = thinkingEnabled ? thinkingBudgetTokens + 32 : 0
        let rawNeeded = safeInput + outputBudget + thinkBudget + 256
        let rounded = ((rawNeeded + 511) / 512) * 512
        let upperBound = min(Int(maxContextTokens), max(Int(minContextTokens), modelMaxCtx))
        return UInt32(max(Int(minContextTokens), min(rounded, upperBound)))
    }

    let providerName = "local_llm"
    let modelName: String
    let modelURL: URL?
    let thinkingEnabled: Bool
    let promptVersion = OpenPlaudConstants.promptVersion
    let chunkRunnerOverride: ((_ prompt: String, _ chunk: String, _ thinkingEnabled: Bool) async throws -> String)?

    init(
        modelName: String,
        modelURL: URL? = nil,
        thinkingEnabled: Bool = false,
        chunkRunnerOverride: ((_ prompt: String, _ chunk: String, _ thinkingEnabled: Bool) async throws -> String)? = nil
    ) {
        self.modelName = modelName
        self.modelURL = modelURL
        self.thinkingEnabled = thinkingEnabled
        self.chunkRunnerOverride = chunkRunnerOverride
    }

    func refine(segments: [SegmentInputItem], customTerms: [String]) async throws -> RefinementResultItem {
        let instructions = AppleFoundationRefinementProvider.buildInstructions(customTerms: customTerms)

        struct PreparedSegment {
            let id: String
            let marker: String?
            let chunkRange: Range<Int>
        }

        var preparedSegments: [PreparedSegment] = []
        preparedSegments.reserveCapacity(segments.count)
        var flatChunks: [String] = []

        for segment in segments {
            let (marker, body) = TextTitleMarkerHelper.splitLeadingTitleMarker(segment.text)
            if body.isEmpty {
                let idx = flatChunks.count
                preparedSegments.append(PreparedSegment(id: segment.id, marker: marker, chunkRange: idx..<idx))
                continue
            }

            let chunks = AppleFoundationRefinementProvider.splitIntoSentenceChunks(
                body,
                maxWordsPerChunk: Self.maxWordsPerChunk
            )
            let start = flatChunks.count
            flatChunks.append(contentsOf: chunks)
            preparedSegments.append(PreparedSegment(id: segment.id, marker: marker, chunkRange: start..<flatChunks.count))
        }

        var cleanedOutputs: [String] = []
        cleanedOutputs.reserveCapacity(flatChunks.count)

        if !flatChunks.isEmpty {
            if let runner = chunkRunnerOverride {
                let family = GGUFChatTemplateFormatter.detectFamily(template: nil, modelName: modelName)
                for chunk in flatChunks {
                    let prompt = GGUFChatTemplateFormatter.formatPrompt(
                        family: family,
                        systemPrompt: instructions,
                        userPrompt: chunk,
                        thinkingEnabled: thinkingEnabled
                    )
                    let raw = try await runner(prompt, chunk, thinkingEnabled)
                    let cleaned = GGUFResponseCleaner.cleanOutput(raw, originalChunk: chunk)
                    cleanedOutputs.append(cleaned.isEmpty ? chunk : cleaned)
                }
            } else {
                #if canImport(llama)
                guard let resolvedURL = modelURL else {
                    throw OpenPlaudError.refinementError(
                        "No local GGUF model file path is available for \(modelName)."
                    )
                }
                let resolvedModelName = modelName
                let resolvedThinking = thinkingEnabled
                let chunksSnapshot = flatChunks
                cleanedOutputs = try await Task.detached(priority: .userInitiated) {
                    try LlamaCppInferenceEngine.runChunks(
                        modelURL: resolvedURL,
                        modelName: resolvedModelName,
                        systemPrompt: instructions,
                        chunks: chunksSnapshot,
                        thinkingEnabled: resolvedThinking
                    )
                }.value
                #else
                throw OpenPlaudError.refinementError(LocalGGUFModelManager.runtimeMessage)
                #endif
            }
        }

        var segmentMap: [String: String] = [:]
        var nonEmptyParts: [String] = []

        for prepared in preparedSegments {
            if prepared.chunkRange.isEmpty {
                let finalText = prepared.marker ?? ""
                segmentMap[prepared.id] = finalText
                if !finalText.isEmpty {
                    nonEmptyParts.append(finalText)
                }
                continue
            }

            let finalBody = cleanedOutputs[prepared.chunkRange].joined(separator: " ")
            let finalText: String
            if let marker = prepared.marker {
                finalText = (finalBody == marker || finalBody.hasPrefix("\(marker) "))
                    ? finalBody
                    : "\(marker) \(finalBody)"
            } else {
                finalText = finalBody
            }
            segmentMap[prepared.id] = finalText
            if !finalText.isEmpty {
                nonEmptyParts.append(finalText)
            }
        }

        let fullText = nonEmptyParts.joined(separator: "\n\n")
        let (retentionScore, flaggedIds) = RetentionGuardrail.computeRetentionScore(
            rawSegments: segments,
            refinedMap: segmentMap
        )

        return RefinementResultItem(
            provider: providerName,
            modelName: modelName,
            promptVersion: promptVersion,
            segmentMap: segmentMap,
            fullText: fullText,
            retentionScore: retentionScore,
            flaggedSegmentIds: flaggedIds
        )
    }
}

// MARK: - llama.cpp Metal Engine (b13707)

#if canImport(llama)
private enum LlamaCppInferenceEngine {
    private static let ensureBackendInit: Void = {
        llama_backend_init()
    }()

    static func runChunks(
        modelURL: URL,
        modelName: String,
        systemPrompt: String,
        chunks: [String],
        thinkingEnabled: Bool
    ) throws -> [String] {
        _ = ensureBackendInit

        var mParams = llama_model_default_params()
        mParams.n_gpu_layers = -1
        mParams.load_mode = LLAMA_LOAD_MODE_MMAP

        guard let model = llama_model_load_from_file(modelURL.path, mParams) else {
            throw OpenPlaudError.refinementError(
                "Failed to load local GGUF model: \(modelURL.lastPathComponent)."
            )
        }
        defer { llama_model_free(model) }

        guard let vocab = llama_model_get_vocab(model) else {
            throw OpenPlaudError.refinementError("Failed to access vocabulary from local GGUF model.")
        }

        let tmplC = llama_model_chat_template(model, nil)
        let tmplStr = tmplC.map { String(cString: $0) }
        let family = GGUFChatTemplateFormatter.detectFamily(template: tmplStr, modelName: modelName)

        let prompts: [String] = chunks.map { chunk in
            if family == .genericTemplate,
               let tmplC = tmplC,
               let applied = formatGenericTemplate(
                   tmplC: tmplC,
                   systemPrompt: systemPrompt,
                   userPrompt: chunk
               ) {
                return applied
            }
            return GGUFChatTemplateFormatter.formatPrompt(
                family: family,
                systemPrompt: systemPrompt,
                userPrompt: chunk,
                thinkingEnabled: thinkingEnabled
            )
        }

        let tokenizedPrompts = prompts.map {
            tokenize(vocab: vocab, text: $0, addSpecial: false, parseSpecial: true)
        }
        let maxPromptTokens = tokenizedPrompts.map(\.count).max() ?? 0
        let rawMaxCtx = Int(llama_model_n_ctx_train(model))
        let modelMaxCtx = rawMaxCtx > 0 ? rawMaxCtx : Int(LocalGGUFRefinementProvider.maxContextTokens)
        let chosenCtx = LocalGGUFRefinementProvider.computeDynamicContextTokens(
            estimatedInputTokens: maxPromptTokens,
            thinkingEnabled: thinkingEnabled,
            modelMaxCtx: modelMaxCtx
        )

        var cParams = llama_context_default_params()
        cParams.n_ctx = chosenCtx
        cParams.n_batch = 512
        cParams.n_ubatch = 512
        cParams.n_seq_max = 1
        let threads = Int32(max(2, min(6, ProcessInfo.processInfo.activeProcessorCount - 2)))
        cParams.n_threads = threads
        cParams.n_threads_batch = threads
        cParams.offload_kqv = true
        cParams.swa_full = false
        cParams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        cParams.type_k = GGML_TYPE_Q8_0
        cParams.type_v = GGML_TYPE_Q8_0

        guard let ctx = llama_init_from_model(model, cParams) else {
            throw OpenPlaudError.refinementError(
                "Failed to initialize llama.cpp context (\(chosenCtx) tokens)."
            )
        }
        defer { llama_free(ctx) }

        guard let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params()) else {
            throw OpenPlaudError.refinementError("Failed to initialize llama.cpp sampler.")
        }
        defer { llama_sampler_free(sampler) }

        llama_sampler_chain_add(
            sampler,
            llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.05, 0.0, 0.0)
        )
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.90, 1))
        llama_sampler_chain_add(sampler, llama_sampler_init_min_p(0.05, 1))
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.15))
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(42))

        guard let batch = llama_batch_ext_init(ctx) else {
            throw OpenPlaudError.refinementError("Failed to initialize llama.cpp batch.")
        }
        defer { llama_batch_ext_free(batch) }

        let decodeStep: ([llama_token], inout Int) -> Int32 = { tokens, posCursor in
            llama_batch_ext_clear(batch)
            var lastIdx: Int32 = -1
            for tok in tokens {
                let bIdx = llama_batch_ext_add_token(batch, 0, tok)
                guard bIdx >= 0 else { return -1 }
                var pos = llama_pos(posCursor)
                llama_batch_ext_set_pos(batch, bIdx, &pos)
                posCursor += 1
                lastIdx = bIdx
            }
            if lastIdx >= 0 {
                llama_batch_ext_set_output_logits(batch, lastIdx, true)
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
        }

        let endThinkTokens = tokenize(
            vocab: vocab,
            text: family == .spark2_5 ? "</think>" : "</think>\n",
            addSpecial: false,
            parseSpecial: true
        )
        let promptOpensThink = thinkingEnabled && (family == .spark2_5 || family == .chatMLThinking)

        var results: [String] = []
        results.reserveCapacity(chunks.count)

        for (chunkIndex, chunk) in chunks.enumerated() {
            let promptTokens = tokenizedPrompts[chunkIndex]
            guard promptTokens.count + 32 < Int(chosenCtx) else {
                throw OpenPlaudError.refinementError(
                    "Transcript chunk (\(promptTokens.count) tokens) exceeds local model context window (\(chosenCtx) tokens)."
                )
            }

            llama_memory_clear(llama_get_memory(ctx), true)
            llama_sampler_reset(sampler)

            var curPos = 0
            let batchLimit = 512
            var offset = 0
            while offset < promptTokens.count {
                let end = min(offset + batchLimit, promptTokens.count)
                llama_batch_ext_clear(batch)
                var lastBatchIdx: Int32 = -1
                for i in offset..<end {
                    let bIdx = llama_batch_ext_add_token(batch, 0, promptTokens[i])
                    guard bIdx >= 0 else {
                        throw OpenPlaudError.refinementError("Failed to add prompt token to llama batch.")
                    }
                    var pos = llama_pos(curPos)
                    llama_batch_ext_set_pos(batch, bIdx, &pos)
                    curPos += 1
                    lastBatchIdx = bIdx
                }
                if end == promptTokens.count && lastBatchIdx >= 0 {
                    llama_batch_ext_set_output_logits(batch, lastBatchIdx, true)
                }
                let rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
                if rc != 0 {
                    throw OpenPlaudError.refinementError("llama_process prefill failed with code \(rc).")
                }
                offset = end
            }

            var inThinking = promptOpensThink
            var thinkingTokenCount = 0
            var thinkingBytes: [UInt8] = []
            var outputBytes: [UInt8] = []
            var generatedAnswerTokens = 0
            let maxOutputTokens = max(64, Int(chosenCtx) - curPos - 8)

            while curPos < Int(chosenCtx) - 8 && generatedAnswerTokens < maxOutputTokens {
                let nextTok = llama_sampler_sample(sampler, ctx, -1)
                if llama_vocab_is_eog(vocab, nextTok) {
                    break
                }

                if thinkingEnabled && inThinking {
                    let pieceBytes = tokenToBytes(vocab: vocab, token: nextTok, special: true)
                    thinkingBytes.append(contentsOf: pieceBytes)
                    let thinkText = String(decoding: thinkingBytes, as: UTF8.self)
                    let endTagRange = thinkText.range(of: "</think>", options: .caseInsensitive)
                    let matchedEndToken = (endThinkTokens.count == 1 && nextTok == endThinkTokens[0])
                    if endTagRange != nil || matchedEndToken {
                        if let range = endTagRange {
                            let trailing = String(thinkText[range.upperBound...])
                            if !trailing.isEmpty {
                                outputBytes.append(contentsOf: trailing.utf8)
                            }
                        }
                        if decodeStep([nextTok], &curPos) != 0 {
                            break
                        }
                        inThinking = false
                        thinkingBytes.removeAll(keepingCapacity: false)
                        continue
                    }

                    thinkingTokenCount += 1
                    if thinkingTokenCount >= LocalGGUFRefinementProvider.thinkingBudgetTokens {
                        if !endThinkTokens.isEmpty && curPos + endThinkTokens.count < Int(chosenCtx) - 4 {
                            if decodeStep(endThinkTokens, &curPos) != 0 {
                                break
                            }
                        }
                        inThinking = false
                        thinkingBytes.removeAll(keepingCapacity: false)
                        continue
                    }

                    if decodeStep([nextTok], &curPos) != 0 {
                        break
                    }
                    continue
                } else {
                    let pieceBytes = tokenToBytes(vocab: vocab, token: nextTok, special: false)
                    outputBytes.append(contentsOf: pieceBytes)
                    generatedAnswerTokens += 1
                    if decodeStep([nextTok], &curPos) != 0 {
                        break
                    }
                }
            }

            let rawText = String(decoding: outputBytes, as: UTF8.self)
            let cleaned = GGUFResponseCleaner.cleanOutput(rawText, originalChunk: chunk)
            results.append(cleaned.isEmpty ? chunk : cleaned)
        }

        return results
    }

    private static func formatGenericTemplate(
        tmplC: UnsafePointer<CChar>,
        systemPrompt: String,
        userPrompt: String
    ) -> String? {
        "system".withCString { sysRole in
            systemPrompt.withCString { sysContent in
                "user".withCString { usrRole in
                    userPrompt.withCString { usrContent in
                        let messages = [
                            llama_chat_message(role: sysRole, content: sysContent),
                            llama_chat_message(role: usrRole, content: usrContent)
                        ]
                        let initialSize = max(512, systemPrompt.utf8.count + userPrompt.utf8.count + 256)
                        var buffer = [CChar](repeating: 0, count: initialSize)
                        var needed = messages.withUnsafeBufferPointer { msgPtr in
                            buffer.withUnsafeMutableBufferPointer { bufPtr in
                                llama_chat_apply_template(
                                    tmplC,
                                    msgPtr.baseAddress,
                                    msgPtr.count,
                                    true,
                                    bufPtr.baseAddress,
                                    Int32(bufPtr.count)
                                )
                            }
                        }
                        if needed < 0 {
                            return nil
                        }
                        if Int(needed) >= buffer.count {
                            buffer = [CChar](repeating: 0, count: Int(needed) + 1)
                            needed = messages.withUnsafeBufferPointer { msgPtr in
                                buffer.withUnsafeMutableBufferPointer { bufPtr in
                                    llama_chat_apply_template(
                                        tmplC,
                                        msgPtr.baseAddress,
                                        msgPtr.count,
                                        true,
                                        bufPtr.baseAddress,
                                        Int32(bufPtr.count)
                                    )
                                }
                            }
                            if needed < 0 {
                                return nil
                            }
                        }
                        let byteCount = min(Int(needed), buffer.count)
                        let bytes = buffer[..<byteCount].map { UInt8(bitPattern: $0) }
                        return String(decoding: bytes, as: UTF8.self)
                    }
                }
            }
        }
    }

    private static func tokenize(
        vocab: OpaquePointer,
        text: String,
        addSpecial: Bool,
        parseSpecial: Bool
    ) -> [llama_token] {
        let utf8 = Array(text.utf8)
        guard !utf8.isEmpty else { return [] }
        return utf8.withUnsafeBufferPointer { rawBuf in
            rawBuf.baseAddress!.withMemoryRebound(to: CChar.self, capacity: utf8.count) { cPtr in
                let initialCapacity = utf8.count + 16
                var tokens = [llama_token](repeating: 0, count: initialCapacity)
                var count = llama_tokenize(
                    vocab,
                    cPtr,
                    Int32(utf8.count),
                    &tokens,
                    Int32(tokens.count),
                    addSpecial,
                    parseSpecial
                )
                if count < 0 {
                    let needed = Int(-count)
                    guard needed > 0 else { return [] }
                    tokens = [llama_token](repeating: 0, count: needed)
                    count = llama_tokenize(
                        vocab,
                        cPtr,
                        Int32(utf8.count),
                        &tokens,
                        Int32(tokens.count),
                        addSpecial,
                        parseSpecial
                    )
                }
                guard count > 0 else { return [] }
                return Array(tokens.prefix(Int(count)))
            }
        }
    }

    private static func tokenToBytes(vocab: OpaquePointer, token: llama_token, special: Bool) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 64)
        var written = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, special)
        if written < 0 {
            let needed = Int(-written)
            guard needed > 0 else { return [] }
            buf = [CChar](repeating: 0, count: needed)
            written = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, special)
        }
        guard written > 0 else { return [] }
        return buf[..<Int(written)].map { UInt8(bitPattern: $0) }
    }
}
#endif
