import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

protocol RefinementProviderProtocol {
    var providerName: String { get }
    var modelName: String { get }
    var promptVersion: String { get }
    func refine(segments: [SegmentInputItem], customTerms: [String]) async throws -> RefinementResultItem
}

extension RefinementProviderProtocol {
    func refine(segments: [SegmentInputItem]) async throws -> RefinementResultItem {
        try await refine(segments: segments, customTerms: [])
    }
}

enum RetentionGuardrail {
    static let stopwords: Set<String> = [
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "so",
        "of", "to", "in", "on", "at", "for", "from", "by", "with", "as",
        "is", "am", "are", "was", "were", "be", "been", "being",
        "it", "its", "this", "that", "these", "those",
        "i", "me", "my", "you", "your", "he", "him", "his",
        "she", "her", "we", "us", "our", "they", "them", "their",
        "do", "does", "did", "have", "has", "had",
        "uh", "uhh", "um", "umm", "hmm", "hm", "mm", "er", "erm", "ah", "ahh"
    ]

    private static let tokenRegex = try! NSRegularExpression(pattern: #"[a-z0-9]+"#)

    static func normalizeContentWords(_ text: String) -> [String] {
        let lower = text.lowercased()
        let range = NSRange(lower.startIndex..<lower.endIndex, in: lower)
        let matches = tokenRegex.matches(in: lower, options: [], range: range)
        var words: [String] = []
        words.reserveCapacity(matches.count)
        for match in matches {
            guard let r = Range(match.range, in: lower) else { continue }
            let token = String(lower[r])
            if !stopwords.contains(token) {
                words.append(token)
            }
        }
        return words
    }

    static func computeRetentionScore(
        rawSegments: [SegmentInputItem],
        refinedMap: [String: String],
        threshold: Double = 0.85
    ) -> (score: Double, flaggedSegmentIds: [String]) {
        var totalRaw = 0
        var totalMatched = 0
        var flaggedSegmentIds: [String] = []

        for segment in rawSegments {
            let rawWords = normalizeContentWords(segment.text)
            if rawWords.isEmpty { continue }

            let refinedText = refinedMap[segment.id] ?? ""
            let refinedWords = normalizeContentWords(refinedText)

            var rawCounts: [String: Int] = [:]
            for w in rawWords { rawCounts[w, default: 0] += 1 }
            var refinedCounts: [String: Int] = [:]
            for w in refinedWords { refinedCounts[w, default: 0] += 1 }

            var matched = 0
            var segTotal = 0
            for (word, count) in rawCounts {
                segTotal += count
                matched += min(count, refinedCounts[word] ?? 0)
            }

            let segScore = Double(matched) / Double(segTotal)
            totalRaw += segTotal
            totalMatched += matched

            if segScore < threshold {
                flaggedSegmentIds.append(segment.id)
            }
        }

        let overallScore = totalRaw == 0 ? 1.0 : Double(totalMatched) / Double(totalRaw)
        return (overallScore, flaggedSegmentIds)
    }
}

enum TextTitleMarkerHelper {
    static func splitLeadingTitleMarker(_ text: String) -> (marker: String?, body: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.first == "[" else {
            return (nil, trimmed)
        }

        var idx = trimmed.index(after: trimmed.startIndex)
        var closeIdx: String.Index?
        while idx < trimmed.endIndex {
            let ch = trimmed[idx]
            if ch.isNewline || ch == "[" {
                return (nil, trimmed)
            }
            if ch == "]" {
                closeIdx = idx
                break
            }
            idx = trimmed.index(after: idx)
        }

        guard let foundClose = closeIdx,
              foundClose > trimmed.index(after: trimmed.startIndex) else {
            return (nil, trimmed)
        }

        let marker = String(trimmed[...foundClose])
        let afterClose = trimmed.index(after: foundClose)
        let body = String(trimmed[afterClose...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return (marker, body)
    }
}

enum TextFillerCleaner {
    private static let fillerRegex = try! NSRegularExpression(
        pattern: #"\b(?:uhh?|umm?|hmm+|erm?)\b"#,
        options: [.caseInsensitive]
    )
    private static let spaceBeforePunctRegex = try! NSRegularExpression(
        pattern: #"\s+([,.;:!?])"#
    )
    private static let duplicateCommaRegex = try! NSRegularExpression(
        pattern: #"(?:,\s*){2,}"#
    )
    private static let leadingPunctRegex = try! NSRegularExpression(
        pattern: #"^[,;:\s]+"#
    )
    private static let whitespaceRegex = try! NSRegularExpression(pattern: #"\s+"#)

    static func stripFillers(_ text: String) -> String {
        var s = text
        let r1 = NSRange(s.startIndex..<s.endIndex, in: s)
        s = fillerRegex.stringByReplacingMatches(in: s, options: [], range: r1, withTemplate: "")
        let r2 = NSRange(s.startIndex..<s.endIndex, in: s)
        s = spaceBeforePunctRegex.stringByReplacingMatches(in: s, options: [], range: r2, withTemplate: "$1")
        let r3 = NSRange(s.startIndex..<s.endIndex, in: s)
        s = duplicateCommaRegex.stringByReplacingMatches(in: s, options: [], range: r3, withTemplate: ", ")
        let r4 = NSRange(s.startIndex..<s.endIndex, in: s)
        s = whitespaceRegex.stringByReplacingMatches(in: s, options: [], range: r4, withTemplate: " ")
        let r5 = NSRange(s.startIndex..<s.endIndex, in: s)
        s = leadingPunctRegex.stringByReplacingMatches(in: s, options: [], range: r5, withTemplate: "")
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

final class StubRefinementProvider: RefinementProviderProtocol {
    let providerName = "stub"
    let modelName = "deterministic_stub_v1"
    let promptVersion = "stub_v1"

    private static let whitespaceRegex = try! NSRegularExpression(pattern: #"\s+"#)
    private static let iContractionRegex = try! NSRegularExpression(pattern: #"\bi('(m|ve|ll|d))\b"#)
    private static let standaloneIRegex = try! NSRegularExpression(pattern: #"(?<![A-Za-z0-9_'’])i(?![A-Za-z0-9_'’])"#)

    func refine(segments: [SegmentInputItem], customTerms: [String]) async throws -> RefinementResultItem {
        var segmentMap: [String: String] = [:]
        var nonEmptyParts: [String] = []

        for segment in segments {
            let cleaned = Self.cleanSegmentText(segment.text)
            segmentMap[segment.id] = cleaned
            if !cleaned.isEmpty {
                nonEmptyParts.append(cleaned)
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

    private static func cleanSegmentText(_ text: String) -> String {
        let (marker, body) = TextTitleMarkerHelper.splitLeadingTitleMarker(text)
        var cleaned = TextFillerCleaner.stripFillers(body)
        let rWs = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
        cleaned = whitespaceRegex.stringByReplacingMatches(in: cleaned, options: [], range: rWs, withTemplate: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if !cleaned.isEmpty {
            let rContr = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = iContractionRegex.stringByReplacingMatches(in: cleaned, options: [], range: rContr, withTemplate: "I$1")

            let rStandalone = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = standaloneIRegex.stringByReplacingMatches(in: cleaned, options: [], range: rStandalone, withTemplate: "I")

            if let firstLetterIdx = cleaned.firstIndex(where: { $0.isLetter }) {
                let upper = String(cleaned[firstLetterIdx]).uppercased()
                let nextIdx = cleaned.index(after: firstLetterIdx)
                cleaned.replaceSubrange(firstLetterIdx..<nextIdx, with: upper)
            }

            if let last = cleaned.last, !".!?".contains(last) {
                cleaned.append(".")
            }
        }

        if let marker = marker {
            return cleaned.isEmpty ? marker : "\(marker) \(cleaned)"
        }
        return cleaned
    }
}

#if canImport(FoundationModels)
@available(iOS 26.0, *)
@Generable
fileprivate struct PolishedSegmentOutput {
    @Guide(description: "Cleaned, properly punctuated paragraph preserving all original facts and meaning without verbal fillers.")
    var text: String
}
#endif

final class AppleFoundationRefinementProvider: RefinementProviderProtocol {
    let providerName = "apple_foundation"
    let modelName = "apple_foundation_on_device"
    let promptVersion = OpenPlaudConstants.promptVersion

    static func splitIntoSentenceChunks(_ text: String, maxWordsPerChunk: Int = 650) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return []
        }

        let limit = max(1, maxWordsPerChunk)
        let allWords = trimmed.split(whereSeparator: { $0.isWhitespace })
        if allWords.count <= limit {
            return [trimmed]
        }

        var sentences: [String] = []
        var current = ""
        var idx = trimmed.startIndex
        while idx < trimmed.endIndex {
            let ch = trimmed[idx]
            let nextIdx = trimmed.index(after: idx)
            if ch.isNewline {
                let unit = current.trimmingCharacters(in: .whitespacesAndNewlines)
                if !unit.isEmpty {
                    sentences.append(unit)
                }
                current.removeAll(keepingCapacity: true)
            } else {
                current.append(ch)
                if (ch == "." || ch == "!" || ch == "?"),
                   nextIdx < trimmed.endIndex,
                   trimmed[nextIdx].isWhitespace {
                    let unit = current.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !unit.isEmpty {
                        sentences.append(unit)
                    }
                    current.removeAll(keepingCapacity: true)
                }
            }
            idx = nextIdx
        }
        let tail = current.trimmingCharacters(in: .whitespacesAndNewlines)
        if !tail.isEmpty {
            sentences.append(tail)
        }

        var chunks: [String] = []
        var currentParts: [String] = []
        var currentWordCount = 0

        for sentence in sentences {
            let sWords = sentence.split(whereSeparator: { $0.isWhitespace })
            if sWords.isEmpty { continue }

            if sWords.count > limit {
                if !currentParts.isEmpty {
                    chunks.append(currentParts.joined(separator: " "))
                    currentParts.removeAll(keepingCapacity: true)
                    currentWordCount = 0
                }
                var start = 0
                while start < sWords.count {
                    let end = min(start + limit, sWords.count)
                    chunks.append(sWords[start..<end].joined(separator: " "))
                    start = end
                }
                continue
            }

            if currentWordCount > 0 && currentWordCount + sWords.count > limit {
                chunks.append(currentParts.joined(separator: " "))
                currentParts.removeAll(keepingCapacity: true)
                currentWordCount = 0
            }

            currentParts.append(sentence)
            currentWordCount += sWords.count
        }

        if !currentParts.isEmpty {
            chunks.append(currentParts.joined(separator: " "))
        }

        return chunks
    }

    static func availabilityStatus() -> AppleFoundationStatus {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            switch SystemLanguageModel.default.availability {
            case .available:
                return AppleFoundationStatus(
                    available: true,
                    reason: "Apple Intelligence on-device model ready."
                )
            case .unavailable(.deviceNotEligible):
                return AppleFoundationStatus(
                    available: false,
                    reason: "This device does not support Apple Intelligence."
                )
            case .unavailable(.appleIntelligenceNotEnabled):
                return AppleFoundationStatus(
                    available: false,
                    reason: "Enable Apple Intelligence in iOS Settings to use on-device polishing."
                )
            case .unavailable(.modelNotReady):
                return AppleFoundationStatus(
                    available: false,
                    reason: "Apple Intelligence model is still downloading or preparing."
                )
            @unknown default:
                return AppleFoundationStatus(
                    available: false,
                    reason: "Apple Intelligence model is currently unavailable."
                )
            }
        }
        #endif
        return AppleFoundationStatus(
            available: false,
            reason: "Requires iOS 26 or later with Apple Intelligence."
        )
    }

    static func buildInstructions(customTerms: [String]) -> String {
        var instructions = OpenPlaudConstants.polishPromptSummary
            + "\nDo not omit facts, names, numbers, or meaning. Return only the cleaned paragraph."
            + "\nPreserve any leading bracketed title markers such as [Title] unchanged."
        if !customTerms.isEmpty {
            instructions += "\nPersonal dictionary (prefer these exact spellings for matching names, terms, or acronyms when clearly intended in context): "
                + customTerms.joined(separator: ", ")
        }
        return instructions
    }

    func refine(segments: [SegmentInputItem], customTerms: [String]) async throws -> RefinementResultItem {
        let status = Self.availabilityStatus()
        guard status.available else {
            throw OpenPlaudError.refinementError(status.reason)
        }

        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            let instructions = Self.buildInstructions(customTerms: customTerms)

            var segmentMap: [String: String] = [:]
            var nonEmptyParts: [String] = []

            for segment in segments {
                let (marker, body) = TextTitleMarkerHelper.splitLeadingTitleMarker(segment.text)
                if body.isEmpty {
                    let finalText = marker ?? ""
                    segmentMap[segment.id] = finalText
                    if !finalText.isEmpty {
                        nonEmptyParts.append(finalText)
                    }
                    continue
                }

                let chunks = Self.splitIntoSentenceChunks(body, maxWordsPerChunk: 650)
                if chunks.isEmpty {
                    let finalText = marker ?? ""
                    segmentMap[segment.id] = finalText
                    if !finalText.isEmpty {
                        nonEmptyParts.append(finalText)
                    }
                    continue
                }

                var polishedChunks: [String] = []
                polishedChunks.reserveCapacity(chunks.count)
                for chunk in chunks {
                    let session = LanguageModelSession(instructions: instructions)
                    let response = try await session.respond(
                        to: chunk,
                        generating: PolishedSegmentOutput.self
                    )
                    let candidate = response.content.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    polishedChunks.append(candidate.isEmpty ? chunk : candidate)
                }

                let finalBody = polishedChunks.joined(separator: " ")
                let finalText: String
                if let marker = marker {
                    finalText = (finalBody == marker || finalBody.hasPrefix("\(marker) "))
                        ? finalBody
                        : "\(marker) \(finalBody)"
                } else {
                    finalText = finalBody
                }
                segmentMap[segment.id] = finalText
                nonEmptyParts.append(finalText)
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
        #endif

        throw OpenPlaudError.refinementError(status.reason)
    }
}
