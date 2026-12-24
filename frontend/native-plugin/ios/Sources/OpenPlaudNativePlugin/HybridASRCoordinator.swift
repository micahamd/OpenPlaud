import Foundation

/// Uncertainty-routed Mixture-of-Transcribers coordinator.
///
/// Extracts contiguous low-confidence word spans produced by Earlybird-29M,
/// pads them with brief acoustic context, slices only those spans to temp WAV
/// files, and cross-checks them against on-device Apple SpeechAnalyzer.
enum HybridASRCoordinator {
    struct UncertainSpan: Equatable {
        let segmentIndex: Int
        let startMs: Int
        let endMs: Int
    }

    static func extractUncertainSpans(
        segments: [SegmentResultItem],
        threshold: Double = 0.70,
        padMs: Int = 400,
        mergeGapMs: Int = 600,
        maxSpans: Int = 12
    ) -> [UncertainSpan] {
        guard !segments.isEmpty, maxSpans > 0 else { return [] }

        struct ScoredSpan {
            var span: UncertainSpan
            var minConfidence: Double
        }

        var scored: [ScoredSpan] = []

        for (segIdx, seg) in segments.enumerated() {
            let segLower = min(seg.startMs, seg.endMs)
            let segUpper = max(seg.startMs, seg.endMs)
            let hasValidBounds = segUpper > segLower

            var rawSpans: [ScoredSpan] = []
            for word in seg.words {
                guard word.confidence > 0.0 && word.confidence < threshold else { continue }
                var start = word.startMs - max(0, padMs)
                var end = word.endMs + max(0, padMs)
                if hasValidBounds {
                    start = max(segLower, start)
                    end = min(segUpper, end)
                } else {
                    start = max(0, start)
                    end = max(start, end)
                }
                guard end > start else { continue }
                rawSpans.append(
                    ScoredSpan(
                        span: UncertainSpan(segmentIndex: segIdx, startMs: start, endMs: end),
                        minConfidence: word.confidence
                    )
                )
            }

            if rawSpans.isEmpty { continue }
            rawSpans.sort { lhs, rhs in
                lhs.span.startMs == rhs.span.startMs
                    ? lhs.span.endMs < rhs.span.endMs
                    : lhs.span.startMs < rhs.span.startMs
            }

            var merged: [ScoredSpan] = [rawSpans[0]]
            for candidate in rawSpans.dropFirst() {
                let lastIdx = merged.count - 1
                if candidate.span.startMs <= merged[lastIdx].span.endMs + max(0, mergeGapMs) {
                    merged[lastIdx].span = UncertainSpan(
                        segmentIndex: segIdx,
                        startMs: min(merged[lastIdx].span.startMs, candidate.span.startMs),
                        endMs: max(merged[lastIdx].span.endMs, candidate.span.endMs)
                    )
                    merged[lastIdx].minConfidence = min(merged[lastIdx].minConfidence, candidate.minConfidence)
                } else {
                    merged.append(candidate)
                }
            }
            scored.append(contentsOf: merged)
        }

        guard !scored.isEmpty else { return [] }

        if scored.count > maxSpans {
            // Prioritize the lowest-confidence spans when capped.
            scored.sort { lhs, rhs in
                if lhs.minConfidence != rhs.minConfidence {
                    return lhs.minConfidence < rhs.minConfidence
                }
                if lhs.span.segmentIndex != rhs.span.segmentIndex {
                    return lhs.span.segmentIndex < rhs.span.segmentIndex
                }
                return lhs.span.startMs < rhs.span.startMs
            }
            scored = Array(scored.prefix(maxSpans))
        }

        scored.sort { lhs, rhs in
            if lhs.span.segmentIndex != rhs.span.segmentIndex {
                return lhs.span.segmentIndex < rhs.span.segmentIndex
            }
            return lhs.span.startMs < rhs.span.startMs
        }
        return scored.map { $0.span }
    }

    static func reconcileWithAppleSpeech(
        segments: [SegmentResultItem],
        wavURL: URL,
        tmpDir: URL,
        speechService: SpeechService,
        threshold: Double = 0.70,
        customTerms: [String] = []
    ) async -> [SegmentResultItem] {
        let spans = extractUncertainSpans(segments: segments, threshold: threshold)
        guard !spans.isEmpty else { return segments }

        guard FileManager.default.fileExists(atPath: wavURL.path) else {
            return segments
        }

        let status = await SpeechService.checkAssetStatus()
        guard status.installed else {
            return segments
        }

        var updatedSegments = segments

        // Group spans per segment and apply replacements in reverse chronological order
        // so earlier indices remain valid when replacing subranges.
        var spansBySegment: [Int: [UncertainSpan]] = [:]
        for span in spans {
            spansBySegment[span.segmentIndex, default: []].append(span)
        }

        for (segIdx, segSpans) in spansBySegment {
            guard segIdx >= 0 && segIdx < updatedSegments.count else { continue }
            var words = updatedSegments[segIdx].words
            var modified = false

            let orderedSpans = segSpans.sorted { $0.startMs > $1.startMs }
            for span in orderedSpans {
                let sliceURL = tmpDir.appendingPathComponent("hybrid_\(newOpenPlaudID()).wav")
                defer { try? FileManager.default.removeItem(at: sliceURL) }

                let wavInfo: WavInfo
                do {
                    wavInfo = try SpectrogramDSP.sliceWavRange(
                        srcWav: wavURL,
                        startMs: span.startMs,
                        endMs: span.endMs,
                        outWav: sliceURL
                    )
                } catch {
                    continue
                }

                let secondarySegments: [SegmentResultItem]
                do {
                    secondarySegments = try await speechService.transcribeFile(
                        wavURL: sliceURL,
                        durationMs: wavInfo.durationMs,
                        customTerms: customTerms,
                        progressCb: nil
                    )
                } catch {
                    continue
                }

                let secondaryWordsRaw = secondarySegments.flatMap { $0.words }
                guard !secondaryWordsRaw.isEmpty else { continue }

                // Locate overlapping low-confidence word subrange inside the primary segment.
                guard let firstLowIdx = words.firstIndex(where: { word in
                    word.confidence > 0.0
                        && word.confidence < threshold
                        && word.endMs >= span.startMs
                        && word.startMs <= span.endMs
                }),
                let lastLowIdx = words.lastIndex(where: { word in
                    word.confidence > 0.0
                        && word.confidence < threshold
                        && word.endMs >= span.startMs
                        && word.startMs <= span.endMs
                }),
                firstLowIdx <= lastLowIdx else {
                    continue
                }

                let subrangeStartMs = words[firstLowIdx].startMs
                let subrangeEndMs = max(subrangeStartMs, words[lastLowIdx].endMs)
                let primarySliceWords = Array(words[firstLowIdx...lastLowIdx])
                let primaryNormSet = Set(primarySliceWords.map { Self.normalizedToken($0.word) }.filter { !$0.isEmpty })

                // Keep only secondary words whose shifted center falls within the padded span;
                // fall back to all secondary words if none match tightly.
                let shiftedAll: [WordResultItem] = secondaryWordsRaw.map { w in
                    let shiftedStart = max(span.startMs, min(span.endMs, span.startMs + w.startMs))
                    let shiftedEnd = max(shiftedStart, min(span.endMs, span.startMs + w.endMs))
                    return WordResultItem(
                        word: w.word,
                        startMs: shiftedStart,
                        endMs: shiftedEnd,
                        confidence: w.confidence,
                        timingSource: w.timingSource
                    )
                }

                let filtered = shiftedAll.filter { w in
                    let center = (w.startMs + w.endMs) / 2
                    return center >= subrangeStartMs - 150 && center <= subrangeEndMs + 150
                }
                let chosenSecondary = filtered.isEmpty ? shiftedAll : filtered
                guard !chosenSecondary.isEmpty else { continue }

                let replacementWords: [WordResultItem] = chosenSecondary.map { w in
                    let norm = Self.normalizedToken(w.word)
                    let corroborated = !norm.isEmpty && primaryNormSet.contains(norm)
                    let honestConfidence = corroborated ? 0.85 : 0.78
                    let clampedStart = max(subrangeStartMs, min(subrangeEndMs, w.startMs))
                    let clampedEnd = max(clampedStart, min(subrangeEndMs, w.endMs))
                    return WordResultItem(
                        word: w.word,
                        startMs: clampedStart,
                        endMs: clampedEnd,
                        confidence: honestConfidence,
                        timingSource: corroborated ? "earlybird_stream" : "vad_interpolated"
                    )
                }

                words.replaceSubrange(firstLowIdx...lastLowIdx, with: replacementWords)
                modified = true
            }

            if modified {
                updatedSegments[segIdx].words = words
                updatedSegments[segIdx].text = words
                    .map { $0.word }
                    .joined(separator: " ")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        return updatedSegments
    }

    private static func normalizedToken(_ raw: String) -> String {
        raw.lowercased().filter { $0.isLetter || $0.isNumber }
    }
}
