import AVFoundation
import CoreMedia
import Foundation
import Speech

final class SpeechService {
    private static let defaultLocaleIdentifier = "en-US"

    enum AppleSpeechMode: String {
        case speechTranscriber = "apple_speech"
        case dictationTranscriber = "apple_dictation"
    }

    // MARK: - Permissions

    static func requestSpeechAndMicAuthorization() async -> (mic: Bool, speech: Bool) {
        let micGranted = await requestMicrophonePermission()
        let speechGranted = await requestSpeechPermission()
        return (micGranted, speechGranted)
    }

    private static func requestMicrophonePermission() async -> Bool {
        #if os(iOS)
        if #available(iOS 17.0, *) {
            return await AVAudioApplication.requestRecordPermission()
        } else {
            return await withCheckedContinuation { continuation in
                AVAudioSession.sharedInstance().requestRecordPermission { granted in
                    continuation.resume(returning: granted)
                }
            }
        }
        #else
        return true
        #endif
    }

    private static func requestSpeechPermission() async -> Bool {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status == .authorized)
            }
        }
    }

    // MARK: - Asset Status & Download

    static func checkAssetStatus(mode: AppleSpeechMode = .speechTranscriber) async -> AppleSpeechStatus {
        let targetLocale = Locale(identifier: defaultLocaleIdentifier)
        if #available(iOS 26.0, *) {
            let status: AssetInventory.Status
            let resolvedLocale: String
            let label: String

            switch mode {
            case .speechTranscriber:
                guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                    return AppleSpeechStatus(
                        available: false,
                        installed: false,
                        locale: defaultLocaleIdentifier,
                        message: "Apple SpeechAnalyzer does not support \(defaultLocaleIdentifier) on this device."
                    )
                }
                let preset = SpeechTranscriber.Preset.transcription
                let transcriber = SpeechTranscriber(
                    locale: locale,
                    transcriptionOptions: preset.transcriptionOptions,
                    reportingOptions: preset.reportingOptions,
                    attributeOptions: preset.attributeOptions.union([.audioTimeRange])
                )
                status = await AssetInventory.status(forModules: [transcriber])
                resolvedLocale = locale.identifier
                label = "Apple Speech"
            case .dictationTranscriber:
                guard let locale = await DictationTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                    return AppleSpeechStatus(
                        available: false,
                        installed: false,
                        locale: defaultLocaleIdentifier,
                        message: "Apple Dictation does not support \(defaultLocaleIdentifier) on this device."
                    )
                }
                let preset = DictationTranscriber.Preset.timeIndexedLongDictation
                let transcriber = DictationTranscriber(
                    locale: locale,
                    contentHints: preset.contentHints,
                    transcriptionOptions: preset.transcriptionOptions,
                    reportingOptions: preset.reportingOptions,
                    attributeOptions: preset.attributeOptions.union([.audioTimeRange])
                )
                status = await AssetInventory.status(forModules: [transcriber])
                resolvedLocale = locale.identifier
                label = "Apple Dictation"
            }

            switch status {
            case .installed:
                return AppleSpeechStatus(
                    available: true,
                    installed: true,
                    locale: resolvedLocale,
                    message: "On-device \(label) model is installed and ready."
                )
            case .downloading:
                return AppleSpeechStatus(
                    available: true,
                    installed: false,
                    locale: resolvedLocale,
                    message: "On-device \(label) model is currently downloading."
                )
            case .supported:
                return AppleSpeechStatus(
                    available: true,
                    installed: false,
                    locale: resolvedLocale,
                    message: "On-device \(label) model is available for download."
                )
            case .unsupported:
                return AppleSpeechStatus(
                    available: false,
                    installed: false,
                    locale: resolvedLocale,
                    message: "On-device \(label) model is not supported on this device."
                )
            @unknown default:
                return AppleSpeechStatus(
                    available: false,
                    installed: false,
                    locale: resolvedLocale,
                    message: "On-device \(label) model status is unknown."
                )
            }
        } else {
            let recognizer = SFSpeechRecognizer(locale: targetLocale)
            let supportsOnDevice = recognizer?.supportsOnDeviceRecognition ?? false
            let fallbackMessage = mode == .dictationTranscriber
                ? "Requires iOS 26 or later for Apple Dictation."
                : "Requires iOS 26 or later for Apple SpeechAnalyzer."
            return AppleSpeechStatus(
                available: supportsOnDevice,
                installed: supportsOnDevice,
                locale: defaultLocaleIdentifier,
                message: supportsOnDevice
                    ? "Legacy on-device speech recognition available (iOS 15-25)."
                    : fallbackMessage
            )
        }
    }

    static func ensureAssetsInstalled(mode: AppleSpeechMode = .speechTranscriber) async throws -> AppleSpeechStatus {
        let targetLocale = Locale(identifier: defaultLocaleIdentifier)
        if #available(iOS 26.0, *) {
            switch mode {
            case .speechTranscriber:
                guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                    return AppleSpeechStatus(
                        available: false,
                        installed: false,
                        locale: defaultLocaleIdentifier,
                        message: "Apple SpeechAnalyzer does not support \(defaultLocaleIdentifier) on this device."
                    )
                }
                let preset = SpeechTranscriber.Preset.transcription
                let transcriber = SpeechTranscriber(
                    locale: locale,
                    transcriptionOptions: preset.transcriptionOptions,
                    reportingOptions: preset.reportingOptions,
                    attributeOptions: preset.attributeOptions.union([.audioTimeRange])
                )
                if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                    try await request.downloadAndInstall()
                }
            case .dictationTranscriber:
                guard let locale = await DictationTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                    return AppleSpeechStatus(
                        available: false,
                        installed: false,
                        locale: defaultLocaleIdentifier,
                        message: "Apple Dictation does not support \(defaultLocaleIdentifier) on this device."
                    )
                }
                let preset = DictationTranscriber.Preset.timeIndexedLongDictation
                let transcriber = DictationTranscriber(
                    locale: locale,
                    contentHints: preset.contentHints,
                    transcriptionOptions: preset.transcriptionOptions,
                    reportingOptions: preset.reportingOptions,
                    attributeOptions: preset.attributeOptions.union([.audioTimeRange])
                )
                if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                    try await request.downloadAndInstall()
                }
            }
            return await checkAssetStatus(mode: mode)
        } else {
            return await checkAssetStatus(mode: mode)
        }
    }

    // MARK: - File Transcription

    func transcribeFile(
        wavURL: URL,
        durationMs: Int,
        mode: AppleSpeechMode = .speechTranscriber,
        customTerms: [String] = [],
        progressCb: ((Int, Int, SegmentResultItem) -> Void)? = nil
    ) async throws -> [SegmentResultItem] {
        guard FileManager.default.fileExists(atPath: wavURL.path) else {
            throw OpenPlaudError.speechError("Audio file not found for transcription: \(wavURL.lastPathComponent)")
        }

        let clampedDurationMs = max(0, durationMs)
        if #available(iOS 26.0, *) {
            return try await transcribeFileModern(
                wavURL: wavURL,
                durationMs: clampedDurationMs,
                mode: mode,
                customTerms: customTerms,
                progressCb: progressCb
            )
        } else {
            return try await transcribeFileLegacy(
                wavURL: wavURL,
                durationMs: clampedDurationMs,
                progressCb: progressCb
            )
        }
    }

    @available(iOS 26.0, *)
    private static func extractWords(
        fromText text: AttributedString,
        range: CMTimeRange,
        durationMs: Int,
        lastWordEndMs: inout Int,
        collectedWords: inout [WordResultItem]
    ) {
        let plainText = String(text.characters)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if plainText.isEmpty { return }

        let fallbackRange = Self.cmTimeRangeToMs(range, durationMs: durationMs)
        var extractedAnyRunWord = false
        var prevEndedWithWhitespace = true

        for run in text.runs {
            let runText = String(text[run.range].characters)
            if runText.isEmpty { continue }

            let startsWithWhitespace = runText.first?.isWhitespace ?? false
            let endsWithWhitespace = runText.last?.isWhitespace ?? false
            var tokens = runText
                .split(whereSeparator: { $0.isWhitespace })
                .map { String($0) }
                .filter { !$0.isEmpty }
            if tokens.isEmpty {
                prevEndedWithWhitespace = endsWithWhitespace
                continue
            }

            extractedAnyRunWord = true
            let runTimeMs = run.audioTimeRange.flatMap { Self.cmTimeRangeToMs($0, durationMs: durationMs) }
            let bounds = runTimeMs ?? fallbackRange ?? (lastWordEndMs, max(lastWordEndMs, durationMs))
            let startMs = max(0, min(durationMs, bounds.startMs))
            let endMs = max(startMs, min(durationMs, bounds.endMs))
            let spanMs = max(0, endMs - startMs)
            let totalTokens = tokens.count
            var tokenStartOffset = 0

            if !startsWithWhitespace && !prevEndedWithWhitespace && !collectedWords.isEmpty {
                let leadingChunk = tokens.removeFirst()
                let lastIdx = collectedWords.count - 1
                collectedWords[lastIdx].word += leadingChunk
                let gluedEndMs = tokens.isEmpty
                    ? endMs
                    : min(durationMs, startMs + Int((Double(spanMs) / Double(totalTokens)).rounded()))
                let clampedGluedEnd = max(
                    collectedWords[lastIdx].startMs,
                    max(collectedWords[lastIdx].endMs, min(durationMs, gluedEndMs))
                )
                collectedWords[lastIdx].endMs = clampedGluedEnd
                lastWordEndMs = max(lastWordEndMs, clampedGluedEnd)
                tokenStartOffset = 1
            }

            let timingSource: String
            if totalTokens == 1 && runTimeMs != nil {
                timingSource = "earlybird_stream"
            } else {
                timingSource = "vad_interpolated"
            }

            for (offsetIdx, token) in tokens.enumerated() {
                let idx = tokenStartOffset + offsetIdx
                let wStart = startMs + Int((Double(spanMs) * Double(idx) / Double(totalTokens)).rounded())
                let wEnd = max(
                    wStart,
                    startMs + Int((Double(spanMs) * Double(idx + 1) / Double(totalTokens)).rounded())
                )
                let clampedStart = max(0, min(durationMs, wStart))
                let clampedEnd = max(clampedStart, min(durationMs, wEnd))
                collectedWords.append(
                    WordResultItem(
                        word: token,
                        startMs: clampedStart,
                        endMs: clampedEnd,
                        confidence: 1.0,
                        timingSource: timingSource
                    )
                )
                lastWordEndMs = max(lastWordEndMs, clampedEnd)
            }

            prevEndedWithWhitespace = endsWithWhitespace
        }

        if !extractedAnyRunWord {
            let tokens = plainText
                .split(whereSeparator: { $0.isWhitespace })
                .map { String($0) }
                .filter { !$0.isEmpty }
            let bounds = fallbackRange ?? (lastWordEndMs, max(lastWordEndMs, durationMs))
            let startMs = max(0, min(durationMs, bounds.startMs))
            let endMs = max(startMs, min(durationMs, bounds.endMs))
            let spanMs = max(0, endMs - startMs)
            for (idx, token) in tokens.enumerated() {
                let wStart = startMs + Int((Double(spanMs) * Double(idx) / Double(tokens.count)).rounded())
                let wEnd = max(
                    wStart,
                    startMs + Int((Double(spanMs) * Double(idx + 1) / Double(tokens.count)).rounded())
                )
                collectedWords.append(
                    WordResultItem(
                        word: token,
                        startMs: min(durationMs, wStart),
                        endMs: min(durationMs, wEnd),
                        confidence: 1.0,
                        timingSource: "vad_interpolated"
                    )
                )
                lastWordEndMs = max(lastWordEndMs, min(durationMs, wEnd))
            }
        }
    }

    @available(iOS 26.0, *)
    private func transcribeFileModern(
        wavURL: URL,
        durationMs: Int,
        mode: AppleSpeechMode,
        customTerms: [String],
        progressCb: ((Int, Int, SegmentResultItem) -> Void)?
    ) async throws -> [SegmentResultItem] {
        let targetLocale = Locale(identifier: Self.defaultLocaleIdentifier)
        let audioFile: AVAudioFile
        do {
            audioFile = try AVAudioFile(forReading: wavURL)
        } catch {
            throw OpenPlaudError.speechError("Failed to open WAV file for SpeechAnalyzer: \(error.localizedDescription)")
        }

        let analyzer: SpeechAnalyzer
        let consumerTask: Task<[WordResultItem], Error>

        switch mode {
        case .speechTranscriber:
            guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                throw OpenPlaudError.speechError("Apple SpeechAnalyzer does not support \(Self.defaultLocaleIdentifier).")
            }

            let preset = SpeechTranscriber.Preset.transcription
            let transcriber = SpeechTranscriber(
                locale: locale,
                transcriptionOptions: preset.transcriptionOptions,
                reportingOptions: [],
                attributeOptions: preset.attributeOptions.union([.audioTimeRange])
            )

            let assetStatus = await AssetInventory.status(forModules: [transcriber])
            if assetStatus != .installed {
                let installedStatus = try await Self.ensureAssetsInstalled(mode: .speechTranscriber)
                guard installedStatus.installed else {
                    throw OpenPlaudError.speechError(installedStatus.message)
                }
            }

            analyzer = SpeechAnalyzer(modules: [transcriber])
            consumerTask = Task<[WordResultItem], Error> {
                var collectedWords: [WordResultItem] = []
                var lastWordEndMs = 0
                for try await result in transcriber.results {
                    guard result.isFinal else { continue }
                    Self.extractWords(
                        fromText: result.text,
                        range: result.range,
                        durationMs: durationMs,
                        lastWordEndMs: &lastWordEndMs,
                        collectedWords: &collectedWords
                    )
                }
                return collectedWords
            }

        case .dictationTranscriber:
            guard let locale = await DictationTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                throw OpenPlaudError.speechError("Apple Dictation does not support \(Self.defaultLocaleIdentifier).")
            }

            let preset = DictationTranscriber.Preset.timeIndexedLongDictation
            let transcriber = DictationTranscriber(
                locale: locale,
                contentHints: preset.contentHints,
                transcriptionOptions: preset.transcriptionOptions,
                reportingOptions: preset.reportingOptions,
                attributeOptions: preset.attributeOptions.union([.audioTimeRange])
            )

            let assetStatus = await AssetInventory.status(forModules: [transcriber])
            if assetStatus != .installed {
                let installedStatus = try await Self.ensureAssetsInstalled(mode: .dictationTranscriber)
                guard installedStatus.installed else {
                    throw OpenPlaudError.speechError(installedStatus.message)
                }
            }

            analyzer = SpeechAnalyzer(modules: [transcriber])
            if !customTerms.isEmpty {
                let context = AnalysisContext()
                context.contextualStrings[.general] = Array(customTerms.prefix(PersonalDictionaryParser.maxTerms))
                try? await analyzer.setContext(context)
            }

            consumerTask = Task<[WordResultItem], Error> {
                var collectedWords: [WordResultItem] = []
                var lastWordEndMs = 0
                for try await result in transcriber.results {
                    guard result.isFinal else { continue }
                    Self.extractWords(
                        fromText: result.text,
                        range: result.range,
                        durationMs: durationMs,
                        lastWordEndMs: &lastWordEndMs,
                        collectedWords: &collectedWords
                    )
                }
                return collectedWords
            }
        }

        do {
            if let lastSampleTime = try await analyzer.analyzeSequence(from: audioFile) {
                try await analyzer.finalizeAndFinish(through: lastSampleTime)
            } else {
                await analyzer.cancelAndFinishNow()
            }
        } catch {
            consumerTask.cancel()
            throw OpenPlaudError.speechError("SpeechAnalyzer failed: \(error.localizedDescription)")
        }

        let words = try await consumerTask.value
        let segments = Self.groupWordsIntoSegments(words, durationMs: durationMs)
        let total = segments.count
        for (idx, seg) in segments.enumerated() {
            progressCb?(idx, total, seg)
        }
        return segments
    }

    private func transcribeFileLegacy(
        wavURL: URL,
        durationMs: Int,
        progressCb: ((Int, Int, SegmentResultItem) -> Void)?
    ) async throws -> [SegmentResultItem] {
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: Self.defaultLocaleIdentifier)),
              recognizer.isAvailable else {
            throw OpenPlaudError.speechError("Speech recognizer is unavailable on this device.")
        }

        let request = SFSpeechURLRecognitionRequest(url: wavURL)
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = false

        let words: [WordResultItem] = try await withCheckedThrowingContinuation { continuation in
            let lock = NSLock()
            var resumed = false

            let task = recognizer.recognitionTask(with: request) { result, error in
                lock.lock()
                if resumed {
                    lock.unlock()
                    return
                }
                if let error = error {
                    resumed = true
                    lock.unlock()
                    continuation.resume(throwing: OpenPlaudError.speechError(error.localizedDescription))
                    return
                }
                guard let result = result, result.isFinal else {
                    lock.unlock()
                    return
                }
                resumed = true
                lock.unlock()

                var extracted: [WordResultItem] = []
                for seg in result.bestTranscription.segments {
                    let wordText = seg.substring.trimmingCharacters(in: .whitespacesAndNewlines)
                    if wordText.isEmpty { continue }
                    let sMs = max(0, min(durationMs, Int((seg.timestamp * 1000.0).rounded())))
                    let eMs = max(sMs, min(durationMs, Int(((seg.timestamp + seg.duration) * 1000.0).rounded())))
                    extracted.append(
                        WordResultItem(
                            word: wordText,
                            startMs: sMs,
                            endMs: eMs,
                            confidence: Double(seg.confidence),
                            timingSource: "earlybird_stream"
                        )
                    )
                }
                continuation.resume(returning: extracted)
            }
            _ = task
        }

        let segments = Self.groupWordsIntoSegments(words, durationMs: durationMs)
        let total = segments.count
        for (idx, seg) in segments.enumerated() {
            progressCb?(idx, total, seg)
        }
        return segments
    }

    // MARK: - Helpers

    private static func cmTimeRangeToMs(_ range: CMTimeRange, durationMs: Int) -> (startMs: Int, endMs: Int)? {
        let start = range.start
        let end = CMTimeRangeGetEnd(range)
        guard start.isValid, start.isNumeric, !start.isIndefinite,
              end.isValid, end.isNumeric, !end.isIndefinite else {
            return nil
        }
        let sSec = CMTimeGetSeconds(start)
        let eSec = CMTimeGetSeconds(end)
        guard sSec.isFinite, eSec.isFinite else {
            return nil
        }
        let sMs = max(0, min(durationMs, Int((sSec * 1000.0).rounded())))
        let eMs = max(sMs, min(durationMs, Int((eSec * 1000.0).rounded())))
        return (sMs, eMs)
    }

    static func groupWordsIntoSegments(_ words: [WordResultItem], durationMs: Int) -> [SegmentResultItem] {
        guard let first = words.first, let last = words.last else {
            return []
        }

        let startMs = max(0, min(durationMs, first.startMs))
        let endMs = max(startMs, min(durationMs, last.endMs))
        let pauseBeforeMs = startMs
        let text = words.map { $0.word }.joined(separator: " ")

        return [
            SegmentResultItem(
                startMs: startMs,
                endMs: endMs,
                text: text,
                pauseBeforeMs: pauseBeforeMs,
                words: words
            )
        ]
    }
}

// MARK: - Live Speech Session (iOS 26+)

@available(iOS 26.0, *)
final class LiveSpeechSession {
    private let mode: SpeechService.AppleSpeechMode
    private let customTerms: [String]
    private let onUpdate: ([String: Any]) -> Void
    private let lock = NSLock()
    private var continuation: AsyncStream<AnalyzerInput>.Continuation?
    private var analyzer: SpeechAnalyzer?
    private var bestFormat: AVAudioFormat?
    private var converter: AVAudioConverter?
    private var lastInputFormat: AVAudioFormat?
    private var analyzerTask: Task<Void, Never>?
    private var consumerTask: Task<Void, Never>?
    private var committedLines: [String] = []
    private var utteranceIndex = 0
    private var receivedAnyInput = false
    private var isStopped = false

    init(
        mode: SpeechService.AppleSpeechMode = .speechTranscriber,
        customTerms: [String] = [],
        onUpdate: @escaping ([String: Any]) -> Void
    ) {
        self.mode = mode
        self.customTerms = customTerms
        self.onUpdate = onUpdate
    }

    private func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    private func handleLiveResult(text rawText: AttributedString, isFinal: Bool) {
        let text = String(rawText.characters)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return }

        let payload: [String: Any] = self.withLock {
            if isFinal {
                self.committedLines.append(text)
                self.utteranceIndex += 1
                return [
                    "type": "live_partial",
                    "utterance_index": self.utteranceIndex,
                    "committed": self.committedLines,
                    "partial_text": "",
                    "guess": [String]()
                ]
            } else {
                let guessTokens = text
                    .split(whereSeparator: { $0.isWhitespace })
                    .map { String($0) }
                return [
                    "type": "live_partial",
                    "utterance_index": self.utteranceIndex,
                    "committed": self.committedLines,
                    "partial_text": text,
                    "guess": guessTokens
                ]
            }
        }
        self.onUpdate(payload)
    }

    func start() async throws {
        let targetLocale = Locale(identifier: "en-US")
        let format: AVAudioFormat?
        let analyzer: SpeechAnalyzer
        var capturedContinuation: AsyncStream<AnalyzerInput>.Continuation?
        let stream = AsyncStream<AnalyzerInput> { cont in
            capturedContinuation = cont
        }
        let newConsumerTask: Task<Void, Never>

        switch mode {
        case .speechTranscriber:
            guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                throw OpenPlaudError.speechError("Live SpeechTranscriber does not support en-US.")
            }

            let preset = SpeechTranscriber.Preset.timeIndexedProgressiveTranscription
            let transcriber = SpeechTranscriber(
                locale: locale,
                transcriptionOptions: preset.transcriptionOptions,
                reportingOptions: preset.reportingOptions.union([.volatileResults]),
                attributeOptions: preset.attributeOptions.union([.audioTimeRange])
            )
            let status = await AssetInventory.status(forModules: [transcriber])
            guard status == .installed else {
                throw OpenPlaudError.speechError("On-device Apple Speech model is not installed.")
            }

            format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
            analyzer = SpeechAnalyzer(modules: [transcriber])
            newConsumerTask = Task { [weak self] in
                do {
                    for try await result in transcriber.results {
                        guard let self = self else { break }
                        self.handleLiveResult(text: result.text, isFinal: result.isFinal)
                    }
                } catch {
                    // Swallow live preview stream errors; final file transcription handles authoritative output.
                }
            }

        case .dictationTranscriber:
            guard let locale = await DictationTranscriber.supportedLocale(equivalentTo: targetLocale) else {
                throw OpenPlaudError.speechError("Live DictationTranscriber does not support en-US.")
            }

            let preset = DictationTranscriber.Preset.progressiveLongDictation
            let transcriber = DictationTranscriber(
                locale: locale,
                contentHints: preset.contentHints,
                transcriptionOptions: preset.transcriptionOptions,
                reportingOptions: preset.reportingOptions.union([.volatileResults]),
                attributeOptions: preset.attributeOptions.union([.audioTimeRange])
            )
            let status = await AssetInventory.status(forModules: [transcriber])
            guard status == .installed else {
                throw OpenPlaudError.speechError("On-device Apple Dictation model is not installed.")
            }

            format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
            analyzer = SpeechAnalyzer(modules: [transcriber])
            if !customTerms.isEmpty {
                let context = AnalysisContext()
                context.contextualStrings[.general] = Array(customTerms.prefix(PersonalDictionaryParser.maxTerms))
                try? await analyzer.setContext(context)
            }
            newConsumerTask = Task { [weak self] in
                do {
                    for try await result in transcriber.results {
                        guard let self = self else { break }
                        self.handleLiveResult(text: result.text, isFinal: result.isFinal)
                    }
                } catch {
                    // Swallow live preview stream errors; final file transcription handles authoritative output.
                }
            }
        }

        let newAnalyzerTask: Task<Void, Never> = Task {
            _ = try? await analyzer.start(inputSequence: stream)
        }

        withLock {
            self.analyzer = analyzer
            self.bestFormat = format
            self.continuation = capturedContinuation
            self.isStopped = false
            self.receivedAnyInput = false
            self.committedLines = []
            self.utteranceIndex = 0
            self.consumerTask = newConsumerTask
            self.analyzerTask = newAnalyzerTask
        }
    }

    func pushBuffer(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        guard !isStopped, let cont = continuation else {
            lock.unlock()
            return
        }
        let targetFormat = bestFormat
        var activeConverter = converter
        let prevFormat = lastInputFormat
        lock.unlock()

        guard buffer.frameLength > 0 else { return }

        let bufferToYield: AVAudioPCMBuffer
        if let targetFormat = targetFormat, !Self.formatsMatch(buffer.format, targetFormat) {
            if activeConverter == nil || prevFormat == nil || !Self.formatsMatch(prevFormat!, buffer.format) {
                activeConverter = AVAudioConverter(from: buffer.format, to: targetFormat)
                activeConverter?.sampleRateConverterQuality = AVAudioQuality.max.rawValue
                lock.lock()
                converter = activeConverter
                lastInputFormat = buffer.format
                lock.unlock()
            }
            guard let activeConverter = activeConverter,
                  let converted = Self.convertBuffer(buffer, using: activeConverter, targetFormat: targetFormat) else {
                return
            }
            bufferToYield = converted
        } else {
            guard let copy = Self.copyPCMBuffer(buffer) else { return }
            bufferToYield = copy
        }

        lock.lock()
        guard !isStopped else {
            lock.unlock()
            return
        }
        receivedAnyInput = true
        lock.unlock()

        cont.yield(AnalyzerInput(buffer: bufferToYield))
    }

    func resetCommittedLines() {
        withLock {
            self.committedLines.removeAll(keepingCapacity: false)
            self.utteranceIndex = 0
        }
    }

    func stop() async {
        guard let (cont, activeAnalyzer, hadInput, activeAnalyzerTask, activeConsumerTask) = withLock({
            () -> (
                AsyncStream<AnalyzerInput>.Continuation?,
                SpeechAnalyzer?,
                Bool,
                Task<Void, Never>?,
                Task<Void, Never>?
            )? in
            if isStopped {
                return nil
            }
            isStopped = true
            let state = (continuation, analyzer, receivedAnyInput, analyzerTask, consumerTask)
            continuation = nil
            analyzer = nil
            converter = nil
            lastInputFormat = nil
            analyzerTask = nil
            consumerTask = nil
            return state
        }) else {
            return
        }

        cont?.finish()
        if let activeAnalyzer = activeAnalyzer {
            if hadInput {
                try? await activeAnalyzer.finalizeAndFinishThroughEndOfInput()
            } else {
                await activeAnalyzer.cancelAndFinishNow()
            }
        }
        await activeAnalyzerTask?.value
        activeConsumerTask?.cancel()
        await activeConsumerTask?.value
    }

    private static func formatsMatch(_ lhs: AVAudioFormat, _ rhs: AVAudioFormat) -> Bool {
        lhs.sampleRate == rhs.sampleRate
            && lhs.channelCount == rhs.channelCount
            && lhs.commonFormat == rhs.commonFormat
            && lhs.isInterleaved == rhs.isInterleaved
    }

    private static func copyPCMBuffer(_ source: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let copy = AVAudioPCMBuffer(pcmFormat: source.format, frameCapacity: source.frameLength) else {
            return nil
        }
        copy.frameLength = source.frameLength
        let srcList = UnsafeMutableAudioBufferListPointer(source.mutableAudioBufferList)
        let dstList = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
        guard srcList.count == dstList.count else { return nil }
        for i in 0..<srcList.count {
            let byteCount = Int(srcList[i].mDataByteSize)
            guard let srcData = srcList[i].mData, let dstData = dstList[i].mData, byteCount > 0 else {
                continue
            }
            memcpy(dstData, srcData, byteCount)
            dstList[i].mDataByteSize = srcList[i].mDataByteSize
        }
        return copy
    }

    private static func convertBuffer(
        _ source: AVAudioPCMBuffer,
        using converter: AVAudioConverter,
        targetFormat: AVAudioFormat
    ) -> AVAudioPCMBuffer? {
        let ratio = targetFormat.sampleRate / max(1.0, source.format.sampleRate)
        let capacity = AVAudioFrameCount(max(64.0, (Double(source.frameLength) * ratio).rounded(.up) + 64.0))
        guard let output = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
            return nil
        }
        var provided = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, outStatus in
            if provided {
                outStatus.pointee = .noDataNow
                return nil
            }
            provided = true
            outStatus.pointee = .haveData
            return source
        }
        guard error == nil, status != .error, output.frameLength > 0 else {
            return nil
        }
        return output
    }
}
