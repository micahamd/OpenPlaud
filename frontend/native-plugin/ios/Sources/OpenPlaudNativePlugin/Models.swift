import Foundation

enum OpenPlaudConstants {
    static let version = "0.5.0-ios"
    static let promptVersion = "cleanup_v2"
    static let polishPromptSummary =
        "Structure, reformat, and refine each paragraph to fix capitalization, punctuation, "
        + "formatting, and overall flow while preserving the core meaning without omitting content.\n"
        + "Remove all excess blank spaces and verbal filler words such as \"uh\", \"um\", \"hmm\", "
        + "and similar hesitations.\n"
        + "Make word substitutions only as a last resort when absolutely necessary to correct "
        + "speech-recognition mishearings."
    static let sampleRate: Int = 16000
    static let channels: Int = 1
    static let fftSize: Int = 512
    static let hopLength: Int = 320
    static let nMels: Int = 64
    static let opspMagic = "OPSP"
    static let opspVersion: UInt32 = 1
    static let previewLength: Int = 200
}

enum PersonalDictionaryParser {
    static let maxTerms = 100
    static let maxTermLength = 80

    static func parse(_ raw: String?) -> [String] {
        guard let raw = raw, !raw.isEmpty else {
            return []
        }

        let parts = raw.unicodeScalars.split(whereSeparator: { scalar in
            scalar == "\r" || scalar == "\n" || scalar == ","
        })
        var seen = Set<String>()
        var result: [String] = []
        result.reserveCapacity(min(parts.count, maxTerms))

        for part in parts {
            let strippedScalars = part.filter {
                $0.properties.generalCategory != .control
            }
            let cleaned = String(String.UnicodeScalarView(strippedScalars))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty, cleaned.count <= maxTermLength else {
                continue
            }

            let dedupeKey = cleaned.lowercased()
            guard !seen.contains(dedupeKey) else {
                continue
            }
            seen.insert(dedupeKey)
            result.append(cleaned)
            if result.count >= maxTerms {
                break
            }
        }

        return result
    }

    static func serialize(_ terms: [String]) -> String {
        parse(terms.joined(separator: "\n")).joined(separator: "\n")
    }
}

enum OpenPlaudError: LocalizedError {
    case notFound(String)
    case invalidArgument(String)
    case databaseError(String)
    case dspError(String)
    case smtpError(String)
    case ioError(String)
    case speechError(String)
    case refinementError(String)

    var errorDescription: String? {
        switch self {
        case .notFound(let msg),
             .invalidArgument(let msg),
             .databaseError(let msg),
             .dspError(let msg),
             .smtpError(let msg),
             .ioError(let msg),
             .speechError(let msg),
             .refinementError(let msg):
            return msg
        }
    }
}

private let isoFormatterLock = NSLock()
private let sharedISOFormatter: ISO8601DateFormatter = {
    let formatter = ISO8601DateFormatter()
    formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    formatter.timeZone = TimeZone(secondsFromGMT: 0)
    return formatter
}()

func isoNowString() -> String {
    isoFormatterLock.lock()
    defer { isoFormatterLock.unlock() }
    return sharedISOFormatter.string(from: Date())
}

func newOpenPlaudID() -> String {
    UUID().uuidString.lowercased()
}

func encodeJSONString<T: Encodable>(_ value: T, fallback: String) -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    guard let data = try? encoder.encode(value),
          let str = String(data: data, encoding: .utf8) else {
        return fallback
    }
    return str
}

func decodeStringMap(from json: String) -> [String: String] {
    guard let data = json.data(using: .utf8),
          let decoded = try? JSONDecoder().decode([String: String].self, from: data) else {
        return [:]
    }
    return decoded
}

func decodeStringArray(from json: String) -> [String] {
    guard let data = json.data(using: .utf8),
          let decoded = try? JSONDecoder().decode([String].self, from: data) else {
        return []
    }
    return decoded
}

struct AudioAssetRecord: Equatable {
    var id: String
    var filePath: String
    var sampleRate: Int
    var channels: Int
    var durationMs: Int
    var sha256: String
    var audioDiscarded: Bool
    var createdAt: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "file_path": filePath,
            "sample_rate": sampleRate,
            "channels": channels,
            "duration_ms": durationMs,
            "sha256": sha256,
            "audio_discarded": audioDiscarded,
            "created_at": createdAt
        ]
    }
}

struct RecordingClipRecord: Equatable {
    var id: String
    var recordingId: String
    var orderIndex: Int
    var sourceAssetId: String
    var sourceStartMs: Int
    var sourceEndMs: Int
    var timelineStartMs: Int
    var timelineEndMs: Int
    var sourceRecordingId: String?

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "recording_id": recordingId,
            "order_index": orderIndex,
            "source_asset_id": sourceAssetId,
            "source_start_ms": sourceStartMs,
            "source_end_ms": sourceEndMs,
            "timeline_start_ms": timelineStartMs,
            "timeline_end_ms": timelineEndMs,
            "source_recording_id": sourceRecordingId ?? NSNull()
        ]
    }
}

struct TranscriptWordRecord: Equatable {
    var id: String
    var segmentId: String
    var recordingId: String
    var orderIndex: Int
    var word: String
    var startMs: Int
    var endMs: Int
    var confidence: Double
    var timingSource: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "segment_id": segmentId,
            "recording_id": recordingId,
            "order_index": orderIndex,
            "word": word,
            "start_ms": startMs,
            "end_ms": endMs,
            "confidence": confidence,
            "timing_source": timingSource
        ]
    }
}

struct TranscriptSegmentRecord: Equatable {
    var id: String
    var recordingId: String
    var clipId: String
    var orderIndex: Int
    var startMs: Int
    var endMs: Int
    var rawText: String
    var pauseBeforeMs: Int
    var words: [TranscriptWordRecord]

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "recording_id": recordingId,
            "clip_id": clipId,
            "order_index": orderIndex,
            "start_ms": startMs,
            "end_ms": endMs,
            "raw_text": rawText,
            "pause_before_ms": pauseBeforeMs,
            "words": words.map { $0.toDictionary() }
        ]
    }
}

struct RefinementRevisionRecord: Equatable {
    var id: String
    var recordingId: String
    var provider: String
    var modelName: String
    var promptVersion: String
    var parentRevisionId: String?
    var segmentMap: [String: String]
    var segmentMapJson: String
    var fullRefinedText: String
    var retentionScore: Double
    var flaggedSegmentIds: [String]
    var flaggedSegmentIdsJson: String
    var createdAt: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "recording_id": recordingId,
            "provider": provider,
            "model_name": modelName,
            "prompt_version": promptVersion,
            "parent_revision_id": parentRevisionId ?? NSNull(),
            "segment_map": segmentMap,
            "segment_map_json": segmentMapJson,
            "full_refined_text": fullRefinedText,
            "retention_score": retentionScore,
            "flagged_segment_ids": flaggedSegmentIds,
            "flagged_segment_ids_json": flaggedSegmentIdsJson,
            "created_at": createdAt
        ]
    }
}

struct RecordingSummaryRecord: Equatable {
    var id: String
    var title: String
    var status: String
    var transcriptionEngine: String
    var activeAudioAssetId: String?
    var activeRevisionId: String?
    var spectrogramPath: String?
    var hasAudio: Bool
    var hasSpectrogram: Bool
    var totalDurationMs: Int
    var isStitched: Bool
    var errorMessage: String?
    var archived: Bool
    var createdAt: String
    var updatedAt: String
    var revisionCount: Int
    var activeProvider: String?
    var previewText: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "title": title,
            "status": status,
            "transcription_engine": transcriptionEngine,
            "active_audio_asset_id": activeAudioAssetId ?? NSNull(),
            "active_revision_id": activeRevisionId ?? NSNull(),
            "spectrogram_path": spectrogramPath ?? NSNull(),
            "has_audio": hasAudio,
            "has_spectrogram": hasSpectrogram,
            "total_duration_ms": totalDurationMs,
            "is_stitched": isStitched,
            "error_message": errorMessage ?? NSNull(),
            "archived": archived,
            "created_at": createdAt,
            "updated_at": updatedAt,
            "revision_count": revisionCount,
            "active_provider": activeProvider ?? NSNull(),
            "preview_text": previewText
        ]
    }
}

struct RecordingDetailRecord: Equatable {
    var id: String
    var title: String
    var status: String
    var transcriptionEngine: String
    var activeAudioAssetId: String?
    var activeRevisionId: String?
    var spectrogramPath: String?
    var hasAudio: Bool
    var hasSpectrogram: Bool
    var totalDurationMs: Int
    var isStitched: Bool
    var errorMessage: String?
    var createdAt: String
    var updatedAt: String
    var archived: Bool
    var audioAsset: AudioAssetRecord?
    var clips: [RecordingClipRecord]
    var segments: [TranscriptSegmentRecord]
    var revisions: [RefinementRevisionRecord]
    var activeRevision: RefinementRevisionRecord?
    var rawText: String
    var activeText: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "title": title,
            "status": status,
            "transcription_engine": transcriptionEngine,
            "active_audio_asset_id": activeAudioAssetId ?? NSNull(),
            "active_revision_id": activeRevisionId ?? NSNull(),
            "spectrogram_path": spectrogramPath ?? NSNull(),
            "has_audio": hasAudio,
            "has_spectrogram": hasSpectrogram,
            "total_duration_ms": totalDurationMs,
            "is_stitched": isStitched,
            "error_message": errorMessage ?? NSNull(),
            "created_at": createdAt,
            "updated_at": updatedAt,
            "archived": archived,
            "audio_asset": audioAsset?.toDictionary() ?? NSNull(),
            "clips": clips.map { $0.toDictionary() },
            "segments": segments.map { $0.toDictionary() },
            "revisions": revisions.map { $0.toDictionary() },
            "active_revision": activeRevision?.toDictionary() ?? NSNull(),
            "raw_text": rawText,
            "active_text": activeText
        ]
    }
}

struct SpectrogramMeta: Equatable {
    var specPath: String?
    var sampleRate: Int
    var hopLength: Int
    var nMels: Int
    var nFrames: Int
    var durationMs: Int
    var frameMs: Double

    func toDictionary() -> [String: Any] {
        [
            "spec_path": specPath ?? NSNull(),
            "sample_rate": sampleRate,
            "hop_length": hopLength,
            "n_mels": nMels,
            "n_frames": nFrames,
            "duration_ms": durationMs,
            "frame_ms": frameMs
        ]
    }
}

struct SegmentInputItem: Equatable {
    var id: String
    var text: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "text": text
        ]
    }
}

struct WordResultItem: Equatable {
    var word: String
    var startMs: Int
    var endMs: Int
    var confidence: Double
    var timingSource: String

    func toDictionary() -> [String: Any] {
        [
            "word": word,
            "start_ms": startMs,
            "end_ms": endMs,
            "confidence": confidence,
            "timing_source": timingSource
        ]
    }
}

struct SegmentResultItem: Equatable {
    var startMs: Int
    var endMs: Int
    var text: String
    var pauseBeforeMs: Int
    var words: [WordResultItem]

    func toDictionary() -> [String: Any] {
        [
            "start_ms": startMs,
            "end_ms": endMs,
            "text": text,
            "pause_before_ms": pauseBeforeMs,
            "words": words.map { $0.toDictionary() }
        ]
    }
}

struct AppleSpeechStatus: Equatable {
    var available: Bool
    var installed: Bool
    var locale: String
    var message: String

    func toDictionary() -> [String: Any] {
        [
            "available": available,
            "installed": installed,
            "locale": locale,
            "message": message
        ]
    }
}

struct EarlybirdModelStatus: Equatable {
    var available: Bool
    var installed: Bool
    var sizeBytes: Int64
    var message: String

    func toDictionary() -> [String: Any] {
        [
            "available": available,
            "installed": installed,
            "size_bytes": sizeBytes,
            "message": message
        ]
    }
}

struct LocalGGUFModelInfo: Equatable, Codable {
    var id: String
    var displayName: String
    var filename: String
    var source: String
    var sizeBytes: Int64
    var sha256: String?
    var addedAt: String

    func toDictionary() -> [String: Any] {
        [
            "id": id,
            "display_name": displayName,
            "filename": filename,
            "source": source,
            "size_bytes": sizeBytes,
            "sha256": sha256 ?? NSNull(),
            "added_at": addedAt
        ]
    }
}

struct LocalGGUFStatus: Equatable {
    var available: Bool
    var installed: Bool
    var activeModelId: String?
    var models: [LocalGGUFModelInfo]
    var presetRef: String
    var presetSizeBytes: Int64
    var downloadState: String
    var downloadTarget: String?
    var downloadProgress: Double
    var bytesWritten: Int64
    var totalBytes: Int64
    var hasResumeData: Bool
    var message: String
    var error: String?

    func toDictionary() -> [String: Any] {
        [
            "available": available,
            "installed": installed,
            "active_model_id": activeModelId ?? NSNull(),
            "models": models.map { $0.toDictionary() },
            "preset_ref": presetRef,
            "preset_size_bytes": presetSizeBytes,
            "download_state": downloadState,
            "download_target": downloadTarget ?? NSNull(),
            "download_progress": downloadProgress,
            "bytes_written": bytesWritten,
            "total_bytes": totalBytes,
            "has_resume_data": hasResumeData,
            "message": message,
            "error": error ?? NSNull()
        ]
    }
}

struct AppleFoundationStatus: Equatable {
    var available: Bool
    var reason: String

    func toDictionary() -> [String: Any] {
        [
            "available": available,
            "reason": reason
        ]
    }
}

struct RefinementResultItem: Equatable {
    var provider: String
    var modelName: String
    var promptVersion: String
    var segmentMap: [String: String]
    var fullText: String
    var retentionScore: Double
    var flaggedSegmentIds: [String]

    func toDictionary() -> [String: Any] {
        [
            "provider": provider,
            "model_name": modelName,
            "prompt_version": promptVersion,
            "segment_map": segmentMap,
            "full_text": fullText,
            "retention_score": retentionScore,
            "flagged_segment_ids": flaggedSegmentIds
        ]
    }
}

struct WavInfo: Equatable {
    var filePath: String
    var sampleRate: Int
    var channels: Int
    var durationMs: Int
    var sha256: String
    var frames: Int
}

struct ClipTimelineMapping: Equatable {
    var index: Int
    var trimStartMs: Int
    var trimEndMs: Int
    var timelineStartMs: Int
    var timelineEndMs: Int
}

struct SpectrogramStitchEntry: Equatable {
    var specPath: URL
    var durationMs: Int?
    var speechStartMs: Int?
    var speechEndMs: Int?
}

struct WavStitchEntry: Equatable {
    var wavPath: URL
    var speechStartMs: Int?
    var speechEndMs: Int?
}

struct RecordingInsertSeed: Equatable {
    var id: String
    var title: String
    var status: String
    var transcriptionEngine: String
    var activeAudioAssetId: String?
    var useExplicitActiveAudioAssetId: Bool
    var spectrogramPath: String?
    var activeRevisionId: String?
    var totalDurationMs: Int
    var isStitched: Bool
    var errorMessage: String?
    var archived: Bool
    var createdAt: String
    var updatedAt: String

    init(
        id: String = newOpenPlaudID(),
        title: String,
        status: String = "ready",
        transcriptionEngine: String,
        activeAudioAssetId: String? = nil,
        useExplicitActiveAudioAssetId: Bool = false,
        spectrogramPath: String? = nil,
        activeRevisionId: String? = nil,
        totalDurationMs: Int = 0,
        isStitched: Bool = false,
        errorMessage: String? = nil,
        archived: Bool = false,
        createdAt: String = isoNowString(),
        updatedAt: String? = nil
    ) {
        self.id = id
        self.title = title
        self.status = status
        self.transcriptionEngine = transcriptionEngine
        self.activeAudioAssetId = activeAudioAssetId
        self.useExplicitActiveAudioAssetId = useExplicitActiveAudioAssetId
        self.spectrogramPath = spectrogramPath
        self.activeRevisionId = activeRevisionId
        self.totalDurationMs = totalDurationMs
        self.isStitched = isStitched
        self.errorMessage = errorMessage
        self.archived = archived
        self.createdAt = createdAt
        self.updatedAt = updatedAt ?? createdAt
    }
}

struct SplitBundle: Equatable {
    var recording: RecordingInsertSeed
    var audioAsset: AudioAssetRecord?
    var clips: [RecordingClipRecord]
    var segments: [TranscriptSegmentRecord]
    var revisions: [RefinementRevisionRecord]
    var activeRevisionId: String?
    var spectrogramPath: String?
}

typealias StitchBundle = SplitBundle
