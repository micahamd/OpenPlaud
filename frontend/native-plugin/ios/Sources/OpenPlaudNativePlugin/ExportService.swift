import Foundation
#if canImport(UIKit)
import UIKit
#endif

enum ExportService {
    private static let defaultFilenameStem = "openplaud_transcript"
    private static let maxStemLength = 80
    private static let illegalCharsRegex = try! NSRegularExpression(pattern: #"[<>:"/\\|?*\x00-\x1f]+"#)
    private static let collapseWhitespaceUnderscoreRegex = try! NSRegularExpression(pattern: #"[\s_]+"#)

    static func sanitizeExportFilename(_ title: String, ext: String = ".txt") -> String {
        let range = NSRange(title.startIndex..<title.endIndex, in: title)
        let step1 = illegalCharsRegex.stringByReplacingMatches(
            in: title,
            options: [],
            range: range,
            withTemplate: "_"
        )
        let range2 = NSRange(step1.startIndex..<step1.endIndex, in: step1)
        let step2 = collapseWhitespaceUnderscoreRegex.stringByReplacingMatches(
            in: step1,
            options: [],
            range: range2,
            withTemplate: "_"
        )
        let trimSet = CharacterSet(charactersIn: ". _")
        var cleaned = step2.trimmingCharacters(in: trimSet)
        if cleaned.count > maxStemLength {
            cleaned = String(cleaned.prefix(maxStemLength)).trimmingCharacters(in: trimSet)
        }
        if cleaned.isEmpty {
            cleaned = defaultFilenameStem
        }
        let normalizedExt: String
        if ext.isEmpty || ext.hasPrefix(".") {
            normalizedExt = ext
        } else {
            normalizedExt = ".\(ext)"
        }
        return "\(cleaned)\(normalizedExt)"
    }

    static func formatDurationMmSs(_ ms: Int) -> String {
        let totalSeconds = max(0, ms / 1000)
        let hours = totalSeconds / 3600
        let rem = totalSeconds % 3600
        let minutes = rem / 60
        let seconds = rem % 60
        if hours > 0 {
            return String(format: "%d:%02d:%02d", hours, minutes, seconds)
        }
        return String(format: "%d:%02d", minutes, seconds)
    }

    static func formatTimestampTag(_ ms: Int) -> String {
        let totalSeconds = max(0, ms / 1000)
        let hours = totalSeconds / 3600
        let rem = totalSeconds % 3600
        let minutes = rem / 60
        let seconds = rem % 60
        if hours > 0 {
            return String(format: "[%02d:%02d:%02d]", hours, minutes, seconds)
        }
        return String(format: "[%02d:%02d]", minutes, seconds)
    }

    static func formatRecordingPlaintext(
        _ detail: RecordingDetailRecord,
        version: String = "active",
        includeTimestamps: Bool = false
    ) -> String {
        let useActive = version == "active" && detail.activeRevision != nil
        let versionLabel: String
        let segmentMap: [String: String]
        if useActive, let rev = detail.activeRevision {
            versionLabel = rev.provider == "manual" ? "Edited" : "Polished"
            segmentMap = rev.segmentMap
        } else {
            versionLabel = "Raw"
            segmentMap = [:]
        }

        let title = detail.title.isEmpty ? "Untitled Recording" : detail.title
        let headerLines = [
            "Title: \(title)",
            "Date: \(detail.createdAt)",
            "Duration: \(formatDurationMmSs(detail.totalDurationMs))",
            "Version: \(versionLabel)"
        ]

        var paragraphs: [String] = []
        for seg in detail.segments {
            let text: String
            if useActive, let mapped = segmentMap[seg.id] {
                text = mapped
            } else {
                text = seg.rawText
            }
            let stripped = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if stripped.isEmpty {
                continue
            }
            if includeTimestamps {
                paragraphs.append("\(formatTimestampTag(seg.startMs)) \(stripped)")
            } else {
                paragraphs.append(stripped)
            }
        }

        let body: String
        if !paragraphs.isEmpty {
            body = paragraphs.joined(separator: "\n\n")
        } else {
            let fallback: String
            if useActive {
                let activeTrimmed = detail.activeText.trimmingCharacters(in: .whitespacesAndNewlines)
                fallback = activeTrimmed.isEmpty
                    ? detail.rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                    : activeTrimmed
            } else {
                fallback = detail.rawText.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            body = fallback.isEmpty ? "(Empty transcript)" : fallback
        }

        return headerLines.joined(separator: "\n") + "\n\n" + body + "\n"
    }

    #if canImport(UIKit)
    @MainActor
    static func presentShareSheet(
        filename: String,
        text: String,
        from viewController: UIViewController?
    ) async throws -> Bool {
        let safeFilename: String
        if filename.lowercased().hasSuffix(".txt") {
            let stem = String(filename.dropLast(4))
            safeFilename = sanitizeExportFilename(stem, ext: ".txt")
        } else {
            safeFilename = sanitizeExportFilename(filename, ext: ".txt")
        }

        let fileURL = FileManager.default.temporaryDirectory.appendingPathComponent(safeFilename)
        guard let data = text.data(using: .utf8) else {
            throw OpenPlaudError.ioError("Failed to encode export text as UTF-8.")
        }
        do {
            try data.write(to: fileURL, options: .atomic)
        } catch {
            throw OpenPlaudError.ioError("Failed to write temporary export file: \(error.localizedDescription)")
        }

        guard let presenter = viewController ?? activeRootViewController() else {
            try? FileManager.default.removeItem(at: fileURL)
            throw OpenPlaudError.ioError("No presenting view controller available for share sheet.")
        }

        return await withCheckedContinuation { continuation in
            let activityVC = UIActivityViewController(
                activityItems: [fileURL],
                applicationActivities: nil
            )
            if let popover = activityVC.popoverPresentationController {
                popover.sourceView = presenter.view
                let bounds = presenter.view.bounds
                popover.sourceRect = CGRect(x: bounds.midX, y: bounds.midY, width: 1, height: 1)
                popover.permittedArrowDirections = []
            }
            activityVC.completionWithItemsHandler = { _, _, _, _ in
                try? FileManager.default.removeItem(at: fileURL)
                continuation.resume(returning: true)
            }
            presenter.present(activityVC, animated: true, completion: nil)
        }
    }

    @MainActor
    private static func activeRootViewController() -> UIViewController? {
        let scenes = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
        let activeScene = scenes.first { $0.activationState == .foregroundActive } ?? scenes.first
        let keyWindow = activeScene?.windows.first { $0.isKeyWindow } ?? activeScene?.windows.first
        var topVC = keyWindow?.rootViewController
        while let presented = topVC?.presentedViewController {
            topVC = presented
        }
        return topVC
    }
    #endif
}
