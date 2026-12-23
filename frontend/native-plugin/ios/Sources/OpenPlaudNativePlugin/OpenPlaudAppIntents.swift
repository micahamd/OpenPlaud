#if canImport(AppIntents)
import AppIntents
import Foundation
#if canImport(UIKit)
import UIKit
#endif

@available(iOS 16.0, *)
public struct ToggleOpenPlaudRecordingIntent: AppIntent {
    public static var title: LocalizedStringResource = "Toggle OpenPlaud Recording"
    public static var description = IntentDescription("Starts or stops voice recording in OpenPlaud.")
    public static var openAppWhenRun: Bool = true

    public init() {}

    @MainActor
    public func perform() async throws -> some IntentResult {
        #if os(iOS) && canImport(UIKit)
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        #endif

        if let service = OpenPlaudCoreService.sharedActive {
            await service.toggleRecordingFromIntent()
        } else {
            OpenPlaudCoreService.pendingIntentAction = "toggle_recording"
        }
        return .result()
    }
}

@available(iOS 16.0, *)
public struct CaptureRollingBufferIntent: AppIntent {
    public static var title: LocalizedStringResource = "Save Last 30 Seconds in OpenPlaud"
    public static var description = IntentDescription("Saves the rolling 30-second RAM audio buffer into a transcribed OpenPlaud note.")
    public static var openAppWhenRun: Bool = true

    public init() {}

    @MainActor
    public func perform() async throws -> some IntentResult {
        #if os(iOS) && canImport(UIKit)
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        #endif

        if let service = OpenPlaudCoreService.sharedActive {
            _ = try? await service.commitRollingBuffer(title: nil, engine: nil, runSync: false)
        } else {
            OpenPlaudCoreService.pendingIntentAction = "commit_rolling_buffer"
        }
        return .result()
    }
}

@available(iOS 16.0, *)
public struct OpenPlaudAppShortcuts: AppShortcutsProvider {
    public static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: ToggleOpenPlaudRecordingIntent(),
            phrases: [
                "Toggle recording in \(.applicationName)",
                "Start or stop recording in \(.applicationName)",
                "Record with \(.applicationName)"
            ],
            shortTitle: "Toggle Recording",
            systemImageName: "mic.fill"
        )
        AppShortcut(
            intent: CaptureRollingBufferIntent(),
            phrases: [
                "Save last 30 seconds in \(.applicationName)",
                "Capture rolling buffer in \(.applicationName)"
            ],
            shortTitle: "Save Last 30 Seconds",
            systemImageName: "clock.arrow.circlepath"
        )
    }
}
#endif
