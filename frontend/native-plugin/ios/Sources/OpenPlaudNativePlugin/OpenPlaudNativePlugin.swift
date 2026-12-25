import Capacitor
import Foundation
#if canImport(UIKit)
import UIKit
import UniformTypeIdentifiers
#endif

@objc(OpenPlaudNativePlugin)
public class OpenPlaudNativePlugin: CAPPlugin, CAPBridgedPlugin {
    public let identifier = "OpenPlaudNativePlugin"
    public let jsName = "OpenPlaudNative"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "health", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "listDevices", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "getSettings", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "updateSettings", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "getGoogleAuthStatus", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "listGoogleModels", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "listOllamaModels", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "getRefinementPrompt", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "listRecordings", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "getRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "startRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "stopRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "pauseRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "resumeRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "commitRollingBuffer", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "getActiveRecordingState", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "importRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "retranscribeRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "updateRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "deleteRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "refreshRecordingStates", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "fetchExportTxt", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "shareExportTxt", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "downloadSpeechModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "downloadEarlybirdModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "deleteEarlybirdModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "downloadLocalLlmModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "cancelLocalLlmDownload", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "importLocalLlmModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "deleteLocalLlmModel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "sendExportEmail", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "fetchSpectrogram", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "manualEdit", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "refine", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "splitRecording", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "stitchRecordings", returnType: CAPPluginReturnPromise)
    ]

    private var core: OpenPlaudCoreService?
    private var initErrorMessage: String?
    #if canImport(UIKit)
    private var ggufPickerDelegate: GGUFDocumentPickerDelegate?
    #endif

    public override func load() {
        super.load()
        #if canImport(UIKit)
        DispatchQueue.main.async { [weak self] in
            guard let webView = self?.bridge?.webView else { return }
            let scrollView = webView.scrollView
            scrollView.minimumZoomScale = 1.0
            scrollView.maximumZoomScale = 1.0
            scrollView.zoomScale = 1.0
            scrollView.bouncesZoom = false
            scrollView.pinchGestureRecognizer?.isEnabled = false
        }
        #endif
        do {
            let service = try OpenPlaudCoreService(registerAsShared: true)
            service.onRecordingEvent = { [weak self] payload in
                self?.notifyListeners("recordingEvent", data: payload)
            }
            service.onGlobalEvent = { [weak self] payload in
                self?.notifyListeners("globalEvent", data: payload)
            }
            self.core = service
            self.initErrorMessage = nil

            if let pending = service.consumePendingIntentAction() {
                Task.detached { [weak service] in
                    guard let service = service else { return }
                    switch pending {
                    case "toggle_recording":
                        await service.toggleRecordingFromIntent()
                    case "commit_rolling_buffer":
                        _ = try? await service.commitRollingBuffer(title: nil, engine: nil, runSync: false)
                    default:
                        break
                    }
                }
            }
        } catch {
            self.core = nil
            self.initErrorMessage = error.localizedDescription
        }
    }

    private func requireCore(_ call: CAPPluginCall) -> OpenPlaudCoreService? {
        if let core = core {
            return core
        }
        call.reject(initErrorMessage ?? "OpenPlaudNativePlugin failed to initialize.")
        return nil
    }

    // MARK: - System & Settings

    @objc func health(_ call: CAPPluginCall) {
        if let core = core {
            call.resolve(core.health())
        } else {
            call.resolve([
                "status": "error",
                "version": OpenPlaudConstants.version
            ])
        }
    }

    @objc func listDevices(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        call.resolve(["devices": core.listDevices()])
    }

    @objc func getSettings(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        Task {
            let data = await core.getSettings()
            call.resolve(data)
        }
    }

    @objc func updateSettings(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        var updates: [String: Any] = [:]
        let keys = [
            "default_asr_engine",
            "default_refinement_provider",
            "default_input_device",
            "agy_model",
            "live_transcription_enabled",
            "auto_discard_audio",
            "auto_chunk_seconds",
            "rolling_buffer_enabled",
            "hybrid_uncertainty_routing",
            "use_bluetooth_mic",
            "personal_dictionary",
            "local_llm_base_url",
            "local_llm_model",
            "local_llm_thinking_enabled",
            "smtp_host",
            "smtp_port",
            "smtp_username",
            "smtp_from_email",
            "smtp_use_tls",
            "default_email_to",
            "smtp_password"
        ]
        for key in keys where call.options.keys.contains(key) {
            if let value = call.options[key] {
                updates[key] = value
            } else {
                updates[key] = NSNull()
            }
        }
        Task {
            do {
                let data = try await core.updateSettings(updates)
                call.resolve(data)
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func getGoogleAuthStatus(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        call.resolve(core.getGoogleAuthStatus())
    }

    @objc func listGoogleModels(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        call.resolve(core.listGoogleModels())
    }

    @objc func listOllamaModels(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        call.resolve(core.listOllamaModels())
    }

    @objc func getRefinementPrompt(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        call.resolve(core.getRefinementPrompt())
    }

    @objc func downloadSpeechModel(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let engine = call.getString("engine")
        Task {
            do {
                let status = try await core.downloadSpeechModel(engine: engine)
                call.resolve(status.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func downloadEarlybirdModel(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        Task {
            do {
                let status = try await core.downloadEarlybirdModel()
                call.resolve(status.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func deleteEarlybirdModel(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        do {
            let status = try core.deleteEarlybirdModel()
            call.resolve(status.toDictionary())
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func downloadLocalLlmModel(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let source = call.getString("source")
        let resume = call.getBool("resume") ?? false
        Task {
            do {
                let status = try await core.downloadLocalLlmModel(source: source, resume: resume)
                call.resolve(status.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func cancelLocalLlmDownload(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let status = core.cancelLocalLlmDownload()
        call.resolve(status.toDictionary())
    }

    @objc func importLocalLlmModel(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        #if canImport(UIKit)
        Task { @MainActor in
            guard let presenter = self.bridge?.viewController else {
                call.reject("Unable to present file picker: no active view controller.")
                return
            }
            let picker = UIDocumentPickerViewController(
                forOpeningContentTypes: [.data, .item],
                asCopy: false
            )
            picker.allowsMultipleSelection = false
            let delegate = GGUFDocumentPickerDelegate(
                onPick: { [weak self] url in
                    self?.ggufPickerDelegate = nil
                    Task.detached(priority: .userInitiated) {
                        do {
                            let status = try core.importLocalLlmFile(url: url)
                            call.resolve(status.toDictionary())
                        } catch {
                            call.reject(error.localizedDescription)
                        }
                    }
                },
                onCancel: { [weak self] in
                    self?.ggufPickerDelegate = nil
                    let status = core.localGGUFModelManager.status(activeModelId: core.localLlmModel)
                    call.resolve(status.toDictionary())
                }
            )
            self.ggufPickerDelegate = delegate
            picker.delegate = delegate
            presenter.present(picker, animated: true)
        }
        #else
        call.reject("GGUF file import is only supported on iOS.")
        #endif
    }

    @objc func deleteLocalLlmModel(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        do {
            let status = try core.deleteLocalLlmModel(id: id)
            call.resolve(status.toDictionary())
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    // MARK: - Recordings CRUD

    @objc func listRecordings(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let query = call.getString("q")
        let includeArchived = call.getBool("include_archived") ?? false
        do {
            let summaries = try core.listRecordings(query: query, includeArchived: includeArchived)
            call.resolve(["recordings": summaries.map { $0.toDictionary() }])
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func getRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        do {
            let detail = try core.getRecordingDetail(id: id)
            call.resolve(detail.toDictionary())
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func startRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let title = call.getString("title")
        let engine = call.getString("engine")
        Task {
            do {
                let detail = try await core.startRecording(title: title, engine: engine)
                call.resolve(detail.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func stopRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        Task {
            do {
                let detail = try await core.stopRecording(id: id, runSync: false)
                call.resolve(detail.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func pauseRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        do {
            let payload = try core.pauseRecording(id: id)
            call.resolve(payload)
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func resumeRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        do {
            let payload = try core.resumeRecording(id: id)
            call.resolve(payload)
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func commitRollingBuffer(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let title = call.getString("title")
        let engine = call.getString("engine")
        Task {
            do {
                let detail = try await core.commitRollingBuffer(title: title, engine: engine, runSync: false)
                call.resolve(detail.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func getActiveRecordingState(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        call.resolve(core.getActiveRecordingState())
    }

    @objc func importRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let filename = call.getString("filename") ?? "recording.m4a"
        guard let base64 = call.getString("data_base64"),
              let data = Data(base64Encoded: base64) else {
            call.reject("Invalid or missing data_base64 parameter.")
            return
        }
        let title = call.getString("title")
        let engine = call.getString("engine")
        let runSync = call.getBool("sync") ?? false
        Task {
            do {
                let detail = try await core.importRecording(
                    filename: filename,
                    data: data,
                    title: title,
                    engine: engine,
                    runSync: runSync
                )
                call.resolve(detail.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func retranscribeRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        let engine = call.getString("engine")
        Task {
            do {
                let detail = try await core.retranscribeRecording(id: id, engine: engine, runSync: false)
                call.resolve(detail.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func updateRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        let title = call.options.keys.contains("title") ? call.getString("title") : nil
        let archived = call.options.keys.contains("archived") ? call.getBool("archived") : nil
        let updateActiveRevision = call.options.keys.contains("active_revision_id")
        let activeRevisionId: String? = updateActiveRevision ? call.getString("active_revision_id") : nil
        do {
            let detail = try core.updateRecording(
                id: id,
                title: title,
                archived: archived,
                updateActiveRevision: updateActiveRevision,
                activeRevisionId: activeRevisionId
            )
            call.resolve(detail.toDictionary())
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func deleteRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        Task {
            do {
                try await core.deleteRecording(id: id)
                call.resolve(["deleted": true, "id": id])
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func refreshRecordingStates(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        do {
            let payload = try core.refreshRecordingStates()
            call.resolve(payload)
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    // MARK: - Export & Email

    @objc func fetchExportTxt(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        let version = call.getString("version") ?? "active"
        let includeTimestamps = call.getBool("include_timestamps") ?? false
        do {
            let exported = try core.fetchExportTxt(
                id: id,
                version: version,
                includeTimestamps: includeTimestamps
            )
            call.resolve([
                "filename": exported.filename,
                "text": exported.text
            ])
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func shareExportTxt(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        let version = call.getString("version") ?? "active"
        let includeTimestamps = call.getBool("include_timestamps") ?? false
        do {
            let exported = try core.fetchExportTxt(
                id: id,
                version: version,
                includeTimestamps: includeTimestamps
            )
            #if canImport(UIKit)
            Task { @MainActor in
                do {
                    let shared = try await ExportService.presentShareSheet(
                        filename: exported.filename,
                        text: exported.text,
                        from: self.bridge?.viewController
                    )
                    call.resolve(["shared": shared])
                } catch {
                    call.reject(error.localizedDescription)
                }
            }
            #else
            call.reject("Share sheet is only supported on iOS.")
            #endif
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func sendExportEmail(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        let toEmail = call.getString("to_email")
        let subject = call.getString("subject")
        let version = call.getString("version") ?? "active"
        let includeTimestamps = call.getBool("include_timestamps") ?? false
        let attachTxt = call.getBool("attach_txt") ?? false
        Task {
            do {
                let result = try await core.sendExportEmail(
                    id: id,
                    toEmail: toEmail,
                    subject: subject,
                    version: version,
                    includeTimestamps: includeTimestamps,
                    attachTxt: attachTxt
                )
                call.resolve(result)
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    // MARK: - Spectrogram, Editing, Refinement, Split & Stitch

    @objc func fetchSpectrogram(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        do {
            let payload = try core.getSpectrogramBinaryPayload(id: id)
            call.resolve(payload)
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func manualEdit(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        guard let rawEdits = call.getObject("segment_edits") else {
            call.reject("Missing required parameter: segment_edits")
            return
        }
        var segmentEdits: [String: String] = [:]
        for (key, value) in rawEdits {
            if let str = value as? String {
                segmentEdits[key] = str
            }
        }
        do {
            let detail = try core.manualEdit(id: id, segmentEdits: segmentEdits)
            call.resolve(detail.toDictionary())
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func refine(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        let provider = call.getString("provider")
        Task {
            do {
                let detail = try await core.refine(id: id, provider: provider)
                call.resolve(detail.toDictionary())
            } catch {
                call.reject(error.localizedDescription)
            }
        }
    }

    @objc func splitRecording(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty else {
            call.reject("Missing required parameter: id")
            return
        }
        guard let splitMs = call.getInt("split_ms") else {
            call.reject("Missing required parameter: split_ms")
            return
        }
        let smartSnap = call.getBool("smart_snap") ?? true
        let keepOriginal = call.getBool("keep_original") ?? true
        do {
            let result = try core.splitRecording(
                id: id,
                splitMs: splitMs,
                smartSnap: smartSnap,
                keepOriginal: keepOriginal
            )
            call.resolve(result)
        } catch {
            call.reject(error.localizedDescription)
        }
    }

    @objc func stitchRecordings(_ call: CAPPluginCall) {
        guard let core = requireCore(call) else { return }
        let rawIds = call.getArray("recording_ids", String.self) ?? []
        let title = call.getString("title")
        let trimDeadAir = call.getBool("trim_dead_air") ?? true
        let pauseGapMs = call.getInt("pause_gap_ms") ?? 500
        let fadeMs = call.getInt("fade_ms") ?? 25
        let normalizeLoudness = call.getBool("normalize_loudness") ?? true
        do {
            let detail = try core.stitchRecordings(
                recordingIds: rawIds,
                title: title,
                trimDeadAir: trimDeadAir,
                pauseGapMs: pauseGapMs,
                fadeMs: fadeMs,
                normalizeLoudness: normalizeLoudness
            )
            call.resolve(detail.toDictionary())
        } catch {
            call.reject(error.localizedDescription)
        }
    }
}

#if canImport(UIKit)
private final class GGUFDocumentPickerDelegate: NSObject, UIDocumentPickerDelegate {
    private let onPick: (URL) -> Void
    private let onCancel: () -> Void

    init(onPick: @escaping (URL) -> Void, onCancel: @escaping () -> Void) {
        self.onPick = onPick
        self.onCancel = onCancel
    }

    func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
        guard let url = urls.first else {
            onCancel()
            return
        }
        onPick(url)
    }

    func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
        onCancel()
    }
}
#endif
