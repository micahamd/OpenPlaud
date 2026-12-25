import AVFoundation
import Foundation
#if canImport(UIKit)
import UIKit
#endif

final class OpenPlaudCoreService {
    private static let settingsPrefix = "com.micahamd.openplaud.settings."
    private static let keyDefaultAsrEngine = settingsPrefix + "default_asr_engine"
    private static let keyDefaultRefinementProvider = settingsPrefix + "default_refinement_provider"
    private static let keyAutoDiscardAudio = settingsPrefix + "auto_discard_audio"
    private static let keyLiveTranscriptionEnabled = settingsPrefix + "live_transcription_enabled"
    private static let keyAutoChunkSeconds = settingsPrefix + "auto_chunk_seconds"
    private static let keyRollingBufferEnabled = settingsPrefix + "rolling_buffer_enabled"
    private static let keyHybridUncertaintyRouting = settingsPrefix + "hybrid_uncertainty_routing"
    private static let keyUseBluetoothMic = settingsPrefix + "use_bluetooth_mic"
    private static let keyPersonalDictionary = settingsPrefix + "personal_dictionary"
    private static let keyLocalLlmModel = settingsPrefix + "local_llm_model"
    private static let keyLocalLlmThinkingEnabled = settingsPrefix + "local_llm_thinking_enabled"
    private static let keySmtpHost = settingsPrefix + "smtp_host"
    private static let keySmtpPort = settingsPrefix + "smtp_port"
    private static let keySmtpUsername = settingsPrefix + "smtp_username"
    private static let keySmtpFromEmail = settingsPrefix + "smtp_from_email"
    private static let keySmtpUseTLS = settingsPrefix + "smtp_use_tls"
    private static let keyDefaultEmailTo = settingsPrefix + "default_email_to"

    private static let supportedAsrEngines: Set<String> = ["apple_speech", "apple_dictation", "earlybird", "google_agy"]
    private static let supportedRefinementProviders: Set<String> = ["apple_foundation", "local_llm", "stub"]
    private static let validCarryoverProviders: Set<String> = [
        "stub", "google_agy", "local_llm", "apple_foundation", "manual"
    ]
    private static let splitPrefixRegex = try! NSRegularExpression(
        pattern: #"^split_\d+\s*:\s*"#,
        options: [.caseInsensitive]
    )

    let baseURL: URL
    let audioDir: URL
    let spectrogramDir: URL
    let tmpDir: URL
    let db: RecordingDatabase
    let userDefaults: UserDefaults
    let keychain: KeychainHelper
    let earlybirdModelManager: EarlybirdModelManager
    let localGGUFModelManager: LocalGGUFModelManager

    private let speechService = SpeechService()
    private let stubRefiner = StubRefinementProvider()
    private let appleFoundationRefiner = AppleFoundationRefinementProvider()

    var onRecordingEvent: (([String: Any]) -> Void)?
    var onGlobalEvent: (([String: Any]) -> Void)?

    /// Optional injectable transcription handler for deterministic unit testing.
    var transcribeOverride: ((URL, Int, String) async throws -> [SegmentResultItem])?
    /// Optional injectable local GGUF chunk runner for deterministic unit testing.
    var localGGUFChunkRunnerOverride: ((_ prompt: String, _ chunk: String, _ thinkingEnabled: Bool) async throws -> String)?

    static let sharedLock = NSLock()
    private static var _sharedActive: OpenPlaudCoreService?
    private static var _pendingIntentAction: String?

    private static func withSharedLock<T>(_ body: () throws -> T) rethrows -> T {
        sharedLock.lock()
        defer { sharedLock.unlock() }
        return try body()
    }

    static var sharedActive: OpenPlaudCoreService? {
        get { withSharedLock { _sharedActive } }
        set { withSharedLock { _sharedActive = newValue } }
    }

    static var pendingIntentAction: String? {
        get { withSharedLock { _pendingIntentAction } }
        set { withSharedLock { _pendingIntentAction = newValue } }
    }

    func consumePendingIntentAction() -> String? {
        Self.withSharedLock {
            let action = Self._pendingIntentAction
            Self._pendingIntentAction = nil
            return action
        }
    }

    private struct ActiveRecordingMeta {
        var baseTitle: String
        var engine: String
        var chunkIndex: Int
    }

    private final class RecordingSessionBox {
        private let lock = NSLock()
        private var _currentRecordingId: String
        private var _currentAssetId: String
        private var _pendingAssetIds: [String] = []
        let baseTitle: String
        let engine: String

        private func withLock<T>(_ body: () throws -> T) rethrows -> T {
            lock.lock()
            defer { lock.unlock() }
            return try body()
        }

        init(recordingId: String, assetId: String, baseTitle: String, engine: String) {
            self._currentRecordingId = recordingId
            self._currentAssetId = assetId
            self.baseTitle = baseTitle
            self.engine = engine
        }

        var currentRecordingId: String {
            withLock { _currentRecordingId }
        }

        func enqueueNextAssetId(_ assetId: String) {
            withLock {
                _pendingAssetIds.append(assetId)
            }
        }

        func advance(to newRecordingId: String) -> String {
            withLock {
                let completedAsset = _currentAssetId
                _currentRecordingId = newRecordingId
                if !_pendingAssetIds.isEmpty {
                    _currentAssetId = _pendingAssetIds.removeFirst()
                }
                return completedAsset
            }
        }

        func peekCompletedAssetId() -> String {
            withLock { _currentAssetId }
        }
    }

    private let stateLock = NSLock()
    let rollingBufferService = RollingBufferService()
    private var recorders: [String: AudioRecorderService] = [:]
    private var recorderAssets: [String: String] = [:]
    private var activeRecordingMeta: [String: ActiveRecordingMeta] = [:]
    private var sessionBoxes: [String: RecordingSessionBox] = [:]
    private var liveSessionStops: [String: () async -> Void] = [:]
    private var liveSessionResets: [String: () -> Void] = [:]
    private var lastQueueTask: Task<Void, Never>?
    private var earlybirdEngine: EarlybirdSwiftEngine?

    private func withStateLock<T>(_ body: () throws -> T) rethrows -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return try body()
    }

    init(
        baseURL: URL? = nil,
        userDefaults: UserDefaults = .standard,
        keychain: KeychainHelper = .shared,
        registerAsShared: Bool = false
    ) throws {
        let resolvedBase: URL
        if let baseURL = baseURL {
            resolvedBase = baseURL
        } else {
            guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
                throw OpenPlaudError.ioError("Unable to locate Documents directory.")
            }
            resolvedBase = docs.appendingPathComponent("OpenPlaud", isDirectory: true)
        }

        self.baseURL = resolvedBase
        self.audioDir = resolvedBase.appendingPathComponent("audio", isDirectory: true)
        self.spectrogramDir = resolvedBase.appendingPathComponent("spectrograms", isDirectory: true)
        self.tmpDir = resolvedBase.appendingPathComponent("tmp", isDirectory: true)
        self.userDefaults = userDefaults
        self.keychain = keychain
        self.earlybirdModelManager = EarlybirdModelManager(baseURL: resolvedBase)
        self.localGGUFModelManager = LocalGGUFModelManager(baseURL: resolvedBase)

        let fm = FileManager.default
        do {
            try fm.createDirectory(at: resolvedBase, withIntermediateDirectories: true)
            try fm.createDirectory(at: audioDir, withIntermediateDirectories: true)
            try fm.createDirectory(at: spectrogramDir, withIntermediateDirectories: true)
            try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            AudioRecorderService.applyBackgroundReadableFileProtection(to: resolvedBase)
            AudioRecorderService.applyBackgroundReadableFileProtection(to: audioDir)
            AudioRecorderService.applyBackgroundReadableFileProtection(to: spectrogramDir)
            AudioRecorderService.applyBackgroundReadableFileProtection(to: tmpDir)
        } catch {
            throw OpenPlaudError.ioError("Failed to create OpenPlaud storage directories: \(error.localizedDescription)")
        }

        let dbURL = resolvedBase.appendingPathComponent("openplaud.db")
        self.db = try RecordingDatabase(dbURL: dbURL)

        self.localGGUFModelManager.activeModelIdProvider = { [weak self] in
            self?.localLlmModel
        }
        self.localGGUFModelManager.onModelInstalled = { [weak self] info in
            guard let self = self else { return }
            self.userDefaults.set(info.id, forKey: Self.keyLocalLlmModel)
        }
        self.localGGUFModelManager.onStatusChange = { [weak self] status in
            self?.onGlobalEvent?([
                "type": "local_gguf_progress",
                "status": status.toDictionary()
            ])
        }

        if registerAsShared || baseURL == nil {
            Self.sharedActive = self
        }
    }

    // MARK: - Settings Accessors

    var defaultAsrEngine: String {
        userDefaults.string(forKey: Self.keyDefaultAsrEngine) ?? "apple_speech"
    }

    var defaultRefinementProvider: String {
        userDefaults.string(forKey: Self.keyDefaultRefinementProvider) ?? "apple_foundation"
    }

    var autoDiscardAudio: Bool {
        if userDefaults.object(forKey: Self.keyAutoDiscardAudio) == nil {
            return true
        }
        return userDefaults.bool(forKey: Self.keyAutoDiscardAudio)
    }

    var liveTranscriptionEnabled: Bool {
        if userDefaults.object(forKey: Self.keyLiveTranscriptionEnabled) == nil {
            return true
        }
        return userDefaults.bool(forKey: Self.keyLiveTranscriptionEnabled)
    }

    var autoChunkSeconds: Int {
        if userDefaults.object(forKey: Self.keyAutoChunkSeconds) == nil {
            return 480
        }
        let val = userDefaults.integer(forKey: Self.keyAutoChunkSeconds)
        return val >= 0 ? val : 480
    }

    var rollingBufferEnabled: Bool {
        if userDefaults.object(forKey: Self.keyRollingBufferEnabled) == nil {
            return false
        }
        return userDefaults.bool(forKey: Self.keyRollingBufferEnabled)
    }

    var hybridUncertaintyRouting: Bool {
        if userDefaults.object(forKey: Self.keyHybridUncertaintyRouting) == nil {
            return true
        }
        return userDefaults.bool(forKey: Self.keyHybridUncertaintyRouting)
    }

    var useBluetoothMic: Bool {
        if userDefaults.object(forKey: Self.keyUseBluetoothMic) == nil {
            return false
        }
        return userDefaults.bool(forKey: Self.keyUseBluetoothMic)
    }

    var personalDictionary: String {
        userDefaults.string(forKey: Self.keyPersonalDictionary) ?? ""
    }

    var personalDictionaryTerms: [String] {
        PersonalDictionaryParser.parse(personalDictionary)
    }

    var localLlmModel: String? {
        nonEmpty(userDefaults.string(forKey: Self.keyLocalLlmModel))
    }

    var localLlmThinkingEnabled: Bool {
        if userDefaults.object(forKey: Self.keyLocalLlmThinkingEnabled) == nil {
            return false
        }
        return userDefaults.bool(forKey: Self.keyLocalLlmThinkingEnabled)
    }

    var smtpHost: String? {
        nonEmpty(userDefaults.string(forKey: Self.keySmtpHost))
    }

    var smtpPort: Int {
        if userDefaults.object(forKey: Self.keySmtpPort) == nil {
            return 587
        }
        let val = userDefaults.integer(forKey: Self.keySmtpPort)
        return (1...65535).contains(val) ? val : 587
    }

    var smtpUsername: String? {
        nonEmpty(userDefaults.string(forKey: Self.keySmtpUsername))
    }

    var smtpFromEmail: String? {
        nonEmpty(userDefaults.string(forKey: Self.keySmtpFromEmail))
    }

    var smtpUseTLS: Bool {
        if userDefaults.object(forKey: Self.keySmtpUseTLS) == nil {
            return true
        }
        return userDefaults.bool(forKey: Self.keySmtpUseTLS)
    }

    var defaultEmailTo: String? {
        nonEmpty(userDefaults.string(forKey: Self.keyDefaultEmailTo))
    }

    private func nonEmpty(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }

    private func setNullableString(_ value: Any?, forKey key: String) {
        if value == nil || value is NSNull {
            userDefaults.removeObject(forKey: key)
            return
        }
        if let str = value as? String {
            if let cleaned = nonEmpty(str) {
                userDefaults.set(cleaned, forKey: key)
            } else {
                userDefaults.removeObject(forKey: key)
            }
        }
    }

    // MARK: - Paths & Events

    private func audioURL(for assetId: String) -> URL {
        audioDir.appendingPathComponent("\(assetId).wav")
    }

    private func specURL(for assetId: String) -> URL {
        spectrogramDir.appendingPathComponent("\(assetId).spec")
    }

    private func emitRecordingEvent(recordingId: String, payload: [String: Any]) {
        var enriched = payload
        enriched["recording_id"] = recordingId
        onRecordingEvent?(enriched)
    }

    private func emitGlobalUpdate(recordingId: String, status: String) {
        onGlobalEvent?([
            "type": "recording_updated",
            "recording_id": recordingId,
            "status": status
        ])
    }

    private static func defaultRecordingTitle() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return "Recording \(formatter.string(from: Date()))"
    }

    // MARK: - System, Devices & Settings

    func health() -> [String: Any] {
        [
            "status": "ok",
            "version": OpenPlaudConstants.version
        ]
    }

    func listDevices() -> [[String: Any]] {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        if let inputs = session.availableInputs, !inputs.isEmpty {
            let currentUID = session.currentRoute.inputs.first?.uid
            return inputs.enumerated().map { idx, port in
                let isDefault = (currentUID != nil && port.uid == currentUID) || (currentUID == nil && idx == 0)
                return [
                    "index": idx,
                    "name": port.portName,
                    "max_input_channels": max(1, port.channels?.count ?? 1),
                    "default_samplerate": Double(OpenPlaudConstants.sampleRate),
                    "is_default": isDefault
                ]
            }
        }
        #endif
        return [
            [
                "index": 0,
                "name": "iPhone Microphone",
                "max_input_channels": 1,
                "default_samplerate": Double(OpenPlaudConstants.sampleRate),
                "is_default": true
            ]
        ]
    }

    func getSettings() async -> [String: Any] {
        let speechStatus = await SpeechService.checkAssetStatus(mode: .speechTranscriber)
        let dictationStatus = await SpeechService.checkAssetStatus(mode: .dictationTranscriber)
        let foundationStatus = AppleFoundationRefinementProvider.availabilityStatus()
        let host = smtpHost
        let username = smtpUsername
        let fromEmail = smtpFromEmail
        let resolvedFrom = fromEmail ?? username
        let hasPassword = keychain.hasPassword
        let smtpConfigured = (host != nil) && (resolvedFrom != nil) && (username == nil || hasPassword)

        return [
            "default_asr_engine": defaultAsrEngine,
            "default_refinement_provider": defaultRefinementProvider,
            "default_input_device": NSNull(),
            "agy_model": "",
            "agy_executable": NSNull(),
            "ffmpeg_executable": NSNull(),
            "vad_min_silence_ms": 650,
            "vad_speech_pad_ms": 200,
            "vad_max_segment_ms": 25000,
            "live_transcription_enabled": liveTranscriptionEnabled,
            "auto_discard_audio": autoDiscardAudio,
            "auto_chunk_seconds": autoChunkSeconds,
            "rolling_buffer_enabled": rollingBufferEnabled,
            "hybrid_uncertainty_routing": hybridUncertaintyRouting,
            "use_bluetooth_mic": useBluetoothMic,
            "personal_dictionary": personalDictionary,
            "local_llm_base_url": "",
            "local_llm_model": localLlmModel ?? NSNull(),
            "local_llm_thinking_enabled": localLlmThinkingEnabled,
            "smtp_host": host ?? NSNull(),
            "smtp_port": smtpPort,
            "smtp_username": username ?? NSNull(),
            "smtp_from_email": fromEmail ?? NSNull(),
            "smtp_use_tls": smtpUseTLS,
            "default_email_to": defaultEmailTo ?? NSNull(),
            "smtp_password_configured": hasPassword,
            "smtp_configured": smtpConfigured,
            "polish_prompt_summary": OpenPlaudConstants.polishPromptSummary,
            "apple_speech_status": speechStatus.toDictionary(),
            "apple_dictation_status": dictationStatus.toDictionary(),
            "apple_foundation_status": foundationStatus.toDictionary(),
            "earlybird_status": earlybirdModelManager.status().toDictionary(),
            "local_gguf_status": localGGUFModelManager.status(activeModelId: localLlmModel).toDictionary()
        ]
    }

    func updateSettings(_ updates: [String: Any]) async throws -> [String: Any] {
        if let rawEngine = updates["default_asr_engine"] as? String {
            let trimmed = rawEngine.trimmingCharacters(in: .whitespacesAndNewlines)
            if Self.supportedAsrEngines.contains(trimmed) {
                userDefaults.set(trimmed, forKey: Self.keyDefaultAsrEngine)
            }
        }
        if let rawProvider = updates["default_refinement_provider"] as? String {
            let trimmed = rawProvider.trimmingCharacters(in: .whitespacesAndNewlines)
            if Self.supportedRefinementProviders.contains(trimmed) {
                userDefaults.set(trimmed, forKey: Self.keyDefaultRefinementProvider)
            }
        }
        if let autoDiscard = updates["auto_discard_audio"] as? Bool {
            userDefaults.set(autoDiscard, forKey: Self.keyAutoDiscardAudio)
        }
        if let liveEnabled = updates["live_transcription_enabled"] as? Bool {
            userDefaults.set(liveEnabled, forKey: Self.keyLiveTranscriptionEnabled)
        }
        if let rawChunkSeconds = updates["auto_chunk_seconds"] {
            let parsed: Int?
            if let intVal = rawChunkSeconds as? Int {
                parsed = intVal
            } else if let numVal = rawChunkSeconds as? NSNumber {
                parsed = numVal.intValue
            } else {
                parsed = nil
            }
            if let seconds = parsed {
                guard seconds >= 0 else {
                    throw OpenPlaudError.invalidArgument("auto_chunk_seconds must be >= 0.")
                }
                userDefaults.set(seconds, forKey: Self.keyAutoChunkSeconds)
            }
        }
        var shouldRestartRollingBuffer = false
        if let useBT = updates["use_bluetooth_mic"] as? Bool {
            let previousUseBT = useBluetoothMic
            userDefaults.set(useBT, forKey: Self.keyUseBluetoothMic)
            if useBT != previousUseBT {
                shouldRestartRollingBuffer = true
            }
        }
        if updates.keys.contains("personal_dictionary") {
            let rawDict = updates["personal_dictionary"]
            if rawDict == nil || rawDict is NSNull {
                userDefaults.set("", forKey: Self.keyPersonalDictionary)
            } else if let strDict = rawDict as? String {
                let normalized = PersonalDictionaryParser.serialize(PersonalDictionaryParser.parse(strDict))
                userDefaults.set(normalized, forKey: Self.keyPersonalDictionary)
            }
        }
        let isIdleForRolling = withStateLock { recorders.isEmpty }
        if let rollingEnabled = updates["rolling_buffer_enabled"] as? Bool {
            userDefaults.set(rollingEnabled, forKey: Self.keyRollingBufferEnabled)
            if rollingEnabled && isIdleForRolling {
                if shouldRestartRollingBuffer && rollingBufferService.isArmed {
                    rollingBufferService.stop()
                }
                try? rollingBufferService.start(useBluetoothMic: useBluetoothMic)
            } else if !rollingEnabled {
                rollingBufferService.stop()
            }
        } else if shouldRestartRollingBuffer && rollingBufferEnabled && rollingBufferService.isArmed && isIdleForRolling {
            rollingBufferService.stop()
            try? rollingBufferService.start(useBluetoothMic: useBluetoothMic)
        }
        if let hybridRouting = updates["hybrid_uncertainty_routing"] as? Bool {
            userDefaults.set(hybridRouting, forKey: Self.keyHybridUncertaintyRouting)
        }
        if updates.keys.contains("local_llm_model") {
            setNullableString(updates["local_llm_model"], forKey: Self.keyLocalLlmModel)
        }
        if let thinkingEnabled = updates["local_llm_thinking_enabled"] as? Bool {
            userDefaults.set(thinkingEnabled, forKey: Self.keyLocalLlmThinkingEnabled)
        }
        if updates.keys.contains("smtp_host") {
            setNullableString(updates["smtp_host"], forKey: Self.keySmtpHost)
        }
        if let rawPort = updates["smtp_port"] {
            if let intPort = rawPort as? Int {
                guard (1...65535).contains(intPort) else {
                    throw OpenPlaudError.invalidArgument("smtp_port must be between 1 and 65535.")
                }
                userDefaults.set(intPort, forKey: Self.keySmtpPort)
            } else if let numPort = rawPort as? NSNumber {
                let intPort = numPort.intValue
                guard (1...65535).contains(intPort) else {
                    throw OpenPlaudError.invalidArgument("smtp_port must be between 1 and 65535.")
                }
                userDefaults.set(intPort, forKey: Self.keySmtpPort)
            }
        }
        if updates.keys.contains("smtp_username") {
            setNullableString(updates["smtp_username"], forKey: Self.keySmtpUsername)
        }
        if updates.keys.contains("smtp_from_email") {
            setNullableString(updates["smtp_from_email"], forKey: Self.keySmtpFromEmail)
        }
        if let useTLS = updates["smtp_use_tls"] as? Bool {
            userDefaults.set(useTLS, forKey: Self.keySmtpUseTLS)
        }
        if updates.keys.contains("default_email_to") {
            setNullableString(updates["default_email_to"], forKey: Self.keyDefaultEmailTo)
        }
        if updates.keys.contains("smtp_password") {
            let rawPassword = updates["smtp_password"]
            if rawPassword == nil || rawPassword is NSNull {
                try keychain.deletePassword()
            } else if let strPassword = rawPassword as? String {
                if strPassword.isEmpty {
                    try keychain.deletePassword()
                } else {
                    try keychain.setPassword(strPassword)
                }
            }
        }
        return await getSettings()
    }

    func getGoogleAuthStatus() -> [String: Any] {
        [
            "available": false,
            "authenticated": false,
            "executable": NSNull(),
            "model": "",
            "model_available": false,
            "quota_summary": "Google Antigravity CLI is not available on iOS."
        ]
    }

    func listGoogleModels() -> [String: Any] {
        [
            "available": false,
            "models": [[String: Any]](),
            "default_model": "",
            "error": "Google Antigravity CLI is not available on iOS."
        ]
    }

    func listOllamaModels() -> [String: Any] {
        [
            "running": false,
            "source": "none",
            "base_url": "",
            "models": [[String: Any]](),
            "error": "Ollama local server is not available on iOS."
        ]
    }

    func getRefinementPrompt() -> [String: Any] {
        [
            "prompt_version": OpenPlaudConstants.promptVersion,
            "prompt_summary": OpenPlaudConstants.polishPromptSummary
        ]
    }

    func downloadSpeechModel(engine: String? = nil) async throws -> AppleSpeechStatus {
        let mode: SpeechService.AppleSpeechMode = (engine == "apple_dictation")
            ? .dictationTranscriber
            : .speechTranscriber
        return try await SpeechService.ensureAssetsInstalled(mode: mode)
    }

    func downloadEarlybirdModel() async throws -> EarlybirdModelStatus {
        let status = try await earlybirdModelManager.downloadModel()
        withStateLock {
            earlybirdEngine = nil
        }
        return status
    }

    func deleteEarlybirdModel() throws -> EarlybirdModelStatus {
        withStateLock {
            earlybirdEngine = nil
        }
        try earlybirdModelManager.deleteModel()
        return earlybirdModelManager.status()
    }

    func downloadLocalLlmModel(source: String? = nil, resume: Bool = false) async throws -> LocalGGUFStatus {
        try await localGGUFModelManager.startDownload(source: source, resume: resume)
    }

    func cancelLocalLlmDownload() -> LocalGGUFStatus {
        localGGUFModelManager.cancelDownload()
    }

    func importLocalLlmFile(url: URL) throws -> LocalGGUFStatus {
        let info = try localGGUFModelManager.importLocalFile(from: url)
        userDefaults.set(info.id, forKey: Self.keyLocalLlmModel)
        return localGGUFModelManager.status(activeModelId: info.id)
    }

    func deleteLocalLlmModel(id: String) throws -> LocalGGUFStatus {
        let updated = try localGGUFModelManager.deleteModel(id: id, currentActiveModelId: localLlmModel)
        if let nextActive = updated.activeModelId {
            userDefaults.set(nextActive, forKey: Self.keyLocalLlmModel)
        } else {
            userDefaults.removeObject(forKey: Self.keyLocalLlmModel)
        }
        return updated
    }

    private func resolveAsrEngine(_ raw: String?) throws -> String {
        let requested = nonEmpty(raw) ?? defaultAsrEngine
        if requested == "google_agy" {
            return "apple_speech"
        }
        guard requested == "apple_speech" || requested == "apple_dictation" || requested == "earlybird" else {
            throw OpenPlaudError.invalidArgument("Unsupported ASR engine on iOS: \(requested)")
        }
        return requested
    }

    private func getOrLoadEarlybirdEngine() throws -> EarlybirdSwiftEngine {
        guard earlybirdModelManager.status().installed else {
            throw OpenPlaudError.speechError(
                "Earlybird-29M model is not installed. Download it in Settings before transcribing."
            )
        }
        if let cached = withStateLock({ earlybirdEngine }) {
            return cached
        }
        let loaded = try EarlybirdSwiftEngine(modelDir: earlybirdModelManager.modelDir)
        withStateLock {
            earlybirdEngine = loaded
        }
        return loaded
    }

    // MARK: - Recordings CRUD

    func listRecordings(query: String? = nil, includeArchived: Bool = false) throws -> [RecordingSummaryRecord] {
        try db.listRecordings(query: query, includeArchived: includeArchived)
    }

    func getRecordingDetail(id: String) throws -> RecordingDetailRecord {
        guard let detail = try db.getRecordingDetail(id: id) else {
            throw OpenPlaudError.notFound("Recording not found: \(id)")
        }
        return detail
    }

    func updateRecording(
        id: String,
        title: String? = nil,
        archived: Bool? = nil,
        updateActiveRevision: Bool = false,
        activeRevisionId: String? = nil
    ) throws -> RecordingDetailRecord {
        _ = try getRecordingDetail(id: id)
        return try db.updateRecordingMetadata(
            id: id,
            title: title,
            archived: archived,
            updateActiveRevision: updateActiveRevision,
            activeRevisionId: activeRevisionId
        )
    }

    func deleteRecording(id: String) async throws {
        let (activeRecorder, stopLive): (AudioRecorderService?, (() async -> Void)?) = withStateLock {
            let activeRecorder = recorders.removeValue(forKey: id)
            recorderAssets.removeValue(forKey: id)
            activeRecordingMeta.removeValue(forKey: id)
            sessionBoxes.removeValue(forKey: id)
            let stopLive = liveSessionStops.removeValue(forKey: id)
            liveSessionResets.removeValue(forKey: id)
            return (activeRecorder, stopLive)
        }

        if let recorder = activeRecorder {
            _ = try? recorder.stop()
        }
        if let stopLive = stopLive {
            await stopLive()
        }

        let result = try db.deleteRecordingAndPruneOrphanAssets(id: id)
        guard result.deleted else {
            throw OpenPlaudError.notFound("Recording not found: \(id)")
        }

        let fm = FileManager.default
        for asset in result.orphanedAssets {
            let trimmedPath = asset.filePath.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedPath.isEmpty {
                try? fm.removeItem(atPath: trimmedPath)
            }
            let legacySpec = specURL(for: asset.id)
            try? fm.removeItem(at: legacySpec)
        }
        for specPath in result.orphanSpecPaths {
            let trimmedSpec = specPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedSpec.isEmpty {
                try? fm.removeItem(atPath: trimmedSpec)
            }
        }

        emitGlobalUpdate(recordingId: id, status: "deleted")
    }

    // MARK: - Audio Discard & Refresh

    @discardableResult
    func discardAudioForRecording(id: String) throws -> Bool {
        let result = try db.discardRecordingAudioAtomic(recordingId: id)
        let fm = FileManager.default
        for rawPath in result.unlinkedPaths {
            let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                try? fm.removeItem(atPath: trimmed)
            }
        }
        return result.discarded
    }

    func refreshRecordingStates() throws -> [String: Any] {
        var discardedCount = 0
        if autoDiscardAudio {
            let candidateIds = try db.listReadyRecordingIdsWithAudio()
            for rid in candidateIds {
                if try discardAudioForRecording(id: rid) {
                    discardedCount += 1
                    emitGlobalUpdate(recordingId: rid, status: "ready")
                }
            }
        }
        let remainingWithAudio = try db.listReadyRecordingIdsWithAudio().count
        let summaries = try listRecordings(query: nil, includeArchived: false)
        return [
            "auto_discard_audio": autoDiscardAudio,
            "discarded_count": discardedCount,
            "remaining_with_audio": remainingWithAudio,
            "recordings": summaries.map { $0.toDictionary() }
        ]
    }

    // MARK: - Background Task Helpers

    #if canImport(UIKit) && os(iOS)
    private func beginBackgroundTaskIfSupported(name: String) -> UIBackgroundTaskIdentifier {
        var taskId: UIBackgroundTaskIdentifier = .invalid
        taskId = UIApplication.shared.beginBackgroundTask(withName: name) {
            if taskId != .invalid {
                UIApplication.shared.endBackgroundTask(taskId)
                taskId = .invalid
            }
        }
        return taskId
    }

    private func endBackgroundTaskIfSupported(_ taskId: UIBackgroundTaskIdentifier) {
        guard taskId != .invalid else { return }
        UIApplication.shared.endBackgroundTask(taskId)
    }
    #endif

    // MARK: - Recording & Import

    func startRecording(title: String? = nil, engine: String? = nil) async throws -> RecordingDetailRecord {
        let chosenEngine = try resolveAsrEngine(engine)

        // Disarm the rolling RAM buffer first so microphone input is free for active recording.
        if rollingBufferService.isArmed {
            rollingBufferService.stop()
        }

        let permissions = await SpeechService.requestSpeechAndMicAuthorization()
        guard permissions.mic else {
            throw OpenPlaudError.ioError("Microphone permission is required to record audio.")
        }

        let recTitle = nonEmpty(title) ?? Self.defaultRecordingTitle()
        let summary = try db.createRecording(
            title: recTitle,
            transcriptionEngine: chosenEngine,
            status: "recording"
        )
        let recId = summary.id
        let assetId = newOpenPlaudID()
        let wavURL = audioURL(for: assetId)
        let maxChunkMs: Int? = autoChunkSeconds > 0 ? autoChunkSeconds * 1000 : nil
        let box = RecordingSessionBox(
            recordingId: recId,
            assetId: assetId,
            baseTitle: recTitle,
            engine: chosenEngine
        )

        let recorder = AudioRecorderService(
            outputURL: wavURL,
            levelCallback: { [weak self, weak box] rms, peak, elapsedMs in
                guard let self = self, let targetId = box?.currentRecordingId else { return }
                self.emitRecordingEvent(
                    recordingId: targetId,
                    payload: [
                        "type": "level",
                        "rms": rms,
                        "peak": peak,
                        "elapsed_ms": elapsedMs
                    ]
                )
            },
            pcmCallback: nil,
            maxChunkDurationMs: maxChunkMs,
            nextChunkURLProvider: { [weak self, weak box] in
                let nextAssetId = newOpenPlaudID()
                box?.enqueueNextAssetId(nextAssetId)
                guard let self = self else {
                    return FileManager.default.temporaryDirectory.appendingPathComponent("\(nextAssetId).wav")
                }
                return self.audioURL(for: nextAssetId)
            },
            onChunkCompleted: { [weak self, weak box] completedWav, chunkIndex in
                guard let self = self, let box = box else { return }
                let oldRecId = box.currentRecordingId
                let completedAssetId = box.peekCompletedAssetId()
                if let nextRecId = self.handleCompletedChunk(
                    oldRecordingId: oldRecId,
                    completedAssetId: completedAssetId,
                    wavInfo: completedWav,
                    chunkIndex: chunkIndex,
                    baseTitle: box.baseTitle,
                    engine: box.engine,
                    runSync: false
                ) {
                    _ = box.advance(to: nextRecId)
                }
            },
            onForegroundSync: { [weak self] elapsedMs, isPaused, chunkIndex in
                self?.handleForegroundSync(
                    elapsedMs: elapsedMs,
                    isPaused: isPaused,
                    chunkIndex: chunkIndex
                )
            },
            onWriteError: { [weak self, weak box] message in
                guard let self = self, let targetId = box?.currentRecordingId else { return }
                self.emitRecordingEvent(
                    recordingId: targetId,
                    payload: [
                        "type": "write_error",
                        "error": message
                    ]
                )
            },
            useBluetoothMic: useBluetoothMic
        )

        do {
            // Configure AVAudioSession and start AVAudioEngine FIRST.
            try recorder.start()
        } catch {
            try? db.updateRecordingStatus(id: recId, status: "error", errorMessage: error.localizedDescription)
            emitRecordingEvent(recordingId: recId, payload: ["type": "error", "error": error.localizedDescription])
            emitGlobalUpdate(recordingId: recId, status: "error")
            throw error
        }

        // Attach LiveSpeechSession AFTER AVAudioSession is active and engine is running.
        var stopLiveClosure: (() async -> Void)?
        var resetLiveClosure: (() -> Void)?
        if liveTranscriptionEnabled && permissions.speech {
            if #available(iOS 26.0, *) {
                let liveMode: SpeechService.AppleSpeechMode = (chosenEngine == "apple_dictation")
                    ? .dictationTranscriber
                    : .speechTranscriber
                let session = LiveSpeechSession(
                    mode: liveMode,
                    customTerms: personalDictionaryTerms
                ) { [weak self, weak box] event in
                    guard let self = self, let targetId = box?.currentRecordingId else { return }
                    self.emitRecordingEvent(recordingId: targetId, payload: event)
                }
                do {
                    try await session.start()
                    recorder.setPCMCallback { buffer in
                        session.pushBuffer(buffer)
                    }
                    stopLiveClosure = {
                        await session.stop()
                    }
                    resetLiveClosure = {
                        session.resetCommittedLines()
                    }
                } catch {
                    recorder.setPCMCallback(nil)
                    stopLiveClosure = nil
                    resetLiveClosure = nil
                }
            }
        }

        withStateLock {
            recorders[recId] = recorder
            recorderAssets[recId] = assetId
            activeRecordingMeta[recId] = ActiveRecordingMeta(
                baseTitle: recTitle,
                engine: chosenEngine,
                chunkIndex: 1
            )
            sessionBoxes[recId] = box
            if let stopLive = stopLiveClosure {
                liveSessionStops[recId] = stopLive
            }
            if let resetLive = resetLiveClosure {
                liveSessionResets[recId] = resetLive
            }
        }

        emitGlobalUpdate(recordingId: recId, status: "recording")
        return try getRecordingDetail(id: recId)
    }

    func pauseRecording(id: String) throws -> [String: Any] {
        let recorder = withStateLock { recorders[id] }
        guard let activeRecorder = recorder else {
            throw OpenPlaudError.invalidArgument("Recording is not actively recording: \(id)")
        }
        activeRecorder.pause()
        let state = activeRecorder.currentState()
        emitRecordingEvent(
            recordingId: id,
            payload: [
                "type": "pause_state",
                "is_paused": state.isPaused,
                "elapsed_ms": state.elapsedMs,
                "part_index": state.chunkIndex
            ]
        )
        emitGlobalUpdate(recordingId: id, status: "paused")
        return [
            "recording_id": id,
            "is_paused": state.isPaused,
            "elapsed_ms": state.elapsedMs,
            "part_index": state.chunkIndex
        ]
    }

    func resumeRecording(id: String) throws -> [String: Any] {
        let recorder = withStateLock { recorders[id] }
        guard let activeRecorder = recorder else {
            throw OpenPlaudError.invalidArgument("Recording is not actively recording: \(id)")
        }
        activeRecorder.resume()
        let state = activeRecorder.currentState()
        emitRecordingEvent(
            recordingId: id,
            payload: [
                "type": "pause_state",
                "is_paused": state.isPaused,
                "elapsed_ms": state.elapsedMs,
                "part_index": state.chunkIndex
            ]
        )
        emitGlobalUpdate(recordingId: id, status: "recording")
        return [
            "recording_id": id,
            "is_paused": state.isPaused,
            "elapsed_ms": state.elapsedMs,
            "part_index": state.chunkIndex
        ]
    }

    func getActiveRecordingState() -> [String: Any] {
        let activeEntry = withStateLock { recorders.first }
        if let (recId, recorder) = activeEntry {
            let state = recorder.currentState()
            return [
                "recording_id": recId,
                "is_paused": state.isPaused,
                "elapsed_ms": state.elapsedMs,
                "part_index": state.chunkIndex,
                "rolling_buffer_armed": rollingBufferService.isArmed,
                "rolling_buffer_ms": rollingBufferService.bufferedDurationMs
            ]
        }
        return [
            "recording_id": NSNull(),
            "is_paused": false,
            "elapsed_ms": 0,
            "part_index": 0,
            "rolling_buffer_armed": rollingBufferService.isArmed,
            "rolling_buffer_ms": rollingBufferService.bufferedDurationMs
        ]
    }

    func handleForegroundSync(elapsedMs: Int, isPaused: Bool, chunkIndex: Int) {
        guard let recId = withStateLock({ recorders.keys.first }) else {
            return
        }
        emitRecordingEvent(
            recordingId: recId,
            payload: [
                "type": "state_sync",
                "elapsed_ms": elapsedMs,
                "is_paused": isPaused,
                "part_index": chunkIndex
            ]
        )
    }

    func toggleRecordingFromIntent() async {
        let activeId = withStateLock { recorders.keys.first }
        if let recId = activeId {
            _ = try? await stopRecording(id: recId, runSync: false)
            emitGlobalUpdate(recordingId: recId, status: "intent_toggled")
        } else {
            if let started = try? await startRecording(title: nil, engine: defaultAsrEngine) {
                emitGlobalUpdate(recordingId: started.id, status: "intent_toggled")
            }
        }
    }

    @discardableResult
    private func handleCompletedChunk(
        oldRecordingId: String,
        completedAssetId: String,
        wavInfo: WavInfo,
        chunkIndex: Int,
        baseTitle: String,
        engine: String,
        runSync: Bool
    ) -> String? {
        #if canImport(UIKit) && os(iOS)
        let bgTaskId = beginBackgroundTaskIfSupported(name: "OpenPlaudChunkRollover")
        defer { endBackgroundTaskIfSupported(bgTaskId) }
        #endif

        do {
            let outcome = try finalizeCompletedChunkSync(
                oldRecordingId: oldRecordingId,
                completedAssetId: completedAssetId,
                wavInfo: wavInfo,
                chunkIndex: chunkIndex,
                baseTitle: baseTitle,
                engine: engine
            )
            if runSync {
                let semaphore = DispatchSemaphore(value: 0)
                Task.detached { [weak self] in
                    defer { semaphore.signal() }
                    await self?.runTranscription(
                        recordingId: oldRecordingId,
                        asset: outcome.asset,
                        engineName: engine
                    )
                }
                semaphore.wait()
            } else {
                Task { [weak self] in
                    await self?.launchTranscription(
                        recordingId: oldRecordingId,
                        asset: outcome.asset,
                        engineName: engine,
                        runSync: false
                    )
                }
            }
            return outcome.nextRecordingId
        } catch {
            try? db.updateRecordingStatus(
                id: oldRecordingId,
                status: "error",
                errorMessage: error.localizedDescription
            )
            emitRecordingEvent(
                recordingId: oldRecordingId,
                payload: ["type": "error", "error": error.localizedDescription]
            )
            emitGlobalUpdate(recordingId: oldRecordingId, status: "error")
            return nil
        }
    }

    private func finalizeCompletedChunkSync(
        oldRecordingId: String,
        completedAssetId: String,
        wavInfo: WavInfo,
        chunkIndex: Int,
        baseTitle: String,
        engine: String
    ) throws -> (asset: AudioAssetRecord, nextRecordingId: String) {
        let resolvedAssetId = nonEmpty(completedAssetId)
            ?? URL(fileURLWithPath: wavInfo.filePath).deletingPathExtension().lastPathComponent
        let asset = try db.createAudioAsset(
            id: resolvedAssetId,
            filePath: wavInfo.filePath,
            durationMs: wavInfo.durationMs,
            sha256: wavInfo.sha256,
            sampleRate: wavInfo.sampleRate,
            channels: wavInfo.channels,
            audioDiscarded: false
        )

        let outSpec = specURL(for: asset.id)
        _ = try SpectrogramDSP.computeSpectrogram(
            wavURL: URL(fileURLWithPath: asset.filePath),
            outSpecURL: outSpec
        )
        try db.setRecordingSpectrogramPath(recordingId: oldRecordingId, specPath: outSpec.path)

        let partTitle = "\(baseTitle) (Part \(chunkIndex))"
        _ = try db.updateRecordingMetadata(id: oldRecordingId, title: partTitle)
        try db.updateRecordingStatus(
            id: oldRecordingId,
            status: "transcribing",
            errorMessage: nil,
            totalDurationMs: asset.durationMs,
            activeAudioAssetId: .some(asset.id)
        )

        let nextTitle = "\(baseTitle) (Part \(chunkIndex + 1))"
        let nextSummary = try db.createRecording(
            title: nextTitle,
            transcriptionEngine: engine,
            status: "recording"
        )
        let nextId = nextSummary.id

        let resetLiveClosure: (() -> Void)? = withStateLock {
            if let rec = recorders.removeValue(forKey: oldRecordingId) {
                recorders[nextId] = rec
            }
            recorderAssets.removeValue(forKey: oldRecordingId)
            if let stopLive = liveSessionStops.removeValue(forKey: oldRecordingId) {
                liveSessionStops[nextId] = stopLive
            }
            let resetLive = liveSessionResets.removeValue(forKey: oldRecordingId)
            if let resetLive = resetLive {
                liveSessionResets[nextId] = resetLive
            }
            activeRecordingMeta.removeValue(forKey: oldRecordingId)
            activeRecordingMeta[nextId] = ActiveRecordingMeta(
                baseTitle: baseTitle,
                engine: engine,
                chunkIndex: chunkIndex + 1
            )
            if let box = sessionBoxes.removeValue(forKey: oldRecordingId) {
                sessionBoxes[nextId] = box
            }
            return resetLive
        }
        resetLiveClosure?()

        emitRecordingEvent(
            recordingId: oldRecordingId,
            payload: [
                "type": "chunk_rolled",
                "completed_recording_id": oldRecordingId,
                "new_recording_id": nextId,
                "part_index": chunkIndex + 1
            ]
        )
        emitGlobalUpdate(recordingId: oldRecordingId, status: "transcribing")
        emitGlobalUpdate(recordingId: nextId, status: "recording")

        return (asset, nextId)
    }

    func simulateChunkRolloverForTest(
        recordingId: String,
        completedWav: WavInfo,
        chunkIndex: Int,
        runSync: Bool = false
    ) throws -> (completed: RecordingDetailRecord, next: RecordingDetailRecord) {
        let detail = try getRecordingDetail(id: recordingId)
        let meta = withStateLock { activeRecordingMeta[recordingId] }
        let baseTitle = meta?.baseTitle ?? detail.title
        let engine = meta?.engine ?? detail.transcriptionEngine
        let completedAssetId = withStateLock { recorderAssets[recordingId] }
            ?? URL(fileURLWithPath: completedWav.filePath).deletingPathExtension().lastPathComponent

        let outcome = try finalizeCompletedChunkSync(
            oldRecordingId: recordingId,
            completedAssetId: completedAssetId,
            wavInfo: completedWav,
            chunkIndex: chunkIndex,
            baseTitle: baseTitle,
            engine: engine
        )

        if runSync {
            let semaphore = DispatchSemaphore(value: 0)
            Task.detached { [weak self] in
                defer { semaphore.signal() }
                await self?.runTranscription(
                    recordingId: recordingId,
                    asset: outcome.asset,
                    engineName: engine
                )
            }
            semaphore.wait()
        } else {
            Task { [weak self] in
                await self?.launchTranscription(
                    recordingId: recordingId,
                    asset: outcome.asset,
                    engineName: engine,
                    runSync: false
                )
            }
        }

        let completedDetail = try getRecordingDetail(id: recordingId)
        let nextDetail = try getRecordingDetail(id: outcome.nextRecordingId)
        return (completed: completedDetail, next: nextDetail)
    }

    func commitRollingBuffer(
        title: String? = nil,
        engine: String? = nil,
        runSync: Bool = false
    ) async throws -> RecordingDetailRecord {
        guard rollingBufferService.ringBuffer.bufferedSampleCount > 0 else {
            throw OpenPlaudError.invalidArgument("Rolling buffer is empty.")
        }

        let chosenEngine = try resolveAsrEngine(engine)

        let recTitle = nonEmpty(title) ?? "Rolling Buffer \(Self.defaultRecordingTitle())"
        let summary = try db.createRecording(
            title: recTitle,
            transcriptionEngine: chosenEngine,
            status: "transcribing"
        )
        let recId = summary.id
        let assetId = newOpenPlaudID()
        let destWavURL = audioURL(for: assetId)

        let asset: AudioAssetRecord
        do {
            let wavInfo = try rollingBufferService.commitToWav(destURL: destWavURL, clearAfterCommit: true)
            asset = try db.createAudioAsset(
                id: assetId,
                filePath: wavInfo.filePath,
                durationMs: wavInfo.durationMs,
                sha256: wavInfo.sha256,
                sampleRate: wavInfo.sampleRate,
                channels: wavInfo.channels,
                audioDiscarded: false
            )
            let outSpec = specURL(for: asset.id)
            _ = try SpectrogramDSP.computeSpectrogram(wavURL: destWavURL, outSpecURL: outSpec)
            try db.setRecordingSpectrogramPath(recordingId: recId, specPath: outSpec.path)
            try db.updateRecordingStatus(
                id: recId,
                status: "transcribing",
                errorMessage: nil,
                totalDurationMs: asset.durationMs,
                activeAudioAssetId: .some(asset.id)
            )
        } catch {
            try? db.updateRecordingStatus(id: recId, status: "error", errorMessage: error.localizedDescription)
            emitRecordingEvent(recordingId: recId, payload: ["type": "error", "error": error.localizedDescription])
            emitGlobalUpdate(recordingId: recId, status: "error")
            throw error
        }

        emitGlobalUpdate(recordingId: recId, status: "transcribing")
        await launchTranscription(
            recordingId: recId,
            asset: asset,
            engineName: chosenEngine,
            runSync: runSync
        )

        let isIdle = withStateLock { recorders.isEmpty }
        if rollingBufferEnabled && isIdle && !rollingBufferService.isArmed {
            try? rollingBufferService.start(useBluetoothMic: useBluetoothMic)
        }

        return try getRecordingDetail(id: recId)
    }

    func stopRecording(id: String, runSync: Bool = false) async throws -> RecordingDetailRecord {
        #if canImport(UIKit) && os(iOS)
        let bgTaskId = beginBackgroundTaskIfSupported(name: "OpenPlaudStopRecording")
        defer { endBackgroundTaskIfSupported(bgTaskId) }
        #endif

        let detail = try getRecordingDetail(id: id)

        let (activeRecorder, savedAssetId, stopLive, isNowIdle): (AudioRecorderService?, String?, (() async -> Void)?, Bool) = withStateLock {
            let activeRecorder = recorders.removeValue(forKey: id)
            let savedAssetId = recorderAssets.removeValue(forKey: id)
            activeRecordingMeta.removeValue(forKey: id)
            sessionBoxes.removeValue(forKey: id)
            let stopLive = liveSessionStops.removeValue(forKey: id)
            liveSessionResets.removeValue(forKey: id)
            return (activeRecorder, savedAssetId, stopLive, recorders.isEmpty)
        }

        guard let recorder = activeRecorder else {
            if let stopLive = stopLive {
                await stopLive()
            }
            throw OpenPlaudError.invalidArgument("Recording is not actively recording: \(id)")
        }

        let wavInfo = try recorder.stop()
        if let stopLive = stopLive {
            await stopLive()
        }

        let resolvedAssetId = savedAssetId ?? URL(fileURLWithPath: wavInfo.filePath).deletingPathExtension().lastPathComponent
        let asset = try db.createAudioAsset(
            id: resolvedAssetId,
            filePath: wavInfo.filePath,
            durationMs: wavInfo.durationMs,
            sha256: wavInfo.sha256,
            sampleRate: wavInfo.sampleRate,
            channels: wavInfo.channels,
            audioDiscarded: false
        )

        let outSpec = specURL(for: asset.id)
        _ = try SpectrogramDSP.computeSpectrogram(
            wavURL: URL(fileURLWithPath: asset.filePath),
            outSpecURL: outSpec
        )
        try db.setRecordingSpectrogramPath(recordingId: id, specPath: outSpec.path)
        try db.updateRecordingStatus(
            id: id,
            status: "transcribing",
            errorMessage: nil,
            totalDurationMs: asset.durationMs,
            activeAudioAssetId: .some(asset.id)
        )
        emitGlobalUpdate(recordingId: id, status: "transcribing")

        await launchTranscription(
            recordingId: id,
            asset: asset,
            engineName: detail.transcriptionEngine,
            runSync: runSync
        )

        if isNowIdle && rollingBufferEnabled && !rollingBufferService.isArmed {
            try? rollingBufferService.start(useBluetoothMic: useBluetoothMic)
        }

        return try getRecordingDetail(id: id)
    }

    func importRecording(
        filename: String,
        data: Data,
        title: String? = nil,
        engine: String? = nil,
        runSync: Bool = false
    ) async throws -> RecordingDetailRecord {
        guard !data.isEmpty else {
            throw OpenPlaudError.invalidArgument("Imported audio file is empty.")
        }

        let chosenEngine = try resolveAsrEngine(engine)

        let safeBaseName = URL(fileURLWithPath: filename).lastPathComponent
        let stem = URL(fileURLWithPath: safeBaseName).deletingPathExtension().lastPathComponent
        let ext = URL(fileURLWithPath: safeBaseName).pathExtension
        let recTitle = nonEmpty(title) ?? nonEmpty(stem) ?? "Imported Recording"

        let summary = try db.createRecording(
            title: recTitle,
            transcriptionEngine: chosenEngine,
            status: "transcribing"
        )
        let recId = summary.id
        let assetId = newOpenPlaudID()
        let tempName = ext.isEmpty ? "\(assetId).tmp" : "\(assetId).\(ext)"
        let tempURL = tmpDir.appendingPathComponent(tempName)
        let destWavURL = audioURL(for: assetId)

        let asset: AudioAssetRecord
        do {
            try data.write(to: tempURL, options: .atomic)
            defer { try? FileManager.default.removeItem(at: tempURL) }

            let wavInfo = try AudioRecorderService.importAudioToCanonicalWav(
                sourceURL: tempURL,
                destURL: destWavURL
            )
            asset = try db.createAudioAsset(
                id: assetId,
                filePath: wavInfo.filePath,
                durationMs: wavInfo.durationMs,
                sha256: wavInfo.sha256,
                sampleRate: wavInfo.sampleRate,
                channels: wavInfo.channels,
                audioDiscarded: false
            )
            let outSpec = specURL(for: asset.id)
            _ = try SpectrogramDSP.computeSpectrogram(wavURL: destWavURL, outSpecURL: outSpec)
            try db.setRecordingSpectrogramPath(recordingId: recId, specPath: outSpec.path)
            try db.updateRecordingStatus(
                id: recId,
                status: "transcribing",
                errorMessage: nil,
                totalDurationMs: asset.durationMs,
                activeAudioAssetId: .some(asset.id)
            )
        } catch {
            try? db.updateRecordingStatus(id: recId, status: "error", errorMessage: error.localizedDescription)
            emitRecordingEvent(recordingId: recId, payload: ["type": "error", "error": error.localizedDescription])
            emitGlobalUpdate(recordingId: recId, status: "error")
            throw error
        }

        emitGlobalUpdate(recordingId: recId, status: "transcribing")
        await launchTranscription(
            recordingId: recId,
            asset: asset,
            engineName: chosenEngine,
            runSync: runSync
        )
        return try getRecordingDetail(id: recId)
    }

    func retranscribeRecording(
        id: String,
        engine: String? = nil,
        runSync: Bool = false
    ) async throws -> RecordingDetailRecord {
        let detail = try getRecordingDetail(id: id)
        guard detail.hasAudio, let asset = detail.audioAsset else {
            throw OpenPlaudError.invalidArgument(
                "Audio has been discarded for this recording and cannot be re-transcribed."
            )
        }

        let chosenEngine = try resolveAsrEngine(nonEmpty(engine) ?? detail.transcriptionEngine)

        try db.updateRecordingStatus(id: id, status: "transcribing", errorMessage: nil)
        emitGlobalUpdate(recordingId: id, status: "transcribing")
        await launchTranscription(
            recordingId: id,
            asset: asset,
            engineName: chosenEngine,
            runSync: runSync
        )
        return try getRecordingDetail(id: id)
    }

    // MARK: - Bounded Serial Transcription Queue

    private func launchTranscription(
        recordingId: String,
        asset: AudioAssetRecord,
        engineName: String,
        runSync: Bool
    ) async {
        if runSync {
            await runTranscription(recordingId: recordingId, asset: asset, engineName: engineName)
            return
        }

        withStateLock {
            let previousTask = lastQueueTask
            let newTask = Task { [weak self] in
                if let previousTask = previousTask {
                    await previousTask.value
                }
                guard let self = self else { return }
                await self.runTranscription(recordingId: recordingId, asset: asset, engineName: engineName)
            }
            lastQueueTask = newTask
        }
    }

    func runTranscription(
        recordingId: String,
        asset: AudioAssetRecord,
        engineName: String
    ) async {
        do {
            emitRecordingEvent(
                recordingId: recordingId,
                payload: [
                    "type": "status",
                    "status": "transcribing",
                    "segments_total": 0
                ]
            )
            emitGlobalUpdate(recordingId: recordingId, status: "transcribing")

            let wavURL = URL(fileURLWithPath: asset.filePath)
            let resultSegments: [SegmentResultItem]
            if let override = transcribeOverride {
                resultSegments = try await override(wavURL, asset.durationMs, engineName)
            } else if engineName == "earlybird" {
                let engine = try getOrLoadEarlybirdEngine()
                let primarySegments = try engine.transcribeFile(
                    wavURL: wavURL,
                    durationMs: asset.durationMs
                ) { [weak self] index, total, seg in
                    self?.emitRecordingEvent(
                        recordingId: recordingId,
                        payload: [
                            "type": "segment",
                            "index": index,
                            "total": total,
                            "text": seg.text,
                            "start_ms": seg.startMs,
                            "end_ms": seg.endMs
                        ]
                    )
                }
                if hybridUncertaintyRouting {
                    resultSegments = await HybridASRCoordinator.reconcileWithAppleSpeech(
                        segments: primarySegments,
                        wavURL: wavURL,
                        tmpDir: tmpDir,
                        speechService: speechService,
                        customTerms: personalDictionaryTerms
                    )
                } else {
                    resultSegments = primarySegments
                }
            } else {
                let speechMode: SpeechService.AppleSpeechMode = (engineName == "apple_dictation")
                    ? .dictationTranscriber
                    : .speechTranscriber
                resultSegments = try await speechService.transcribeFile(
                    wavURL: wavURL,
                    durationMs: asset.durationMs,
                    mode: speechMode,
                    customTerms: personalDictionaryTerms
                ) { [weak self] index, total, seg in
                    self?.emitRecordingEvent(
                        recordingId: recordingId,
                        payload: [
                            "type": "segment",
                            "index": index,
                            "total": total,
                            "text": seg.text,
                            "start_ms": seg.startMs,
                            "end_ms": seg.endMs
                        ]
                    )
                }
            }

            let clipId = newOpenPlaudID()
            let clips = [
                RecordingClipRecord(
                    id: clipId,
                    recordingId: recordingId,
                    orderIndex: 0,
                    sourceAssetId: asset.id,
                    sourceStartMs: 0,
                    sourceEndMs: asset.durationMs,
                    timelineStartMs: 0,
                    timelineEndMs: asset.durationMs,
                    sourceRecordingId: nil
                )
            ]

            let segments: [TranscriptSegmentRecord] = resultSegments.enumerated().map { segIdx, seg in
                let segId = newOpenPlaudID()
                let words = seg.words.enumerated().map { wIdx, w in
                    TranscriptWordRecord(
                        id: newOpenPlaudID(),
                        segmentId: segId,
                        recordingId: recordingId,
                        orderIndex: wIdx,
                        word: w.word,
                        startMs: w.startMs,
                        endMs: w.endMs,
                        confidence: w.confidence,
                        timingSource: w.timingSource
                    )
                }
                return TranscriptSegmentRecord(
                    id: segId,
                    recordingId: recordingId,
                    clipId: clipId,
                    orderIndex: segIdx,
                    startMs: seg.startMs,
                    endMs: seg.endMs,
                    rawText: seg.text,
                    pauseBeforeMs: seg.pauseBeforeMs,
                    words: words
                )
            }

            let existing = try? db.getRecordingDetail(id: recordingId)
            var persistedSpecPath: String?
            if let existingPath = nonEmpty(existing?.spectrogramPath),
               FileManager.default.fileExists(atPath: existingPath) {
                persistedSpecPath = existingPath
            } else {
                let candidateSpec = specURL(for: asset.id)
                if !FileManager.default.fileExists(atPath: candidateSpec.path),
                   FileManager.default.fileExists(atPath: asset.filePath) {
                    _ = try SpectrogramDSP.computeSpectrogram(wavURL: wavURL, outSpecURL: candidateSpec)
                }
                if FileManager.default.fileExists(atPath: candidateSpec.path) {
                    persistedSpecPath = candidateSpec.path
                }
            }

            try db.saveTranscriptionAtomic(
                recordingId: recordingId,
                audioAsset: asset,
                clips: clips,
                segments: segments,
                engine: engineName,
                spectrogramPath: persistedSpecPath
            )

            if autoDiscardAudio {
                _ = try? discardAudioForRecording(id: recordingId)
            }

            emitRecordingEvent(
                recordingId: recordingId,
                payload: [
                    "type": "ready",
                    "recording_id": recordingId
                ]
            )
            emitGlobalUpdate(recordingId: recordingId, status: "ready")
        } catch {
            // CRITICAL: Never discard the .wav file on transcription error so the user can retry.
            try? db.updateRecordingStatus(
                id: recordingId,
                status: "error",
                errorMessage: error.localizedDescription
            )
            emitRecordingEvent(
                recordingId: recordingId,
                payload: [
                    "type": "error",
                    "error": error.localizedDescription
                ]
            )
            emitGlobalUpdate(recordingId: recordingId, status: "error")
        }
    }

    // MARK: - Spectrogram

    private func ensureSpectrogramFile(recordingId: String) throws -> URL {
        let detail = try getRecordingDetail(id: recordingId)
        if let rawSpec = nonEmpty(detail.spectrogramPath),
           FileManager.default.fileExists(atPath: rawSpec) {
            return URL(fileURLWithPath: rawSpec)
        }
        if detail.hasAudio, let asset = detail.audioAsset {
            let legacySpec = specURL(for: asset.id)
            if FileManager.default.fileExists(atPath: legacySpec.path) {
                try db.setRecordingSpectrogramPath(recordingId: recordingId, specPath: legacySpec.path)
                return legacySpec
            }
            let wavURL = URL(fileURLWithPath: asset.filePath)
            if FileManager.default.fileExists(atPath: wavURL.path) {
                _ = try SpectrogramDSP.computeSpectrogram(wavURL: wavURL, outSpecURL: legacySpec)
                try db.setRecordingSpectrogramPath(recordingId: recordingId, specPath: legacySpec.path)
                return legacySpec
            }
        }
        throw OpenPlaudError.notFound("Spectrogram not available for this recording.")
    }

    func getSpectrogramBinaryPayload(id: String) throws -> [String: Any] {
        let fileURL = try ensureSpectrogramFile(recordingId: id)
        let (meta, matrix) = try SpectrogramDSP.loadSpectrogram(specURL: fileURL)
        return [
            "sample_rate": meta.sampleRate,
            "hop_length": meta.hopLength,
            "n_mels": meta.nMels,
            "n_frames": meta.nFrames,
            "duration_ms": meta.durationMs,
            "frame_ms": meta.frameMs,
            "data_base64": matrix.base64EncodedString()
        ]
    }

    // MARK: - Manual Edit & Refinement

    func manualEdit(id: String, segmentEdits: [String: String]) throws -> RecordingDetailRecord {
        let detail = try getRecordingDetail(id: id)
        let segments = detail.segments
        let validIds = Set(segments.map { $0.id })
        let unknownIds = segmentEdits.keys.filter { !validIds.contains($0) }.sorted()
        if !unknownIds.isEmpty {
            throw OpenPlaudError.invalidArgument(
                "Invalid segment ID(s) for recording \(id): \(unknownIds.joined(separator: ", "))"
            )
        }

        let baseMap = detail.activeRevision?.segmentMap ?? [:]
        var segmentMap: [String: String] = [:]
        var fullParts: [String] = []
        var rawInputs: [SegmentInputItem] = []

        for seg in segments {
            let text = segmentEdits[seg.id] ?? baseMap[seg.id] ?? seg.rawText
            segmentMap[seg.id] = text
            rawInputs.append(SegmentInputItem(id: seg.id, text: seg.rawText))
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                fullParts.append(trimmed)
            }
        }

        let isUnifiedLegacyEdit: Bool
        if segments.count > 1, let firstSeg = segments.first,
           let firstEdit = segmentEdits[firstSeg.id],
           !firstEdit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            isUnifiedLegacyEdit = segments.dropFirst().allSatisfy { seg in
                guard let val = segmentEdits[seg.id] else { return false }
                return val.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            }
        } else {
            isUnifiedLegacyEdit = false
        }

        let retentionInputs: [SegmentInputItem]
        if isUnifiedLegacyEdit, let firstSeg = segments.first {
            let fullRawText = segments
                .map { $0.rawText.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
                .joined(separator: " ")
            retentionInputs = [SegmentInputItem(id: firstSeg.id, text: fullRawText)]
        } else {
            retentionInputs = rawInputs
        }

        let fullText = fullParts.joined(separator: "\n\n")
        let (retentionScore, flaggedIds) = RetentionGuardrail.computeRetentionScore(
            rawSegments: retentionInputs,
            refinedMap: segmentMap
        )

        _ = try db.createRevisionAtomic(
            recordingId: id,
            provider: "manual",
            modelName: "user",
            promptVersion: "manual_v1",
            segmentMap: segmentMap,
            fullRefinedText: fullText,
            retentionScore: retentionScore,
            flaggedSegmentIds: flaggedIds,
            parentRevisionId: detail.activeRevisionId,
            activate: true
        )
        return try getRecordingDetail(id: id)
    }

    func refine(id: String, provider: String? = nil) async throws -> RecordingDetailRecord {
        let detail = try getRecordingDetail(id: id)
        let chosen = nonEmpty(provider) ?? defaultRefinementProvider
        let refiner: RefinementProviderProtocol
        switch chosen {
        case "stub":
            refiner = stubRefiner
        case "apple_foundation":
            refiner = appleFoundationRefiner
        case "local_llm":
            if let override = localGGUFChunkRunnerOverride {
                let modelId = localLlmModel ?? LocalGGUFModelManager.presetRef
                refiner = LocalGGUFRefinementProvider(
                    modelName: modelId,
                    modelURL: nil,
                    thinkingEnabled: localLlmThinkingEnabled,
                    chunkRunnerOverride: override
                )
            } else {
                guard let activeModel = localGGUFModelManager.resolveActiveModelURL(preferredId: localLlmModel) else {
                    throw OpenPlaudError.refinementError(
                        "No local GGUF model is installed. Download or import a .gguf model in Settings."
                    )
                }
                refiner = LocalGGUFRefinementProvider(
                    modelName: activeModel.info.id,
                    modelURL: activeModel.url,
                    thinkingEnabled: localLlmThinkingEnabled
                )
            }
        default:
            throw OpenPlaudError.invalidArgument("Unsupported refinement provider on iOS: \(chosen)")
        }

        let segments = detail.segments
        let activeMap = detail.activeRevision?.segmentMap ?? [:]
        let rawInputs = segments.map { SegmentInputItem(id: $0.id, text: $0.rawText) }
        let currentInputs = segments.map {
            SegmentInputItem(id: $0.id, text: activeMap[$0.id] ?? $0.rawText)
        }

        let result = try await refiner.refine(segments: currentInputs, customTerms: personalDictionaryTerms)
        let (retentionScore, flaggedIds) = RetentionGuardrail.computeRetentionScore(
            rawSegments: rawInputs,
            refinedMap: result.segmentMap
        )

        _ = try db.createRevisionAtomic(
            recordingId: id,
            provider: result.provider,
            modelName: result.modelName,
            promptVersion: result.promptVersion,
            segmentMap: result.segmentMap,
            fullRefinedText: result.fullText,
            retentionScore: retentionScore,
            flaggedSegmentIds: flaggedIds,
            parentRevisionId: detail.activeRevisionId,
            activate: true
        )
        return try getRecordingDetail(id: id)
    }

    // MARK: - Split & Stitch Helpers

    private static func cloneWords(
        _ words: [TranscriptWordRecord],
        segmentId: String,
        recordingId: String,
        offsetMs: Int,
        minMs: Int,
        maxMs: Int
    ) -> [TranscriptWordRecord] {
        words.enumerated().map { idx, w in
            let wStart = max(minMs, min(maxMs, w.startMs + offsetMs))
            let wEnd = max(wStart, min(maxMs, w.endMs + offsetMs))
            return TranscriptWordRecord(
                id: newOpenPlaudID(),
                segmentId: segmentId,
                recordingId: recordingId,
                orderIndex: idx,
                word: w.word,
                startMs: wStart,
                endMs: wEnd,
                confidence: w.confidence,
                timingSource: w.timingSource
            )
        }
    }

    private static func recomputePauses(_ segments: inout [TranscriptSegmentRecord]) {
        var prevEnd = 0
        for idx in segments.indices {
            segments[idx].orderIndex = idx
            let startMs = segments[idx].startMs
            segments[idx].pauseBeforeMs = idx == 0 ? startMs : max(0, startMs - prevEnd)
            prevEnd = segments[idx].endMs
        }
    }

    static func formatStitchTitleMarker(_ title: String) -> String {
        let cleaned = title.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        return cleaned.isEmpty ? "" : "[\(cleaned)]"
    }

    static func prependMarkerIfNeeded(_ text: String, marker: String) -> (text: String, applied: Bool) {
        if marker.isEmpty {
            return (text, false)
        }
        let stripped = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if stripped.isEmpty {
            return (text, false)
        }
        if stripped == marker || stripped.hasPrefix("\(marker) ") {
            return (stripped, true)
        }
        return ("\(marker) \(stripped)", true)
    }

    private static func buildRevisionForPart(
        recordingId: String,
        partSegments: [TranscriptSegmentRecord],
        partActiveMap: [String: String],
        sourceRevision: RefinementRevisionRecord?
    ) -> (revisions: [RefinementRevisionRecord], activeRevisionId: String?) {
        guard let sourceRevision = sourceRevision, !partSegments.isEmpty else {
            return ([], nil)
        }

        let revId = newOpenPlaudID()
        var segMap: [String: String] = [:]
        var rawInputs: [SegmentInputItem] = []
        var parts: [String] = []

        for seg in partSegments {
            let text = partActiveMap[seg.id] ?? seg.rawText
            segMap[seg.id] = text
            rawInputs.append(SegmentInputItem(id: seg.id, text: seg.rawText))
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                parts.append(trimmed)
            }
        }

        let fullText = parts.joined(separator: "\n\n")
        let (score, flaggedIds) = RetentionGuardrail.computeRetentionScore(
            rawSegments: rawInputs,
            refinedMap: segMap
        )
        let rev = RefinementRevisionRecord(
            id: revId,
            recordingId: recordingId,
            provider: sourceRevision.provider,
            modelName: sourceRevision.modelName,
            promptVersion: sourceRevision.promptVersion,
            parentRevisionId: nil,
            segmentMap: segMap,
            segmentMapJson: encodeJSONString(segMap, fallback: "{}"),
            fullRefinedText: fullText,
            retentionScore: score,
            flaggedSegmentIds: flaggedIds,
            flaggedSegmentIdsJson: encodeJSONString(flaggedIds, fallback: "[]"),
            createdAt: isoNowString()
        )
        return ([rev], revId)
    }

    private static func stripSplitPrefix(_ title: String) -> String {
        let range = NSRange(title.startIndex..<title.endIndex, in: title)
        let stripped = splitPrefixRegex.stringByReplacingMatches(
            in: title,
            options: [],
            range: range,
            withTemplate: ""
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        return stripped.isEmpty ? title.trimmingCharacters(in: .whitespacesAndNewlines) : stripped
    }

    // MARK: - Split

    func splitRecording(
        id: String,
        splitMs: Int,
        smartSnap: Bool = true,
        keepOriginal: Bool = true
    ) throws -> [String: Any] {
        let detail = try getRecordingDetail(id: id)
        let hasAudio = detail.hasAudio
        let hasSpec = detail.hasSpectrogram
        let asset = detail.audioAsset
        let totalDurationMs = detail.totalDurationMs > 0
            ? detail.totalDurationMs
            : (asset?.durationMs ?? 0)

        guard totalDurationMs > 0, splitMs > 0, splitMs < totalDurationMs else {
            throw OpenPlaudError.invalidArgument(
                "split_ms (\(splitMs)) must be strictly between 0 and \(totalDurationMs)."
            )
        }

        let part1RecId = newOpenPlaudID()
        let part2RecId = newOpenPlaudID()
        let part1AssetId = newOpenPlaudID()
        let part2AssetId = newOpenPlaudID()
        let part1SpecURL = specURL(for: part1AssetId)
        let part2SpecURL = specURL(for: part2AssetId)

        let effectiveSplitMs: Int
        let splitSample: Int
        let p1Dur: Int
        let p2Dur: Int
        let p1SpecPath: String?
        let p2SpecPath: String?
        let part1Asset: AudioAssetRecord
        let part2Asset: AudioAssetRecord

        if hasAudio, let srcAsset = asset {
            let srcWavURL = URL(fileURLWithPath: srcAsset.filePath)
            let part1WavURL = audioURL(for: part1AssetId)
            let part2WavURL = audioURL(for: part2AssetId)
            let slice = try SpectrogramDSP.sliceWavLossless(
                srcWav: srcWavURL,
                splitMs: splitMs,
                outPart1: part1WavURL,
                outPart2: part2WavURL,
                smartSnap: smartSnap
            )
            effectiveSplitMs = slice.effectiveSplitMs
            splitSample = slice.splitSample
            p1Dur = slice.part1.durationMs
            p2Dur = slice.part2.durationMs

            _ = try SpectrogramDSP.computeSpectrogram(wavURL: part1WavURL, outSpecURL: part1SpecURL)
            _ = try SpectrogramDSP.computeSpectrogram(wavURL: part2WavURL, outSpecURL: part2SpecURL)
            p1SpecPath = part1SpecURL.path
            p2SpecPath = part2SpecURL.path

            let now = isoNowString()
            part1Asset = AudioAssetRecord(
                id: part1AssetId,
                filePath: slice.part1.filePath,
                sampleRate: slice.part1.sampleRate,
                channels: slice.part1.channels,
                durationMs: p1Dur,
                sha256: slice.part1.sha256,
                audioDiscarded: false,
                createdAt: now
            )
            part2Asset = AudioAssetRecord(
                id: part2AssetId,
                filePath: slice.part2.filePath,
                sampleRate: slice.part2.sampleRate,
                channels: slice.part2.channels,
                durationMs: p2Dur,
                sha256: slice.part2.sha256,
                audioDiscarded: false,
                createdAt: now
            )
        } else {
            if hasSpec, let srcSpecPath = detail.spectrogramPath {
                let slice = try SpectrogramDSP.sliceSpectrogramBinary(
                    srcSpec: URL(fileURLWithPath: srcSpecPath),
                    splitMs: splitMs,
                    outPart1: part1SpecURL,
                    outPart2: part2SpecURL,
                    smartSnap: smartSnap
                )
                effectiveSplitMs = slice.effectiveSplitMs
                splitSample = slice.splitFrame
                p1Dur = slice.part1.durationMs
                p2Dur = slice.part2.durationMs
                p1SpecPath = part1SpecURL.path
                p2SpecPath = part2SpecURL.path
            } else {
                effectiveSplitMs = splitMs
                splitSample = 0
                p1Dur = effectiveSplitMs
                p2Dur = max(1, totalDurationMs - effectiveSplitMs)
                p1SpecPath = nil
                p2SpecPath = nil
            }

            let now = isoNowString()
            part1Asset = AudioAssetRecord(
                id: part1AssetId,
                filePath: "",
                sampleRate: OpenPlaudConstants.sampleRate,
                channels: OpenPlaudConstants.channels,
                durationMs: p1Dur,
                sha256: "",
                audioDiscarded: true,
                createdAt: now
            )
            part2Asset = AudioAssetRecord(
                id: part2AssetId,
                filePath: "",
                sampleRate: OpenPlaudConstants.sampleRate,
                channels: OpenPlaudConstants.channels,
                durationMs: p2Dur,
                sha256: "",
                audioDiscarded: true,
                createdAt: now
            )
        }

        let p1ClipId = newOpenPlaudID()
        let p2ClipId = newOpenPlaudID()
        let activeRev = detail.activeRevision
        let activeMap = activeRev?.segmentMap ?? [:]

        var p1Segments: [TranscriptSegmentRecord] = []
        var p2Segments: [TranscriptSegmentRecord] = []
        var p1ActiveMap: [String: String] = [:]
        var p2ActiveMap: [String: String] = [:]
        var boundaryRepolishSuggested = false

        for seg in detail.segments {
            let sStart = seg.startMs
            let sEnd = seg.endMs
            let origActive = activeMap[seg.id] ?? seg.rawText

            if sEnd <= effectiveSplitMs {
                let newId = newOpenPlaudID()
                let clStart = max(0, min(p1Dur, sStart))
                let clEnd = max(clStart, min(p1Dur, sEnd))
                let words = Self.cloneWords(seg.words, segmentId: newId, recordingId: part1RecId, offsetMs: 0, minMs: clStart, maxMs: clEnd)
                p1Segments.append(TranscriptSegmentRecord(
                    id: newId, recordingId: part1RecId, clipId: p1ClipId,
                    orderIndex: p1Segments.count, startMs: clStart, endMs: clEnd,
                    rawText: seg.rawText, pauseBeforeMs: 0, words: words
                ))
                p1ActiveMap[newId] = origActive
            } else if sStart >= effectiveSplitMs {
                let newId = newOpenPlaudID()
                let clStart = max(0, min(p2Dur, sStart - effectiveSplitMs))
                let clEnd = max(clStart, min(p2Dur, sEnd - effectiveSplitMs))
                let words = Self.cloneWords(seg.words, segmentId: newId, recordingId: part2RecId, offsetMs: -effectiveSplitMs, minMs: clStart, maxMs: clEnd)
                p2Segments.append(TranscriptSegmentRecord(
                    id: newId, recordingId: part2RecId, clipId: p2ClipId,
                    orderIndex: p2Segments.count, startMs: clStart, endMs: clEnd,
                    rawText: seg.rawText, pauseBeforeMs: 0, words: words
                ))
                p2ActiveMap[newId] = origActive
            } else {
                let leftWords = seg.words.filter { Double($0.startMs + $0.endMs) / 2.0 < Double(effectiveSplitMs) }
                let rightWords = seg.words.filter { Double($0.startMs + $0.endMs) / 2.0 >= Double(effectiveSplitMs) }

                if !leftWords.isEmpty && !rightWords.isEmpty {
                    boundaryRepolishSuggested = true

                    let p1Id = newOpenPlaudID()
                    let p1S = max(0, min(p1Dur, sStart))
                    let p1E = max(p1S, p1Dur)
                    let p1Raw = leftWords.map { $0.word }.joined(separator: " ")
                    p1Segments.append(TranscriptSegmentRecord(
                        id: p1Id, recordingId: part1RecId, clipId: p1ClipId,
                        orderIndex: p1Segments.count, startMs: p1S, endMs: p1E,
                        rawText: p1Raw, pauseBeforeMs: 0,
                        words: Self.cloneWords(leftWords, segmentId: p1Id, recordingId: part1RecId, offsetMs: 0, minMs: p1S, maxMs: p1E)
                    ))
                    p1ActiveMap[p1Id] = p1Raw

                    let p2Id = newOpenPlaudID()
                    let p2S = 0
                    let p2E = max(0, min(p2Dur, sEnd - effectiveSplitMs))
                    let p2Raw = rightWords.map { $0.word }.joined(separator: " ")
                    p2Segments.append(TranscriptSegmentRecord(
                        id: p2Id, recordingId: part2RecId, clipId: p2ClipId,
                        orderIndex: p2Segments.count, startMs: p2S, endMs: p2E,
                        rawText: p2Raw, pauseBeforeMs: 0,
                        words: Self.cloneWords(rightWords, segmentId: p2Id, recordingId: part2RecId, offsetMs: -effectiveSplitMs, minMs: p2S, maxMs: p2E)
                    ))
                    p2ActiveMap[p2Id] = p2Raw
                } else if !leftWords.isEmpty {
                    let newId = newOpenPlaudID()
                    let clStart = max(0, min(p1Dur, sStart))
                    let clEnd = max(clStart, p1Dur)
                    p1Segments.append(TranscriptSegmentRecord(
                        id: newId, recordingId: part1RecId, clipId: p1ClipId,
                        orderIndex: p1Segments.count, startMs: clStart, endMs: clEnd,
                        rawText: seg.rawText, pauseBeforeMs: 0,
                        words: Self.cloneWords(seg.words, segmentId: newId, recordingId: part1RecId, offsetMs: 0, minMs: clStart, maxMs: clEnd)
                    ))
                    p1ActiveMap[newId] = origActive
                } else if !rightWords.isEmpty {
                    let newId = newOpenPlaudID()
                    let clStart = 0
                    let clEnd = max(0, min(p2Dur, sEnd - effectiveSplitMs))
                    p2Segments.append(TranscriptSegmentRecord(
                        id: newId, recordingId: part2RecId, clipId: p2ClipId,
                        orderIndex: p2Segments.count, startMs: clStart, endMs: clEnd,
                        rawText: seg.rawText, pauseBeforeMs: 0,
                        words: Self.cloneWords(seg.words, segmentId: newId, recordingId: part2RecId, offsetMs: -effectiveSplitMs, minMs: clStart, maxMs: clEnd)
                    ))
                    p2ActiveMap[newId] = origActive
                } else {
                    let leftOverlap = effectiveSplitMs - sStart
                    let rightOverlap = sEnd - effectiveSplitMs
                    if leftOverlap >= rightOverlap {
                        let newId = newOpenPlaudID()
                        let clStart = max(0, min(p1Dur, sStart))
                        let clEnd = max(clStart, p1Dur)
                        p1Segments.append(TranscriptSegmentRecord(
                            id: newId, recordingId: part1RecId, clipId: p1ClipId,
                            orderIndex: p1Segments.count, startMs: clStart, endMs: clEnd,
                            rawText: seg.rawText, pauseBeforeMs: 0, words: []
                        ))
                        p1ActiveMap[newId] = origActive
                    } else {
                        let newId = newOpenPlaudID()
                        let clStart = 0
                        let clEnd = max(0, min(p2Dur, sEnd - effectiveSplitMs))
                        p2Segments.append(TranscriptSegmentRecord(
                            id: newId, recordingId: part2RecId, clipId: p2ClipId,
                            orderIndex: p2Segments.count, startMs: clStart, endMs: clEnd,
                            rawText: seg.rawText, pauseBeforeMs: 0, words: []
                        ))
                        p2ActiveMap[newId] = origActive
                    }
                }
            }
        }

        Self.recomputePauses(&p1Segments)
        Self.recomputePauses(&p2Segments)

        let p1RevBundle = Self.buildRevisionForPart(
            recordingId: part1RecId,
            partSegments: p1Segments,
            partActiveMap: p1ActiveMap,
            sourceRevision: activeRev
        )
        let p2RevBundle = Self.buildRevisionForPart(
            recordingId: part2RecId,
            partSegments: p2Segments,
            partActiveMap: p2ActiveMap,
            sourceRevision: activeRev
        )

        let baseTitle = Self.stripSplitPrefix(detail.title)
        let startIdx = try db.getNextSplitIndex(baseTitle: baseTitle)
        let engine = detail.transcriptionEngine

        let part1Seed = RecordingInsertSeed(
            id: part1RecId,
            title: "split_\(startIdx): \(baseTitle)",
            status: "ready",
            transcriptionEngine: engine,
            activeAudioAssetId: hasAudio ? part1AssetId : nil,
            useExplicitActiveAudioAssetId: !hasAudio,
            spectrogramPath: p1SpecPath,
            activeRevisionId: p1RevBundle.activeRevisionId,
            totalDurationMs: p1Dur,
            isStitched: false
        )
        let part2Seed = RecordingInsertSeed(
            id: part2RecId,
            title: "split_\(startIdx + 1): \(baseTitle)",
            status: "ready",
            transcriptionEngine: engine,
            activeAudioAssetId: hasAudio ? part2AssetId : nil,
            useExplicitActiveAudioAssetId: !hasAudio,
            spectrogramPath: p2SpecPath,
            activeRevisionId: p2RevBundle.activeRevisionId,
            totalDurationMs: p2Dur,
            isStitched: false
        )

        let part1Bundle = SplitBundle(
            recording: part1Seed,
            audioAsset: part1Asset,
            clips: [
                RecordingClipRecord(
                    id: p1ClipId, recordingId: part1RecId, orderIndex: 0,
                    sourceAssetId: part1AssetId, sourceStartMs: 0, sourceEndMs: p1Dur,
                    timelineStartMs: 0, timelineEndMs: p1Dur, sourceRecordingId: id
                )
            ],
            segments: p1Segments,
            revisions: p1RevBundle.revisions,
            activeRevisionId: p1RevBundle.activeRevisionId,
            spectrogramPath: p1SpecPath
        )
        let part2Bundle = SplitBundle(
            recording: part2Seed,
            audioAsset: part2Asset,
            clips: [
                RecordingClipRecord(
                    id: p2ClipId, recordingId: part2RecId, orderIndex: 0,
                    sourceAssetId: part2AssetId, sourceStartMs: 0, sourceEndMs: p2Dur,
                    timelineStartMs: 0, timelineEndMs: p2Dur, sourceRecordingId: id
                )
            ],
            segments: p2Segments,
            revisions: p2RevBundle.revisions,
            activeRevisionId: p2RevBundle.activeRevisionId,
            spectrogramPath: p2SpecPath
        )

        var (part1Detail, part2Detail) = try db.commitSplitAtomic(
            originalRecordingId: id,
            part1: part1Bundle,
            part2: part2Bundle,
            keepOriginal: keepOriginal
        )

        if hasAudio && autoDiscardAudio {
            _ = try? discardAudioForRecording(id: part1Detail.id)
            _ = try? discardAudioForRecording(id: part2Detail.id)
            part1Detail = try getRecordingDetail(id: part1Detail.id)
            part2Detail = try getRecordingDetail(id: part2Detail.id)
        }

        emitGlobalUpdate(recordingId: part1Detail.id, status: "ready")
        emitGlobalUpdate(recordingId: part2Detail.id, status: "ready")

        return [
            "effective_split_ms": effectiveSplitMs,
            "split_sample": splitSample,
            "boundary_repolish_suggested": boundaryRepolishSuggested,
            "part1": part1Detail.toDictionary(),
            "part2": part2Detail.toDictionary()
        ]
    }

    // MARK: - Stitch

    func stitchRecordings(
        recordingIds: [String],
        title: String? = nil,
        trimDeadAir: Bool = true,
        pauseGapMs: Int = 500,
        fadeMs: Int = 25,
        normalizeLoudness: Bool = true
    ) throws -> RecordingDetailRecord {
        guard recordingIds.count >= 2 else {
            throw OpenPlaudError.invalidArgument("At least 2 recording IDs are required to stitch.")
        }

        let details = try recordingIds.map { try getRecordingDetail(id: $0) }
        let allHaveAudio = details.allSatisfy { $0.hasAudio }

        let stitchedRecId = newOpenPlaudID()
        let newAssetId = newOpenPlaudID()
        let outSpecURL = specURL(for: newAssetId)

        let newDurationMs: Int
        let mergedSpecPath: String?
        let clipMappings: [ClipTimelineMapping]
        let stitchedAsset: AudioAssetRecord

        if allHaveAudio {
            let entries: [WavStitchEntry] = details.compactMap { detail in
                guard let asset = detail.audioAsset else { return nil }
                return WavStitchEntry(
                    wavPath: URL(fileURLWithPath: asset.filePath),
                    speechStartMs: detail.segments.first?.startMs,
                    speechEndMs: detail.segments.last?.endMs
                )
            }
            let outWavURL = audioURL(for: newAssetId)
            let result = try SpectrogramDSP.stitchWavsSmart(
                clips: entries,
                outWav: outWavURL,
                trimDeadAir: trimDeadAir,
                pauseGapMs: pauseGapMs,
                fadeMs: fadeMs,
                normalizeLoudness: normalizeLoudness
            )
            newDurationMs = result.wavInfo.durationMs
            clipMappings = result.clipMappings
            _ = try SpectrogramDSP.computeSpectrogram(wavURL: outWavURL, outSpecURL: outSpecURL)
            mergedSpecPath = outSpecURL.path
            stitchedAsset = AudioAssetRecord(
                id: newAssetId,
                filePath: result.wavInfo.filePath,
                sampleRate: result.wavInfo.sampleRate,
                channels: result.wavInfo.channels,
                durationMs: newDurationMs,
                sha256: result.wavInfo.sha256,
                audioDiscarded: false,
                createdAt: isoNowString()
            )
        } else {
            let allHaveSpec = details.allSatisfy { $0.hasSpectrogram }
            if allHaveSpec {
                let entries: [SpectrogramStitchEntry] = details.compactMap { detail in
                    guard let path = detail.spectrogramPath else { return nil }
                    return SpectrogramStitchEntry(
                        specPath: URL(fileURLWithPath: path),
                        durationMs: detail.totalDurationMs,
                        speechStartMs: detail.segments.first?.startMs,
                        speechEndMs: detail.segments.last?.endMs
                    )
                }
                let result = try SpectrogramDSP.stitchSpectrogramsBinary(
                    entries: entries,
                    outSpec: outSpecURL,
                    trimDeadAir: trimDeadAir,
                    pauseGapMs: pauseGapMs
                )
                newDurationMs = result.meta.durationMs
                clipMappings = result.clipMappings
                mergedSpecPath = outSpecURL.path
            } else {
                var cursorMs = 0
                var mappings: [ClipTimelineMapping] = []
                for (idx, detail) in details.enumerated() {
                    if idx > 0 && pauseGapMs > 0 {
                        cursorMs += pauseGapMs
                    }
                    let srcDur = max(1, detail.totalDurationMs)
                    mappings.append(ClipTimelineMapping(
                        index: idx,
                        trimStartMs: 0,
                        trimEndMs: srcDur,
                        timelineStartMs: cursorMs,
                        timelineEndMs: cursorMs + srcDur
                    ))
                    cursorMs += srcDur
                }
                newDurationMs = cursorMs
                clipMappings = mappings
                mergedSpecPath = nil
            }

            stitchedAsset = AudioAssetRecord(
                id: newAssetId,
                filePath: "",
                sampleRate: OpenPlaudConstants.sampleRate,
                channels: OpenPlaudConstants.channels,
                durationMs: newDurationMs,
                sha256: "",
                audioDiscarded: true,
                createdAt: isoNowString()
            )
        }

        var mergedClips: [RecordingClipRecord] = []
        var mergedSegments: [TranscriptSegmentRecord] = []
        var mergedActiveMap: [String: String] = [:]
        var activeProviders: [String] = []
        var anyActiveRev = false

        for (idx, (srcDetail, mapping)) in zip(details, clipMappings).enumerated() {
            let clipId = newOpenPlaudID()
            let tlStart = mapping.timelineStartMs
            let tlEnd = mapping.timelineEndMs
            let trimStart = mapping.trimStartMs
            let trimEnd = mapping.trimEndMs
            let offset = tlStart - trimStart

            let sourceAssetId: String
            if let activeAssetId = nonEmpty(srcDetail.activeAudioAssetId) {
                sourceAssetId = activeAssetId
            } else if let firstClipAsset = nonEmpty(srcDetail.clips.first?.sourceAssetId) {
                sourceAssetId = firstClipAsset
            } else {
                sourceAssetId = newAssetId
            }

            mergedClips.append(RecordingClipRecord(
                id: clipId,
                recordingId: stitchedRecId,
                orderIndex: idx,
                sourceAssetId: sourceAssetId,
                sourceStartMs: trimStart,
                sourceEndMs: trimEnd,
                timelineStartMs: tlStart,
                timelineEndMs: tlEnd,
                sourceRecordingId: srcDetail.id
            ))

            var srcActiveMap: [String: String] = [:]
            if let srcRev = srcDetail.activeRevision {
                anyActiveRev = true
                activeProviders.append(srcRev.provider)
                srcActiveMap = srcRev.segmentMap
            }

            let titleMarker = Self.formatStitchTitleMarker(srcDetail.title)
            var rawPrefixed = false
            var activePrefixed = false

            for seg in srcDetail.segments {
                let newSegId = newOpenPlaudID()
                let sStart = max(tlStart, min(tlEnd, seg.startMs + offset))
                let sEnd = max(sStart, min(tlEnd, seg.endMs + offset))
                var words = Self.cloneWords(
                    seg.words,
                    segmentId: newSegId,
                    recordingId: stitchedRecId,
                    offsetMs: offset,
                    minMs: sStart,
                    maxMs: sEnd
                )
                var rawText = seg.rawText
                if !titleMarker.isEmpty && !rawPrefixed && !rawText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    let prefixed = Self.prependMarkerIfNeeded(rawText, marker: titleMarker)
                    rawText = prefixed.text
                    rawPrefixed = true
                    if prefixed.applied && !words.isEmpty && words[0].word != titleMarker {
                        let shiftedWords: [TranscriptWordRecord] = words.map { word in
                            TranscriptWordRecord(
                                id: word.id,
                                segmentId: word.segmentId,
                                recordingId: word.recordingId,
                                orderIndex: word.orderIndex + 1,
                                word: word.word,
                                startMs: word.startMs,
                                endMs: word.endMs,
                                confidence: word.confidence,
                                timingSource: word.timingSource
                            )
                        }
                        let markerWord = TranscriptWordRecord(
                            id: newOpenPlaudID(),
                            segmentId: newSegId,
                            recordingId: stitchedRecId,
                            orderIndex: 0,
                            word: titleMarker,
                            startMs: sStart,
                            endMs: sStart,
                            confidence: 1.0,
                            timingSource: words[0].timingSource
                        )
                        words = [markerWord] + shiftedWords
                    }
                }
                mergedSegments.append(TranscriptSegmentRecord(
                    id: newSegId,
                    recordingId: stitchedRecId,
                    clipId: clipId,
                    orderIndex: mergedSegments.count,
                    startMs: sStart,
                    endMs: sEnd,
                    rawText: rawText,
                    pauseBeforeMs: 0,
                    words: words
                ))
                var activeText = srcActiveMap[seg.id] ?? seg.rawText
                if !titleMarker.isEmpty && !activePrefixed && !activeText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    let prefixedActive = Self.prependMarkerIfNeeded(activeText, marker: titleMarker)
                    activeText = prefixedActive.text
                    activePrefixed = true
                }
                mergedActiveMap[newSegId] = activeText
            }
        }

        Self.recomputePauses(&mergedSegments)

        var revisions: [RefinementRevisionRecord] = []
        var activeRevisionId: String?
        if anyActiveRev && !mergedSegments.isEmpty {
            let aiProviders = activeProviders.filter { $0 != "manual" }
            var chosenProvider = "manual"
            if !aiProviders.isEmpty {
                var counts: [String: Int] = [:]
                for p in aiProviders { counts[p, default: 0] += 1 }
                chosenProvider = counts.max(by: { lhs, rhs in
                    lhs.value == rhs.value ? lhs.key > rhs.key : lhs.value < rhs.value
                })?.key ?? "manual"
            }
            if !Self.validCarryoverProviders.contains(chosenProvider) {
                chosenProvider = "manual"
            }

            let rawInputs = mergedSegments.map { SegmentInputItem(id: $0.id, text: $0.rawText) }
            let fullText = mergedSegments
                .compactMap { nonEmpty(mergedActiveMap[$0.id]) }
                .joined(separator: "\n\n")
            let (retentionScore, flaggedIds) = RetentionGuardrail.computeRetentionScore(
                rawSegments: rawInputs,
                refinedMap: mergedActiveMap
            )
            let revId = newOpenPlaudID()
            activeRevisionId = revId
            revisions.append(RefinementRevisionRecord(
                id: revId,
                recordingId: stitchedRecId,
                provider: chosenProvider,
                modelName: "stitched_carryover",
                promptVersion: "stitch_v1",
                parentRevisionId: nil,
                segmentMap: mergedActiveMap,
                segmentMapJson: encodeJSONString(mergedActiveMap, fallback: "{}"),
                fullRefinedText: fullText,
                retentionScore: retentionScore,
                flaggedSegmentIds: flaggedIds,
                flaggedSegmentIdsJson: encodeJSONString(flaggedIds, fallback: "[]"),
                createdAt: isoNowString()
            ))
        }

        let defaultTitle: String
        let head = details.prefix(2).map { $0.title }.joined(separator: " + ")
        if details.count > 2 {
            defaultTitle = "Stitched: \(head) (+\(details.count - 2))"
        } else {
            defaultTitle = "Stitched: \(head)"
        }
        let recTitle = nonEmpty(title) ?? defaultTitle

        let stitchedSeed = RecordingInsertSeed(
            id: stitchedRecId,
            title: recTitle,
            status: "ready",
            transcriptionEngine: details[0].transcriptionEngine,
            activeAudioAssetId: allHaveAudio ? newAssetId : nil,
            useExplicitActiveAudioAssetId: !allHaveAudio,
            spectrogramPath: mergedSpecPath,
            activeRevisionId: activeRevisionId,
            totalDurationMs: newDurationMs,
            isStitched: true
        )
        let bundle = StitchBundle(
            recording: stitchedSeed,
            audioAsset: stitchedAsset,
            clips: mergedClips,
            segments: mergedSegments,
            revisions: revisions,
            activeRevisionId: activeRevisionId,
            spectrogramPath: mergedSpecPath
        )

        var stitchedDetail = try db.commitStitchAtomic(bundle: bundle)
        if allHaveAudio && autoDiscardAudio {
            _ = try? discardAudioForRecording(id: stitchedDetail.id)
            stitchedDetail = try getRecordingDetail(id: stitchedDetail.id)
        }
        emitGlobalUpdate(recordingId: stitchedDetail.id, status: "ready")
        return stitchedDetail
    }

    // MARK: - Export & Email

    func fetchExportTxt(
        id: String,
        version: String = "active",
        includeTimestamps: Bool = false
    ) throws -> (filename: String, text: String) {
        let detail = try getRecordingDetail(id: id)
        let filename = ExportService.sanitizeExportFilename(detail.title, ext: ".txt")
        let normalizedVersion = version == "raw" ? "raw" : "active"
        let text = ExportService.formatRecordingPlaintext(
            detail,
            version: normalizedVersion,
            includeTimestamps: includeTimestamps
        )
        return (filename, text)
    }

    func sendExportEmail(
        id: String,
        toEmail: String? = nil,
        subject: String? = nil,
        version: String = "active",
        includeTimestamps: Bool = false,
        attachTxt: Bool = false
    ) async throws -> [String: Any] {
        let detail = try getRecordingDetail(id: id)
        guard let targetEmail = nonEmpty(toEmail) ?? defaultEmailTo else {
            throw OpenPlaudError.invalidArgument("Recipient email address is required.")
        }
        guard let host = smtpHost else {
            throw OpenPlaudError.smtpError("SMTP host is not configured in Settings.")
        }
        let username = smtpUsername
        guard let fromEmail = smtpFromEmail ?? username else {
            throw OpenPlaudError.smtpError("SMTP sender email (From Email or Username) is not configured.")
        }
        let password = keychain.getPassword()
        if username != nil && (password?.isEmpty ?? true) {
            throw OpenPlaudError.smtpError("SMTP password is not configured in Keychain.")
        }

        let (filename, plaintext) = try fetchExportTxt(
            id: id,
            version: version,
            includeTimestamps: includeTimestamps
        )
        let resolvedSubject = nonEmpty(subject)
            ?? "OpenPlaud Transcript: \(nonEmpty(detail.title) ?? "Untitled Recording")"
        let attachedFilename = attachTxt ? filename : nil

        let bytesSent = try await SmtpClient.sendEmail(
            host: host,
            port: smtpPort,
            username: username,
            password: password,
            fromEmail: fromEmail,
            toEmail: targetEmail,
            subject: resolvedSubject,
            bodyText: plaintext,
            useTLS: smtpUseTLS,
            attachmentFilename: attachedFilename
        )

        return [
            "sent": true,
            "to_email": targetEmail,
            "subject": resolvedSubject,
            "bytes_sent": bytesSent,
            "attached_filename": attachedFilename ?? NSNull()
        ]
    }
}
