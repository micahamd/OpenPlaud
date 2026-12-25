import CryptoKit
import Foundation

// MARK: - Types

struct OllamaReference: Equatable {
    let namespace: String
    let repo: String
    let tag: String

    var canonicalRef: String {
        "\(namespace)/\(repo):\(tag)"
    }

    var manifestURL: URL {
        URL(string: "https://registry.ollama.ai/v2/\(namespace)/\(repo)/manifests/\(tag)")!
    }
}

struct ResolvedGGUFDownload: Equatable, Codable {
    let modelId: String
    let displayName: String
    let filename: String
    let downloadURL: URL
    let expectedSizeBytes: Int64?
    let expectedSha256: String?
    let source: String
}

// MARK: - Local GGUF Model Manager

final class LocalGGUFModelManager: NSObject, URLSessionDownloadDelegate {
    static let presetRef = "maternion/spark-x2.5-heretic:4b"
    static let presetDisplayName = "Spark-X2.5 Heretic 4B (Q4_K_M)"
    static let presetSizeBytes: Int64 = 2_600_224_288

    static let isRuntimeAvailable: Bool = {
        #if canImport(llama)
        return true
        #else
        return false
        #endif
    }()

    static let runtimeMessage: String = {
        #if canImport(llama)
        return "Local GGUF runtime (llama.cpp Metal) is ready on this device."
        #else
        return "Local GGUF runtime (llama.cpp Metal) is unavailable in this build. Build on an iOS device with llama.xcframework linked to run on-device inference."
        #endif
    }()

    private static let ggufMagicBytes: [UInt8] = [0x47, 0x47, 0x55, 0x46]
    private static let sha256ChunkSize = 1_048_576
    private static let progressEmitInterval: TimeInterval = 0.30
    private static let safeIdentifierPattern = "^[A-Za-z0-9][A-Za-z0-9._-]*$"
    private static let hex64Pattern = "^[0-9a-fA-F]{64}$"

    private struct ManifestDocument: Codable {
        var models: [LocalGGUFModelInfo]
    }

    private struct OllamaManifestDocument: Decodable {
        let layers: [OllamaManifestLayer]?
    }

    private struct OllamaManifestLayer: Decodable {
        let mediaType: String?
        let digest: String?
        let size: Int64?
        let from: String?
    }

    let modelsDir: URL
    let manifestURL: URL
    let resumeDataURL: URL
    let resumeMetaURL: URL

    var onStatusChange: ((LocalGGUFStatus) -> Void)?
    var activeModelIdProvider: (() -> String?)?
    var onModelInstalled: ((LocalGGUFModelInfo) -> Void)?

    private let stateLock = NSLock()
    private var downloadState: String = "idle"
    private var downloadTarget: String?
    private var downloadProgress: Double = 0.0
    private var bytesWritten: Int64 = 0
    private var totalBytes: Int64 = 0
    private var downloadError: String?
    private var lastEmitTime: TimeInterval = 0
    private var activeTask: URLSessionDownloadTask?
    private var activeResolved: ResolvedGGUFDownload?
    private var activeContinuation: CheckedContinuation<LocalGGUFStatus, Error>?
    private var downloadSession: URLSession?
    private var isDownloadInFlight: Bool = false
    private var isCancelling: Bool = false
    private var isVerifying: Bool = false
    private var downloadGeneration: UInt64 = 0

    init(baseURL: URL) {
        self.modelsDir = baseURL
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent("gguf", isDirectory: true)
        self.manifestURL = self.modelsDir.appendingPathComponent("manifest.json")
        self.resumeDataURL = self.modelsDir.appendingPathComponent(".resume_data")
        self.resumeMetaURL = self.modelsDir.appendingPathComponent(".resume_meta.json")
        super.init()
        ensureModelsDirectory()
    }

    // MARK: - Pure Static Helpers

    static func sanitizeFilename(_ raw: String) -> String {
        let normalized = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\\", with: "/")
        let component = (normalized as NSString).lastPathComponent
        let allowed = component.unicodeScalars.filter { scalar in
            let v = scalar.value
            return (v >= 0x30 && v <= 0x39)
                || (v >= 0x41 && v <= 0x5A)
                || (v >= 0x61 && v <= 0x7A)
                || v == 0x2E
                || v == 0x5F
                || v == 0x2D
        }
        var cleaned = String(String.UnicodeScalarView(allowed))
        while cleaned.contains("..") {
            cleaned = cleaned.replacingOccurrences(of: "..", with: ".")
        }
        if cleaned.lowercased().hasSuffix(".gguf") {
            cleaned = String(cleaned.dropLast(5))
        }
        cleaned = cleaned.trimmingCharacters(in: CharacterSet(charactersIn: "."))
        if cleaned.isEmpty {
            return "model.gguf"
        }
        return cleaned + ".gguf"
    }

    static func parseOllamaReference(_ raw: String) throws -> OllamaReference {
        var candidate = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !candidate.isEmpty else {
            throw OpenPlaudError.invalidArgument("Ollama model reference cannot be empty.")
        }
        if candidate.contains("..")
            || candidate.contains("\\")
            || candidate.contains("?")
            || candidate.contains("#")
            || candidate.rangeOfCharacter(from: .whitespacesAndNewlines) != nil {
            throw OpenPlaudError.invalidArgument("Invalid characters in Ollama model reference.")
        }

        let lower = candidate.lowercased()
        if lower.hasPrefix("https://ollama.com/") {
            let start = candidate.index(candidate.startIndex, offsetBy: "https://ollama.com/".count)
            candidate = String(candidate[start...])
            while candidate.hasSuffix("/") {
                candidate.removeLast()
            }
        } else if lower.hasPrefix("http://ollama.com/") {
            let start = candidate.index(candidate.startIndex, offsetBy: "http://ollama.com/".count)
            candidate = String(candidate[start...])
            while candidate.hasSuffix("/") {
                candidate.removeLast()
            }
        }

        guard !candidate.isEmpty else {
            throw OpenPlaudError.invalidArgument("Ollama model reference cannot be empty.")
        }
        if candidate.contains("://") || candidate.hasPrefix("/") || candidate.hasSuffix("/") {
            throw OpenPlaudError.invalidArgument("Invalid Ollama model reference format.")
        }

        let tagParts = candidate.split(separator: ":", omittingEmptySubsequences: false)
        let pathPart: String
        let tagPart: String
        if tagParts.count == 1 {
            pathPart = String(tagParts[0])
            tagPart = "latest"
        } else if tagParts.count == 2 {
            pathPart = String(tagParts[0])
            tagPart = String(tagParts[1])
            guard !tagPart.isEmpty else {
                throw OpenPlaudError.invalidArgument("Ollama model tag cannot be empty.")
            }
        } else {
            throw OpenPlaudError.invalidArgument("Ollama model reference must contain at most one ':' tag separator.")
        }

        let pathParts = pathPart.split(separator: "/", omittingEmptySubsequences: false)
        let namespace: String
        let repo: String
        if pathParts.count == 1 {
            namespace = "library"
            repo = String(pathParts[0])
        } else if pathParts.count == 2 {
            namespace = String(pathParts[0])
            repo = String(pathParts[1])
        } else {
            throw OpenPlaudError.invalidArgument("Ollama model reference must be 'repo[:tag]' or 'namespace/repo[:tag]'.")
        }

        guard isValidIdentifier(namespace),
              isValidIdentifier(repo),
              isValidIdentifier(tagPart) else {
            throw OpenPlaudError.invalidArgument("Ollama reference contains invalid namespace, repository, or tag.")
        }

        return OllamaReference(namespace: namespace, repo: repo, tag: tagPart)
    }

    static func parseOllamaManifest(data: Data, ref: OllamaReference) throws -> ResolvedGGUFDownload {
        let document: OllamaManifestDocument
        do {
            document = try JSONDecoder().decode(OllamaManifestDocument.self, from: data)
        } catch {
            throw OpenPlaudError.refinementError(
                "Failed to decode Ollama manifest for \(ref.canonicalRef): \(error.localizedDescription)"
            )
        }

        guard let layers = document.layers,
              let modelLayer = layers.first(where: { $0.mediaType == "application/vnd.ollama.image.model" }) else {
            throw OpenPlaudError.refinementError(
                "Ollama manifest for \(ref.canonicalRef) does not contain a model layer."
            )
        }

        guard let rawDigest = modelLayer.digest,
              rawDigest.hasPrefix("sha256:") else {
            throw OpenPlaudError.refinementError(
                "Ollama model layer for \(ref.canonicalRef) is missing a valid sha256 digest."
            )
        }

        let hexPart = String(rawDigest.dropFirst("sha256:".count))
        guard hexPart.range(of: hex64Pattern, options: .regularExpression) != nil else {
            throw OpenPlaudError.refinementError(
                "Ollama model layer for \(ref.canonicalRef) has an invalid sha256 digest."
            )
        }
        let sha256Hex = hexPart.lowercased()
        let normalizedDigest = "sha256:\(sha256Hex)"

        guard let blobURL = URL(
            string: "https://registry.ollama.ai/v2/\(ref.namespace)/\(ref.repo)/blobs/\(normalizedDigest)"
        ) else {
            throw OpenPlaudError.refinementError("Failed to construct Ollama blob URL for \(ref.canonicalRef).")
        }

        let filename: String
        if let from = modelLayer.from?.trimmingCharacters(in: .whitespacesAndNewlines), !from.isEmpty {
            filename = sanitizeFilename(from)
        } else {
            filename = sanitizeFilename("\(ref.namespace)_\(ref.repo)_\(ref.tag).gguf")
        }

        let canonical = ref.canonicalRef
        let displayName = (canonical == presetRef) ? presetDisplayName : canonical
        let expectedSize: Int64? = modelLayer.size.flatMap { $0 > 0 ? $0 : nil }

        return ResolvedGGUFDownload(
            modelId: canonical,
            displayName: displayName,
            filename: filename,
            downloadURL: blobURL,
            expectedSizeBytes: expectedSize,
            expectedSha256: sha256Hex,
            source: "ollama"
        )
    }

    static func resolveDirectHTTPSURL(_ raw: String) throws -> ResolvedGGUFDownload {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let url = URL(string: trimmed),
              url.scheme?.lowercased() == "https",
              let host = url.host,
              !host.isEmpty else {
            throw OpenPlaudError.invalidArgument("Direct model URL must be a valid https:// URL.")
        }

        let filename = sanitizeFilename(url.lastPathComponent)
        let stem = filenameStem(filename)
        return ResolvedGGUFDownload(
            modelId: filename,
            displayName: stem,
            filename: filename,
            downloadURL: url,
            expectedSizeBytes: nil,
            expectedSha256: nil,
            source: "https"
        )
    }

    static func streamingSha256Hex(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        var hasher = SHA256()
        while true {
            let chunk: Data? = try autoreleasepool {
                try handle.read(upToCount: sha256ChunkSize)
            }
            guard let data = chunk, !data.isEmpty else {
                break
            }
            hasher.update(data: data)
        }

        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func isValidGGUFHeader(at url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            return false
        }
        defer { try? handle.close() }
        guard let data = try? handle.read(upToCount: 4), data.count == 4 else {
            return false
        }
        return Array(data) == ggufMagicBytes
    }

    static func excludeFromBackup(_ url: URL) {
        var mutableURL = url
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        try? mutableURL.setResourceValues(resourceValues)
    }

    // MARK: - Registry & Scanning

    func listModels() -> [LocalGGUFModelInfo] {
        stateLock.lock()
        defer { stateLock.unlock() }
        return listModelsLocked()
    }

    func status(activeModelId: String?) -> LocalGGUFStatus {
        stateLock.lock()
        defer { stateLock.unlock() }
        return statusLocked(activeModelId: activeModelId)
    }

    func resolveActiveModelURL(preferredId: String?) -> (info: LocalGGUFModelInfo, url: URL)? {
        stateLock.lock()
        defer { stateLock.unlock() }

        let models = listModelsLocked()
        let trimmed = preferredId?.trimmingCharacters(in: .whitespacesAndNewlines)
        let chosen: LocalGGUFModelInfo?
        if let requested = trimmed, !requested.isEmpty {
            chosen = models.first(where: { $0.id == requested })
        } else {
            chosen = models.first
        }

        guard let info = chosen else {
            return nil
        }

        let url = modelsDir.appendingPathComponent(info.filename)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        return (info: info, url: url)
    }

    func importLocalFile(from sourceURL: URL) throws -> LocalGGUFModelInfo {
        let accessed = sourceURL.startAccessingSecurityScopedResource()
        defer {
            if accessed {
                sourceURL.stopAccessingSecurityScopedResource()
            }
        }

        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: sourceURL.path, isDirectory: &isDirectory),
              !isDirectory.boolValue else {
            throw OpenPlaudError.notFound("Selected GGUF file could not be found.")
        }

        let sourceAttrs = try fm.attributesOfItem(atPath: sourceURL.path)
        let sourceSize = (sourceAttrs[.size] as? NSNumber)?.int64Value ?? 0
        guard sourceSize > 0 else {
            throw OpenPlaudError.invalidArgument("Selected GGUF file is empty.")
        }

        guard Self.isValidGGUFHeader(at: sourceURL) else {
            throw OpenPlaudError.invalidArgument(
                "Selected file is not a valid GGUF model (missing GGUF magic header)."
            )
        }

        ensureModelsDirectory()

        let safeFilename = Self.sanitizeFilename(sourceURL.lastPathComponent)
        let destURL = modelsDir.appendingPathComponent(safeFilename)

        if sourceURL.standardizedFileURL.path != destURL.standardizedFileURL.path {
            let stagingURL = modelsDir.appendingPathComponent(".import_\(UUID().uuidString).tmp")
            try? fm.removeItem(at: stagingURL)
            do {
                try fm.copyItem(at: sourceURL, to: stagingURL)
                if fm.fileExists(atPath: destURL.path) {
                    try fm.removeItem(at: destURL)
                }
                try fm.moveItem(at: stagingURL, to: destURL)
            } catch {
                try? fm.removeItem(at: stagingURL)
                throw OpenPlaudError.ioError("Failed to import GGUF file: \(error.localizedDescription)")
            }
        }

        AudioRecorderService.applyBackgroundReadableFileProtection(to: destURL)
        Self.excludeFromBackup(destURL)

        let finalAttrs = try? fm.attributesOfItem(atPath: destURL.path)
        let finalSize = (finalAttrs?[.size] as? NSNumber)?.int64Value ?? sourceSize

        let info = LocalGGUFModelInfo(
            id: safeFilename,
            displayName: Self.filenameStem(safeFilename),
            filename: safeFilename,
            source: "files_import",
            sizeBytes: finalSize,
            sha256: nil,
            addedAt: isoNowString()
        )

        stateLock.lock()
        var entries = loadManifestLocked()
        entries.removeAll { $0.id == info.id || $0.filename == info.filename }
        entries.append(info)
        saveManifestLocked(entries)
        stateLock.unlock()

        return info
    }

    func deleteModel(id: String, currentActiveModelId: String?) throws -> LocalGGUFStatus {
        stateLock.lock()
        defer { stateLock.unlock() }

        let fm = FileManager.default
        var models = listModelsLocked()
        if let index = models.firstIndex(where: { $0.id == id }) {
            let entry = models.remove(at: index)
            let fileURL = modelsDir.appendingPathComponent(entry.filename)
            if fm.fileExists(atPath: fileURL.path) {
                try fm.removeItem(at: fileURL)
            }
            saveManifestLocked(models)
        }

        let remaining = listModelsLocked()
        let nextActive: String?
        if let current = currentActiveModelId,
           current != id,
           remaining.contains(where: { $0.id == current }) {
            nextActive = current
        } else {
            nextActive = remaining.first?.id
        }

        return statusLocked(activeModelId: nextActive)
    }

    // MARK: - Resumable Download

    func startDownload(source: String? = nil, resume: Bool = false) async throws -> LocalGGUFStatus {
        ensureModelsDirectory()

        let requestedRaw = source?.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetText = (requestedRaw?.isEmpty == false) ? requestedRaw! : Self.presetRef

        let generation: UInt64
        stateLock.lock()
        if isDownloadInFlight {
            stateLock.unlock()
            throw OpenPlaudError.invalidArgument("A local GGUF download is already in progress.")
        }
        downloadGeneration &+= 1
        generation = downloadGeneration
        isDownloadInFlight = true
        isCancelling = false
        isVerifying = false
        downloadError = nil
        downloadState = "resolving"
        downloadTarget = targetText
        downloadProgress = 0.0
        bytesWritten = 0
        totalBytes = 0
        lastEmitTime = ProcessInfo.processInfo.systemUptime
        stateLock.unlock()

        emitStatus()

        let resolved: ResolvedGGUFDownload
        let resumeData: Data?

        do {
            if resume {
                guard let loadedMeta = loadResumeMeta(),
                      let loadedData = try? Data(contentsOf: resumeDataURL),
                      !loadedData.isEmpty else {
                    throw OpenPlaudError.notFound("No resumable GGUF download data found.")
                }
                resolved = loadedMeta
                resumeData = loadedData
            } else {
                clearResumeFiles()
                if targetText.lowercased().hasPrefix("https://"),
                   !targetText.lowercased().hasPrefix("https://ollama.com/") {
                    resolved = try Self.resolveDirectHTTPSURL(targetText)
                } else {
                    let ref = try Self.parseOllamaReference(targetText)
                    var request = URLRequest(url: ref.manifestURL)
                    request.httpMethod = "GET"
                    request.setValue(
                        "application/vnd.docker.distribution.manifest.v2+json",
                        forHTTPHeaderField: "Accept"
                    )
                    request.timeoutInterval = 30

                    let (data, response) = try await URLSession.shared.data(for: request)
                    if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                        throw OpenPlaudError.refinementError(
                            "Failed to fetch Ollama manifest for \(ref.canonicalRef): HTTP \(http.statusCode)"
                        )
                    }
                    resolved = try Self.parseOllamaManifest(data: data, ref: ref)
                }
                saveResumeMeta(resolved)
                resumeData = nil
            }
        } catch {
            stateLock.lock()
            let cancelled = isCancelling
            downloadState = cancelled ? "cancelled" : "error"
            downloadError = cancelled ? nil : error.localizedDescription
            isDownloadInFlight = false
            isCancelling = false
            activeResolved = nil
            stateLock.unlock()
            emitStatus()
            throw cancelled ? CancellationError() : error
        }

        stateLock.lock()
        if isCancelling || downloadGeneration != generation {
            downloadState = "cancelled"
            downloadError = nil
            isDownloadInFlight = false
            isCancelling = false
            activeResolved = nil
            stateLock.unlock()
            emitStatus()
            throw CancellationError()
        }
        activeResolved = resolved
        downloadTarget = resolved.modelId
        totalBytes = resolved.expectedSizeBytes ?? 0
        downloadState = "downloading"
        lastEmitTime = ProcessInfo.processInfo.systemUptime
        stateLock.unlock()

        emitStatus()

        return try await withCheckedThrowingContinuation { continuation in
            stateLock.lock()
            if isCancelling || downloadGeneration != generation {
                downloadState = "cancelled"
                downloadError = nil
                isDownloadInFlight = false
                isCancelling = false
                activeResolved = nil
                stateLock.unlock()
                emitStatus()
                continuation.resume(throwing: CancellationError())
                return
            }

            activeContinuation = continuation
            let config = URLSessionConfiguration.default
            config.waitsForConnectivity = true
            config.timeoutIntervalForRequest = 60
            config.timeoutIntervalForResource = 60 * 60 * 4
            let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
            downloadSession = session

            let task: URLSessionDownloadTask
            if let resumeData = resumeData {
                task = session.downloadTask(withResumeData: resumeData)
            } else {
                var req = URLRequest(url: resolved.downloadURL)
                req.timeoutInterval = 60
                task = session.downloadTask(with: req)
            }
            activeTask = task
            stateLock.unlock()

            task.resume()
        }
    }

    func cancelDownload() -> LocalGGUFStatus {
        stateLock.lock()
        let verifyingNow = isVerifying
        let task = verifyingNow ? nil : activeTask
        let generation = downloadGeneration
        if !verifyingNow && (isDownloadInFlight || task != nil) {
            isCancelling = true
            downloadState = "cancelled"
            downloadError = nil
            activeTask = nil
        }
        stateLock.unlock()

        if verifyingNow {
            return currentStatusSnapshot().status
        }

        if let task = task {
            task.cancel { [weak self] data in
                guard let self = self else { return }
                self.persistResumeDataIfPresent(data, generation: generation)
            }
        }

        let (snapshot, callback) = currentStatusSnapshot()
        callback?(snapshot)
        return snapshot
    }

    // MARK: - URLSessionDownloadDelegate

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let now = ProcessInfo.processInfo.systemUptime
        var shouldEmit = false

        stateLock.lock()
        guard isDownloadInFlight, !isVerifying else {
            stateLock.unlock()
            return
        }
        self.bytesWritten = totalBytesWritten
        if totalBytesExpectedToWrite > 0 {
            self.totalBytes = totalBytesExpectedToWrite
        } else if let expected = activeResolved?.expectedSizeBytes, expected > 0, self.totalBytes == 0 {
            self.totalBytes = expected
        }
        if self.totalBytes > 0 {
            self.downloadProgress = min(1.0, max(0.0, Double(self.bytesWritten) / Double(self.totalBytes)))
        } else {
            self.downloadProgress = 0.0
        }
        if (now - lastEmitTime) >= Self.progressEmitInterval
            || (self.totalBytes > 0 && self.bytesWritten >= self.totalBytes) {
            lastEmitTime = now
            shouldEmit = true
        }
        stateLock.unlock()

        if shouldEmit {
            emitStatus()
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        if let http = downloadTask.response as? HTTPURLResponse,
           !(200...299).contains(http.statusCode) {
            failDownload(
                error: OpenPlaudError.refinementError(
                    "Model download failed with HTTP \(http.statusCode)."
                ),
                clearResume: true
            )
            return
        }

        ensureModelsDirectory()
        let tempURL = modelsDir.appendingPathComponent(".download_tmp.gguf")
        let fm = FileManager.default
        do {
            try? fm.removeItem(at: tempURL)
            try fm.moveItem(at: location, to: tempURL)
        } catch {
            failDownload(
                error: OpenPlaudError.ioError(
                    "Failed to stage downloaded GGUF file: \(error.localizedDescription)"
                ),
                clearResume: false
            )
            return
        }

        stateLock.lock()
        guard let resolved = activeResolved else {
            stateLock.unlock()
            try? fm.removeItem(at: tempURL)
            failDownload(
                error: OpenPlaudError.ioError("Missing download metadata after transfer completed."),
                clearResume: true
            )
            return
        }
        isVerifying = true
        downloadState = "verifying"
        downloadProgress = 1.0
        lastEmitTime = ProcessInfo.processInfo.systemUptime
        stateLock.unlock()

        emitStatus()

        DispatchQueue.global(qos: .utility).async { [weak self] in
            self?.verifyAndInstall(tempURL: tempURL, resolved: resolved)
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        if let error = error {
            let nsError = error as NSError
            let isCancelledError = nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled
            let resumeData = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data

            stateLock.lock()
            if isVerifying || (!isDownloadInFlight && activeContinuation == nil) {
                stateLock.unlock()
                return
            }
            let generation = downloadGeneration
            let wasCancelling = isCancelling || isCancelledError
            downloadState = wasCancelling ? "cancelled" : "error"
            downloadError = wasCancelling ? nil : error.localizedDescription
            isDownloadInFlight = false
            isCancelling = false
            activeTask = nil
            activeResolved = nil
            let finishedSession = downloadSession
            downloadSession = nil
            let continuation = activeContinuation
            activeContinuation = nil
            stateLock.unlock()

            if let resumeData = resumeData, !resumeData.isEmpty {
                persistResumeDataIfPresent(resumeData, generation: generation, emitUpdate: false)
            }

            finishedSession?.finishTasksAndInvalidate()
            emitStatus()
            continuation?.resume(throwing: wasCancelling ? CancellationError() : error)
            return
        }

        stateLock.lock()
        if isVerifying || activeContinuation == nil {
            stateLock.unlock()
            return
        }
        downloadState = "error"
        downloadError = "Download completed without receiving a model file."
        isDownloadInFlight = false
        activeTask = nil
        activeResolved = nil
        let finishedSession = downloadSession
        downloadSession = nil
        let continuation = activeContinuation
        activeContinuation = nil
        stateLock.unlock()

        finishedSession?.finishTasksAndInvalidate()
        emitStatus()
        continuation?.resume(
            throwing: OpenPlaudError.ioError("Download completed without receiving a model file.")
        )
    }

    // MARK: - Verification & Install

    private func verifyAndInstall(tempURL: URL, resolved: ResolvedGGUFDownload) {
        let fm = FileManager.default
        guard Self.isValidGGUFHeader(at: tempURL) else {
            try? fm.removeItem(at: tempURL)
            failDownload(
                error: OpenPlaudError.refinementError(
                    "Downloaded file is not a valid GGUF model (missing GGUF magic header)."
                ),
                clearResume: true
            )
            return
        }

        var verifiedSha: String?
        if let expectedSha = resolved.expectedSha256?.lowercased(), !expectedSha.isEmpty {
            do {
                let actualSha = try Self.streamingSha256Hex(of: tempURL)
                guard actualSha == expectedSha else {
                    try? fm.removeItem(at: tempURL)
                    failDownload(
                        error: OpenPlaudError.refinementError(
                            "GGUF SHA-256 verification failed. Expected \(expectedSha.prefix(12)), got \(actualSha.prefix(12))."
                        ),
                        clearResume: true
                    )
                    return
                }
                verifiedSha = actualSha
            } catch {
                try? fm.removeItem(at: tempURL)
                failDownload(
                    error: OpenPlaudError.ioError(
                        "Failed to compute GGUF SHA-256 checksum: \(error.localizedDescription)"
                    ),
                    clearResume: true
                )
                return
            }
        }

        let safeFilename = Self.sanitizeFilename(resolved.filename)
        let destURL = modelsDir.appendingPathComponent(safeFilename)
        do {
            if fm.fileExists(atPath: destURL.path) {
                try fm.removeItem(at: destURL)
            }
            try fm.moveItem(at: tempURL, to: destURL)
        } catch {
            try? fm.removeItem(at: tempURL)
            failDownload(
                error: OpenPlaudError.ioError(
                    "Failed to install verified GGUF file: \(error.localizedDescription)"
                ),
                clearResume: false
            )
            return
        }

        AudioRecorderService.applyBackgroundReadableFileProtection(to: destURL)
        Self.excludeFromBackup(destURL)

        let fileSize = ((try? fm.attributesOfItem(atPath: destURL.path))?[.size] as? NSNumber)?.int64Value ?? 0
        clearResumeFiles()

        let info = LocalGGUFModelInfo(
            id: resolved.modelId,
            displayName: resolved.displayName,
            filename: safeFilename,
            source: resolved.source,
            sizeBytes: fileSize,
            sha256: verifiedSha,
            addedAt: isoNowString()
        )

        stateLock.lock()
        var entries = loadManifestLocked()
        entries.removeAll { $0.id == info.id || $0.filename == info.filename }
        entries.append(info)
        saveManifestLocked(entries)

        downloadState = "ready"
        downloadTarget = info.id
        downloadProgress = 1.0
        bytesWritten = fileSize
        totalBytes = fileSize
        downloadError = nil
        isVerifying = false
        isDownloadInFlight = false
        isCancelling = false
        activeTask = nil
        activeResolved = nil
        let finishedSession = downloadSession
        downloadSession = nil
        let continuation = activeContinuation
        activeContinuation = nil
        let installedCallback = onModelInstalled
        stateLock.unlock()

        finishedSession?.finishTasksAndInvalidate()
        installedCallback?(info)

        let (finalStatus, statusCallback) = currentStatusSnapshot()
        statusCallback?(finalStatus)
        continuation?.resume(returning: finalStatus)
    }

    private func failDownload(error: Error, clearResume: Bool) {
        if clearResume {
            clearResumeFiles()
        }

        stateLock.lock()
        downloadState = "error"
        downloadError = error.localizedDescription
        isVerifying = false
        isDownloadInFlight = false
        isCancelling = false
        activeTask = nil
        activeResolved = nil
        let finishedSession = downloadSession
        downloadSession = nil
        let continuation = activeContinuation
        activeContinuation = nil
        stateLock.unlock()

        finishedSession?.finishTasksAndInvalidate()
        emitStatus()
        continuation?.resume(throwing: error)
    }

    // MARK: - Private Storage Helpers

    private func ensureModelsDirectory() {
        let fm = FileManager.default
        if !fm.fileExists(atPath: modelsDir.path) {
            try? fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        }
        AudioRecorderService.applyBackgroundReadableFileProtection(to: modelsDir)
        Self.excludeFromBackup(modelsDir)
    }

    private func loadManifestLocked() -> [LocalGGUFModelInfo] {
        guard let data = try? Data(contentsOf: manifestURL),
              let doc = try? JSONDecoder().decode(ManifestDocument.self, from: data) else {
            return []
        }
        return doc.models
    }

    private func saveManifestLocked(_ models: [LocalGGUFModelInfo]) {
        ensureModelsDirectory()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(ManifestDocument(models: models)) else {
            return
        }
        try? data.write(to: manifestURL, options: [.atomic])
        AudioRecorderService.applyBackgroundReadableFileProtection(to: manifestURL)
    }

    private func listModelsLocked() -> [LocalGGUFModelInfo] {
        ensureModelsDirectory()
        let fm = FileManager.default
        let diskNames = (try? fm.contentsOfDirectory(atPath: modelsDir.path)) ?? []
        var diskFiles: [String: Int64] = [:]

        for name in diskNames {
            if name.hasPrefix(".") { continue }
            guard name.lowercased().hasSuffix(".gguf") else { continue }
            let fileURL = modelsDir.appendingPathComponent(name)
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: fileURL.path, isDirectory: &isDir), !isDir.boolValue else {
                continue
            }
            let size = ((try? fm.attributesOfItem(atPath: fileURL.path))?[.size] as? NSNumber)?.int64Value ?? 0
            diskFiles[name] = size
        }

        let originalManifest = loadManifestLocked()
        var merged: [LocalGGUFModelInfo] = []
        var seenFilenames = Set<String>()
        var changed = false

        for var entry in originalManifest {
            guard let diskSize = diskFiles[entry.filename], !seenFilenames.contains(entry.filename) else {
                changed = true
                continue
            }
            if entry.sizeBytes != diskSize {
                entry.sizeBytes = diskSize
                changed = true
            }
            seenFilenames.insert(entry.filename)
            merged.append(entry)
        }

        for name in diskFiles.keys.sorted() where !seenFilenames.contains(name) {
            let size = diskFiles[name] ?? 0
            merged.append(
                LocalGGUFModelInfo(
                    id: name,
                    displayName: Self.filenameStem(name),
                    filename: name,
                    source: "local_file",
                    sizeBytes: size,
                    sha256: nil,
                    addedAt: isoNowString()
                )
            )
            changed = true
        }

        merged.sort { lhs, rhs in
            let lhsPreset = lhs.id == Self.presetRef
            let rhsPreset = rhs.id == Self.presetRef
            if lhsPreset != rhsPreset {
                return lhsPreset
            }
            if lhs.addedAt != rhs.addedAt {
                return lhs.addedAt > rhs.addedAt
            }
            let cmp = lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName)
            if cmp != .orderedSame {
                return cmp == .orderedAscending
            }
            return lhs.id < rhs.id
        }

        if changed {
            saveManifestLocked(merged)
        }

        return merged
    }

    private func statusLocked(activeModelId: String?) -> LocalGGUFStatus {
        let models = listModelsLocked()
        let trimmedActive = activeModelId?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedActive: String?
        if let requested = trimmedActive,
           !requested.isEmpty,
           models.contains(where: { $0.id == requested }) {
            resolvedActive = requested
        } else {
            resolvedActive = models.first?.id
        }

        let installed = !models.isEmpty
        let hasResume = hasResumeDataOnDisk()
        let message: String

        switch downloadState {
        case "resolving":
            message = "Resolving \(downloadTarget ?? Self.presetRef)..."
        case "downloading":
            if totalBytes > 0 {
                let pct = Int((downloadProgress * 100.0).rounded())
                let writtenMB = String(format: "%.1f", Double(bytesWritten) / (1024.0 * 1024.0))
                let totalMB = String(format: "%.1f", Double(totalBytes) / (1024.0 * 1024.0))
                message = "Downloading model (\(pct)%, \(writtenMB) / \(totalMB) MB)..."
            } else {
                let writtenMB = String(format: "%.1f", Double(bytesWritten) / (1024.0 * 1024.0))
                message = "Downloading model (\(writtenMB) MB)..."
            }
        case "verifying":
            message = "Verifying GGUF model integrity..."
        case "error":
            message = downloadError ?? "Local GGUF model download failed."
        case "cancelled":
            message = hasResume
                ? "Download paused. Resume to continue."
                : "Download cancelled."
        default:
            if !Self.isRuntimeAvailable {
                if installed {
                    message = "\(models.count) GGUF model\(models.count == 1 ? "" : "s") installed. \(Self.runtimeMessage)"
                } else {
                    message = Self.runtimeMessage
                }
            } else if let activeId = resolvedActive,
                      let activeModel = models.first(where: { $0.id == activeId }) {
                let mb = String(format: "%.0f", Double(activeModel.sizeBytes) / (1024.0 * 1024.0))
                message = "\(activeModel.displayName) is ready offline (\(mb) MB)."
            } else {
                message = "No local GGUF model installed. Download \(Self.presetDisplayName) or import a .gguf file."
            }
        }

        return LocalGGUFStatus(
            available: Self.isRuntimeAvailable,
            installed: installed,
            activeModelId: resolvedActive,
            models: models,
            presetRef: Self.presetRef,
            presetSizeBytes: Self.presetSizeBytes,
            downloadState: downloadState,
            downloadTarget: downloadTarget,
            downloadProgress: downloadProgress,
            bytesWritten: bytesWritten,
            totalBytes: totalBytes,
            hasResumeData: hasResume,
            message: message,
            error: downloadError
        )
    }

    private func currentStatusSnapshot() -> (status: LocalGGUFStatus, callback: ((LocalGGUFStatus) -> Void)?) {
        let activeId = activeModelIdProvider?()
        stateLock.lock()
        let snapshot = statusLocked(activeModelId: activeId)
        let callback = onStatusChange
        stateLock.unlock()
        return (snapshot, callback)
    }

    private func emitStatus() {
        let (snapshot, callback) = currentStatusSnapshot()
        callback?(snapshot)
    }

    private func saveResumeMeta(_ resolved: ResolvedGGUFDownload) {
        ensureModelsDirectory()
        guard let data = try? JSONEncoder().encode(resolved) else { return }
        try? data.write(to: resumeMetaURL, options: [.atomic])
        AudioRecorderService.applyBackgroundReadableFileProtection(to: resumeMetaURL)
    }

    private func loadResumeMeta() -> ResolvedGGUFDownload? {
        guard let data = try? Data(contentsOf: resumeMetaURL) else { return nil }
        return try? JSONDecoder().decode(ResolvedGGUFDownload.self, from: data)
    }

    private func persistResumeDataIfPresent(
        _ data: Data?,
        generation: UInt64,
        emitUpdate: Bool = true
    ) {
        guard let data = data, !data.isEmpty else { return }
        let fm = FileManager.default
        var shouldEmit = false

        stateLock.lock()
        let matchesGeneration = (downloadGeneration == generation)
        let stillResumableState = (downloadState == "cancelled" || downloadState == "error")
        if matchesGeneration && stillResumableState && fm.fileExists(atPath: resumeMetaURL.path) {
            ensureModelsDirectory()
            try? data.write(to: resumeDataURL, options: [.atomic])
            AudioRecorderService.applyBackgroundReadableFileProtection(to: resumeDataURL)
            shouldEmit = emitUpdate
        }
        stateLock.unlock()

        if shouldEmit {
            emitStatus()
        }
    }

    private func clearResumeFiles() {
        let fm = FileManager.default
        try? fm.removeItem(at: resumeDataURL)
        try? fm.removeItem(at: resumeMetaURL)
    }

    private func hasResumeDataOnDisk() -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: resumeDataURL.path)
            && fm.fileExists(atPath: resumeMetaURL.path)
    }

    private static func isValidIdentifier(_ value: String) -> Bool {
        guard !value.isEmpty, !value.contains("..") else { return false }
        return value.range(of: safeIdentifierPattern, options: .regularExpression) != nil
    }

    private static func filenameStem(_ filename: String) -> String {
        if filename.lowercased().hasSuffix(".gguf") {
            return String(filename.dropLast(5))
        }
        return filename
    }
}
