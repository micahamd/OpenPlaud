import CryptoKit
import Foundation
import SQLite3
import XCTest
@testable import OpenPlaudNativePlugin

final class OpenPlaudNativeTests: XCTestCase {
    private var tempDir: URL!
    private var userDefaults: UserDefaults!
    private var defaultsSuiteName: String!
    private var keychain: KeychainHelper!

    override func setUpWithError() throws {
        try super.setUpWithError()
        let unique = UUID().uuidString.lowercased()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("OpenPlaudTests-\(unique)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)

        defaultsSuiteName = "com.micahamd.openplaud.tests.\(unique)"
        userDefaults = UserDefaults(suiteName: defaultsSuiteName)
        keychain = KeychainHelper(service: "com.micahamd.openplaud.tests.\(unique)", account: "smtp_password")
    }

    override func tearDownWithError() throws {
        try? keychain?.deletePassword()
        if let suiteName = defaultsSuiteName {
            userDefaults?.removePersistentDomain(forName: suiteName)
        }
        if let tempDir = tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    // MARK: - Helpers

    private func makeSineBurstWav(
        url: URL,
        amplitude: Float = 0.5,
        freqHz: Double = 440.0,
        sampleRate: Int = OpenPlaudConstants.sampleRate
    ) throws -> WavInfo {
        // 0.25s silence + 0.5s tone + 0.5s silence + 0.5s tone + 0.25s silence = 2.0s total
        let leadSilence = [Int16](repeating: 0, count: sampleRate / 4)
        let midSilence = [Int16](repeating: 0, count: sampleRate / 2)
        let tailSilence = [Int16](repeating: 0, count: sampleRate / 4)
        let burstLen = sampleRate / 2

        var burst: [Int16] = []
        burst.reserveCapacity(burstLen)
        for i in 0..<burstLen {
            let phase = 2.0 * Double.pi * freqHz * Double(i) / Double(sampleRate)
            let sample = Double(amplitude) * sin(phase) * 32767.0
            burst.append(Int16(max(-32767.0, min(32767.0, sample.rounded()))))
        }

        var samples: [Int16] = []
        samples.append(contentsOf: leadSilence)
        samples.append(contentsOf: burst)
        samples.append(contentsOf: midSilence)
        samples.append(contentsOf: burst)
        samples.append(contentsOf: tailSilence)
        return try SpectrogramDSP.writeInt16Wav(url: url, samples: samples, sampleRate: sampleRate)
    }

    private func seedReadyRecording(
        core: OpenPlaudCoreService,
        title: String,
        text: String,
        amplitude: Float = 0.5,
        discardAudioAfter: Bool = false
    ) throws -> RecordingDetailRecord {
        let recSummary = try core.db.createRecording(
            title: title,
            transcriptionEngine: "apple_speech",
            status: "transcribing"
        )
        let assetId = newOpenPlaudID()
        let wavURL = core.audioDir.appendingPathComponent("\(assetId).wav")
        let specURL = core.spectrogramDir.appendingPathComponent("\(assetId).spec")
        let wavInfo = try makeSineBurstWav(url: wavURL, amplitude: amplitude)
        _ = try SpectrogramDSP.computeSpectrogram(wavURL: wavURL, outSpecURL: specURL)

        let asset = try core.db.createAudioAsset(
            id: assetId,
            filePath: wavInfo.filePath,
            durationMs: wavInfo.durationMs,
            sha256: wavInfo.sha256,
            sampleRate: wavInfo.sampleRate,
            channels: wavInfo.channels,
            audioDiscarded: false
        )
        let clipId = newOpenPlaudID()
        let segId = newOpenPlaudID()
        let tokens = text.split(separator: " ").map(String.init)
        let segStart = 250
        let segEnd = max(segStart + 100, wavInfo.durationMs - 250)
        let span = segEnd - segStart
        let words = tokens.enumerated().map { idx, tok in
            let ws = segStart + (span * idx) / max(1, tokens.count)
            let we = segStart + (span * (idx + 1)) / max(1, tokens.count)
            return TranscriptWordRecord(
                id: newOpenPlaudID(),
                segmentId: segId,
                recordingId: recSummary.id,
                orderIndex: idx,
                word: tok,
                startMs: ws,
                endMs: max(ws, we),
                confidence: 0.99,
                timingSource: "earlybird_stream"
            )
        }

        try core.db.saveTranscriptionAtomic(
            recordingId: recSummary.id,
            audioAsset: asset,
            clips: [
                RecordingClipRecord(
                    id: clipId,
                    recordingId: recSummary.id,
                    orderIndex: 0,
                    sourceAssetId: asset.id,
                    sourceStartMs: 0,
                    sourceEndMs: wavInfo.durationMs,
                    timelineStartMs: 0,
                    timelineEndMs: wavInfo.durationMs,
                    sourceRecordingId: nil
                )
            ],
            segments: [
                TranscriptSegmentRecord(
                    id: segId,
                    recordingId: recSummary.id,
                    clipId: clipId,
                    orderIndex: 0,
                    startMs: segStart,
                    endMs: segEnd,
                    rawText: text,
                    pauseBeforeMs: segStart,
                    words: words
                )
            ],
            engine: "apple_speech",
            spectrogramPath: specURL.path
        )

        if discardAudioAfter {
            _ = try core.discardAudioForRecording(id: recSummary.id)
        }
        return try core.getRecordingDetail(id: recSummary.id)
    }

    // MARK: - 1. Database CRUD, FTS5, Revisions & Orphan Cleanup

    func testDatabaseCRUDFTS5RevisionsAndOrphanCleanup() async throws {
        let core = try OpenPlaudCoreService(
            baseURL: tempDir.appendingPathComponent("db_test"),
            userDefaults: userDefaults,
            keychain: keychain
        )

        let detail = try seedReadyRecording(
            core: core,
            title: "Project Kickoff Notes",
            text: "um i think the solar telemetry beacon works cleanly"
        )
        let wavPath = try XCTUnwrap(detail.audioAsset?.filePath)
        let specPath = try XCTUnwrap(detail.spectrogramPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: wavPath))
        XCTAssertTrue(FileManager.default.fileExists(atPath: specPath))

        // FTS5 search hit + miss
        let hits = try core.listRecordings(query: "telemetry", includeArchived: false)
        XCTAssertEqual(hits.count, 1)
        XCTAssertEqual(hits.first?.id, detail.id)
        let misses = try core.listRecordings(query: "quantumsubmarine", includeArchived: false)
        XCTAssertTrue(misses.isEmpty)

        // Manual edit + stub refinement revision history
        let segId = try XCTUnwrap(detail.segments.first?.id)
        let edited = try core.manualEdit(
            id: detail.id,
            segmentEdits: [segId: "The solar telemetry beacon works reliably."]
        )
        XCTAssertEqual(edited.revisions.count, 1)
        XCTAssertEqual(edited.activeRevision?.provider, "manual")

        let stubbed = try await core.refine(id: detail.id, provider: "stub")
        XCTAssertEqual(stubbed.revisions.count, 2)
        XCTAssertEqual(stubbed.activeRevision?.provider, "stub")

        // Revert to raw (active_revision_id = nil)
        let reverted = try core.updateRecording(
            id: detail.id,
            updateActiveRevision: true,
            activeRevisionId: nil
        )
        XCTAssertNil(reverted.activeRevisionId)
        XCTAssertEqual(reverted.activeText, reverted.rawText)

        // Delete removes orphaned WAV and .spec files on disk
        try await core.deleteRecording(id: detail.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: wavPath))
        XCTAssertFalse(FileManager.default.fileExists(atPath: specPath))
    }

    // MARK: - 2. Spectrogram DSP, OPSP, WAV Split/Stitch & Spec-Only

    func testSpectrogramDSPOpspWavSplitStitchAndSpecOnly() throws {
        let wavA = tempDir.appendingPathComponent("a.wav")
        let wavB = tempDir.appendingPathComponent("b.wav")
        let specA = tempDir.appendingPathComponent("a.spec")
        let specB = tempDir.appendingPathComponent("b.spec")

        let infoA = try makeSineBurstWav(url: wavA, amplitude: 0.2, freqHz: 440.0)
        _ = try makeSineBurstWav(url: wavB, amplitude: 0.7, freqHz: 660.0)
        let metaA = try SpectrogramDSP.computeSpectrogram(wavURL: wavA, outSpecURL: specA)
        _ = try SpectrogramDSP.computeSpectrogram(wavURL: wavB, outSpecURL: specB)

        // Verify OPSP v1 28-byte header
        let rawSpec = try Data(contentsOf: specA)
        XCTAssertGreaterThan(rawSpec.count, 28)
        XCTAssertEqual(String(decoding: rawSpec[0..<4], as: UTF8.self), "OPSP")
        let version = rawSpec[4..<8].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        let sr = rawSpec[8..<12].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        let hop = rawSpec[12..<16].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        let nMels = rawSpec[16..<20].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        let nFrames = rawSpec[20..<24].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        let durMs = rawSpec[24..<28].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        XCTAssertEqual(version, 1)
        XCTAssertEqual(Int(sr), 16000)
        XCTAssertEqual(Int(hop), 320)
        XCTAssertEqual(Int(nMels), 64)
        XCTAssertEqual(Int(nFrames), metaA.nFrames)
        XCTAssertEqual(Int(durMs), metaA.durationMs)
        XCTAssertEqual(rawSpec.count - 28, metaA.nFrames * metaA.nMels)

        // Lossless WAV split with Smart Snap
        let p1Wav = tempDir.appendingPathComponent("p1.wav")
        let p2Wav = tempDir.appendingPathComponent("p2.wav")
        let wavSplit = try SpectrogramDSP.sliceWavLossless(
            srcWav: wavA,
            splitMs: 1000,
            outPart1: p1Wav,
            outPart2: p2Wav,
            smartSnap: true
        )
        XCTAssertEqual(wavSplit.part1.frames + wavSplit.part2.frames, infoA.frames)
        XCTAssertTrue(wavSplit.effectiveSplitMs >= 900 && wavSplit.effectiveSplitMs <= 1100)

        // Smart WAV stitch with loudness normalization
        let stitchedWav = tempDir.appendingPathComponent("stitched.wav")
        let wavStitch = try SpectrogramDSP.stitchWavsSmart(
            clips: [
                WavStitchEntry(wavPath: wavA, speechStartMs: 250, speechEndMs: 1750),
                WavStitchEntry(wavPath: wavB, speechStartMs: 250, speechEndMs: 1750)
            ],
            outWav: stitchedWav,
            trimDeadAir: true,
            pauseGapMs: 500,
            fadeMs: 25,
            normalizeLoudness: true
        )
        XCTAssertGreaterThan(wavStitch.wavInfo.durationMs, 3000)
        XCTAssertEqual(wavStitch.clipMappings.count, 2)

        // Spec-only slice & stitch
        let sp1 = tempDir.appendingPathComponent("sp1.spec")
        let sp2 = tempDir.appendingPathComponent("sp2.spec")
        let specSplit = try SpectrogramDSP.sliceSpectrogramBinary(
            srcSpec: specA,
            splitMs: 1000,
            outPart1: sp1,
            outPart2: sp2,
            smartSnap: true
        )
        XCTAssertEqual(specSplit.part1.nFrames + specSplit.part2.nFrames, metaA.nFrames)

        let spMerged = tempDir.appendingPathComponent("sp_merged.spec")
        let specStitch = try SpectrogramDSP.stitchSpectrogramsBinary(
            entries: [
                SpectrogramStitchEntry(specPath: specA, durationMs: metaA.durationMs, speechStartMs: 250, speechEndMs: 1750),
                SpectrogramStitchEntry(specPath: specB, durationMs: metaA.durationMs, speechStartMs: 250, speechEndMs: 1750)
            ],
            outSpec: spMerged,
            trimDeadAir: true,
            pauseGapMs: 500
        )
        let (loadedMeta, loadedBytes) = try SpectrogramDSP.loadSpectrogram(specURL: spMerged)
        XCTAssertEqual(loadedMeta.nFrames, specStitch.meta.nFrames)
        XCTAssertEqual(loadedBytes.count, loadedMeta.nFrames * loadedMeta.nMels)
    }

    // MARK: - 3. Retention Guardrail & Stub Refiner

    func testRetentionGuardrailAndStubRefiner() async throws {
        let rawSegments = [
            SegmentInputItem(id: "s1", text: "uh i'm planning um to deploy alpha beta gamma delta"),
            SegmentInputItem(id: "s2", text: "hmm er ship release candidate tomorrow")
        ]

        // Filler removal preserves retention 1.0 with zero flagged segments
        let fillerFreeMap = [
            "s1": "I'm planning to deploy alpha beta gamma delta.",
            "s2": "Ship release candidate tomorrow."
        ]
        let cleanResult = RetentionGuardrail.computeRetentionScore(
            rawSegments: rawSegments,
            refinedMap: fillerFreeMap
        )
        XCTAssertEqual(cleanResult.score, 1.0, accuracy: 1e-6)
        XCTAssertTrue(cleanResult.flaggedSegmentIds.isEmpty)

        // Dropping content words flags segment (< 0.85)
        let droppedMap = [
            "s1": "I'm planning.",
            "s2": "Ship release candidate tomorrow."
        ]
        let droppedResult = RetentionGuardrail.computeRetentionScore(
            rawSegments: rawSegments,
            refinedMap: droppedMap
        )
        XCTAssertLessThan(droppedResult.score, 0.85)
        XCTAssertEqual(droppedResult.flaggedSegmentIds, ["s1"])

        // Stub refiner strips fillers, capitalizes "i"/"i'm", adds terminal period
        let stub = StubRefinementProvider()
        let refined = try await stub.refine(segments: [
            SegmentInputItem(id: "s1", text: "uh i think um i'm ready hmm er now")
        ])
        XCTAssertEqual(refined.segmentMap["s1"], "I think I'm ready now.")
        XCTAssertEqual(refined.retentionScore, 1.0, accuracy: 1e-6)
        XCTAssertTrue(refined.flaggedSegmentIds.isEmpty)
    }

    // MARK: - 4. Auto-Discard Lifecycle, Refresh & Chained Split Naming

    func testAutoDiscardLifecycleRefreshAndChainedSplitNaming() async throws {
        let core = try OpenPlaudCoreService(
            baseURL: tempDir.appendingPathComponent("lifecycle_test"),
            userDefaults: userDefaults,
            keychain: keychain
        )

        // Default auto_discard_audio is true
        XCTAssertTrue(core.autoDiscardAudio)

        // Seed ready recording and discard audio -> .wav gone, .spec remains
        let rec = try seedReadyRecording(
            core: core,
            title: "Field Note",
            text: "alpha beta gamma delta epsilon zeta",
            discardAudioAfter: false
        )
        let originalWav = try XCTUnwrap(rec.audioAsset?.filePath)
        let originalSpec = try XCTUnwrap(rec.spectrogramPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: originalWav))
        XCTAssertTrue(FileManager.default.fileExists(atPath: originalSpec))

        let discarded = try core.discardAudioForRecording(id: rec.id)
        XCTAssertTrue(discarded)
        XCTAssertFalse(FileManager.default.fileExists(atPath: originalWav))
        XCTAssertTrue(FileManager.default.fileExists(atPath: originalSpec))

        let afterDiscard = try core.getRecordingDetail(id: rec.id)
        XCTAssertFalse(afterDiscard.hasAudio)
        XCTAssertTrue(afterDiscard.hasSpectrogram)

        // Spectrogram-only split produces split_1 & split_2; chaining on split_2 produces split_3 & split_4
        let split1 = try core.splitRecording(id: rec.id, splitMs: 1000, smartSnap: true, keepOriginal: true)
        let p1Dict = try XCTUnwrap(split1["part1"] as? [String: Any])
        let p2Dict = try XCTUnwrap(split1["part2"] as? [String: Any])
        XCTAssertEqual(p1Dict["title"] as? String, "split_1: Field Note")
        XCTAssertEqual(p2Dict["title"] as? String, "split_2: Field Note")
        let p2Id = try XCTUnwrap(p2Dict["id"] as? String)

        let split2 = try core.splitRecording(id: p2Id, splitMs: 500, smartSnap: true, keepOriginal: true)
        let p3Dict = try XCTUnwrap(split2["part1"] as? [String: Any])
        let p4Dict = try XCTUnwrap(split2["part2"] as? [String: Any])
        XCTAssertEqual(p3Dict["title"] as? String, "split_3: Field Note")
        XCTAssertEqual(p4Dict["title"] as? String, "split_4: Field Note")

        // Spec-only stitch and mixed (spec-only + audio) stitch both succeed
        let p1Id = try XCTUnwrap(p1Dict["id"] as? String)
        let specStitched = try core.stitchRecordings(recordingIds: [p1Id, p2Id])
        XCTAssertTrue(specStitched.isStitched)
        XCTAssertFalse(specStitched.hasAudio)
        XCTAssertTrue(specStitched.hasSpectrogram)

        let retainedRec = try seedReadyRecording(
            core: core,
            title: "Retained Audio",
            text: "one two three four",
            discardAudioAfter: false
        )
        let retainedWav = try XCTUnwrap(retainedRec.audioAsset?.filePath)
        let mixedStitched = try core.stitchRecordings(recordingIds: [p1Id, retainedRec.id])
        XCTAssertTrue(mixedStitched.isStitched)
        XCTAssertFalse(mixedStitched.hasAudio)

        // refreshRecordingStates irreversibly prunes retained WAV when autoDiscardAudio == true
        let refreshOn = try core.refreshRecordingStates()
        XCTAssertEqual(refreshOn["auto_discard_audio"] as? Bool, true)
        XCTAssertGreaterThanOrEqual(refreshOn["discarded_count"] as? Int ?? 0, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: retainedWav))

        // Toggling autoDiscardAudio OFF does not restore deleted audio and keeps future retained WAVs
        _ = try await core.updateSettings(["auto_discard_audio": false])
        let postToggle = try core.getRecordingDetail(id: retainedRec.id)
        XCTAssertFalse(postToggle.hasAudio)

        let keptRec = try seedReadyRecording(
            core: core,
            title: "Kept Audio",
            text: "five six seven eight",
            discardAudioAfter: false
        )
        let keptWav = try XCTUnwrap(keptRec.audioAsset?.filePath)
        let refreshOff = try core.refreshRecordingStates()
        XCTAssertEqual(refreshOff["auto_discard_audio"] as? Bool, false)
        XCTAssertEqual(refreshOff["discarded_count"] as? Int, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: keptWav))

        // Failed transcription retains .wav file even when autoDiscardAudio == true
        _ = try await core.updateSettings(["auto_discard_audio": true])
        core.transcribeOverride = { _, _, _ in
            throw OpenPlaudError.speechError("Simulated transcription failure.")
        }
        let failRec = try core.db.createRecording(
            title: "Fail Test",
            transcriptionEngine: "apple_speech",
            status: "transcribing"
        )
        let failAssetId = newOpenPlaudID()
        let failWavURL = core.audioDir.appendingPathComponent("\(failAssetId).wav")
        let failInfo = try makeSineBurstWav(url: failWavURL)
        let failAsset = try core.db.createAudioAsset(
            id: failAssetId,
            filePath: failInfo.filePath,
            durationMs: failInfo.durationMs,
            sha256: failInfo.sha256
        )
        await core.runTranscription(recordingId: failRec.id, asset: failAsset, engineName: "apple_speech")
        let failDetail = try core.getRecordingDetail(id: failRec.id)
        XCTAssertEqual(failDetail.status, "error")
        XCTAssertTrue(FileManager.default.fileExists(atPath: failWavURL.path))
    }

    // MARK: - 5. Export Formatter, SMTP MIME & CRLF Guard

    func testExportFormatterAndSmtpMimeAndCRLFGuard() throws {
        // Filename sanitization
        XCTAssertEqual(ExportService.sanitizeExportFilename("My: Bad/File*Name?"), "My_Bad_File_Name.txt")
        XCTAssertEqual(ExportService.sanitizeExportFilename("   ...   "), "openplaud_transcript.txt")
        let veryLong = String(repeating: "a", count: 120)
        let sanitizedLong = ExportService.sanitizeExportFilename(veryLong, ext: ".txt")
        XCTAssertLessThanOrEqual(sanitizedLong.count - 4, 80)

        // Plaintext formatting (Raw vs Active Edited/Polished, timestamps on/off)
        let seg = TranscriptSegmentRecord(
            id: "seg1",
            recordingId: "rec1",
            clipId: "clip1",
            orderIndex: 0,
            startMs: 65000,
            endMs: 70000,
            rawText: "raw transcript line",
            pauseBeforeMs: 0,
            words: []
        )
        let editedRev = RefinementRevisionRecord(
            id: "rev1",
            recordingId: "rec1",
            provider: "manual",
            modelName: "user",
            promptVersion: "manual_v1",
            parentRevisionId: nil,
            segmentMap: ["seg1": "Edited transcript line."],
            segmentMapJson: "{\"seg1\":\"Edited transcript line.\"}",
            fullRefinedText: "Edited transcript line.",
            retentionScore: 1.0,
            flaggedSegmentIds: [],
            flaggedSegmentIdsJson: "[]",
            createdAt: "2026-01-01T00:00:00.000Z"
        )
        let detail = RecordingDetailRecord(
            id: "rec1",
            title: "Sample Export",
            status: "ready",
            transcriptionEngine: "apple_speech",
            activeAudioAssetId: nil,
            activeRevisionId: "rev1",
            spectrogramPath: nil,
            hasAudio: false,
            hasSpectrogram: false,
            totalDurationMs: 75000,
            isStitched: false,
            errorMessage: nil,
            createdAt: "2026-01-01T00:00:00.000Z",
            updatedAt: "2026-01-01T00:00:00.000Z",
            archived: false,
            audioAsset: nil,
            clips: [],
            segments: [seg],
            revisions: [editedRev],
            activeRevision: editedRev,
            rawText: "raw transcript line",
            activeText: "Edited transcript line."
        )

        let activeWithTs = ExportService.formatRecordingPlaintext(detail, version: "active", includeTimestamps: true)
        XCTAssertTrue(activeWithTs.contains("Title: Sample Export"))
        XCTAssertTrue(activeWithTs.contains("Duration: 1:15"))
        XCTAssertTrue(activeWithTs.contains("Version: Edited"))
        XCTAssertTrue(activeWithTs.contains("[01:05] Edited transcript line."))

        let rawNoTs = ExportService.formatRecordingPlaintext(detail, version: "raw", includeTimestamps: false)
        XCTAssertTrue(rawNoTs.contains("Version: Raw"))
        XCTAssertTrue(rawNoTs.contains("raw transcript line"))
        XCTAssertFalse(rawNoTs.contains("[01:05]"))

        // MIME building (plain text + multipart .txt attachment, no audio attachments)
        let plainMime = try SmtpClient.buildMimeMessage(
            fromEmail: "sender@example.com",
            toEmail: "recipient@example.com",
            subject: "Transcript",
            bodyText: activeWithTs,
            attachmentFilename: nil
        )
        let plainStr = String(decoding: plainMime, as: UTF8.self)
        XCTAssertTrue(plainStr.contains("Content-Type: text/plain; charset=\"utf-8\""))
        XCTAssertFalse(plainStr.contains("multipart/mixed"))

        let attachedMime = try SmtpClient.buildMimeMessage(
            fromEmail: "sender@example.com",
            toEmail: "recipient@example.com",
            subject: "Transcript",
            bodyText: activeWithTs,
            attachmentFilename: "sample_export.txt"
        )
        let attachedStr = String(decoding: attachedMime, as: UTF8.self)
        XCTAssertTrue(attachedStr.contains("multipart/mixed"))
        XCTAssertTrue(attachedStr.contains("filename=\"sample_export.txt\""))
        XCTAssertFalse(attachedStr.lowercased().contains("audio/"))

        // Non-.txt attachments are rejected
        XCTAssertThrowsError(try SmtpClient.buildMimeMessage(
            fromEmail: "sender@example.com",
            toEmail: "recipient@example.com",
            subject: "Bad",
            bodyText: "body",
            attachmentFilename: "recording.wav"
        ))

        // Dot stuffing
        let stuffed = SmtpClient.dotStuff(Data("line1\n.hidden\r\n..double\n".utf8))
        XCTAssertEqual(String(decoding: stuffed, as: UTF8.self), "line1\r\n..hidden\r\n...double\r\n")

        // CRLF header injection guard
        XCTAssertThrowsError(try SmtpClient.validateNoCRLF("bad\r\nBcc: evil@example.com", fieldName: "subject"))
        XCTAssertThrowsError(try SmtpClient.validateNoCRLF("bad\nheader", fieldName: "toEmail"))
        XCTAssertNoThrow(try SmtpClient.validateNoCRLF("clean@example.com", fieldName: "toEmail"))
    }

    // MARK: - 6. Pause/Resume State, File Protection & Phase 5.5 Settings

    func testPauseResumeAndFileProtectionHelpers() async throws {
        let protectedDir = tempDir.appendingPathComponent("protected_dir", isDirectory: true)
        try FileManager.default.createDirectory(at: protectedDir, withIntermediateDirectories: true)
        let protectedWav = protectedDir.appendingPathComponent("sample.wav")
        _ = try makeSineBurstWav(url: protectedWav)

        XCTAssertNoThrow(AudioRecorderService.applyBackgroundReadableFileProtection(to: protectedDir))
        XCTAssertNoThrow(AudioRecorderService.applyBackgroundReadableFileProtection(to: protectedWav))
        XCTAssertTrue(FileManager.default.fileExists(atPath: protectedDir.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: protectedWav.path))

        let recorder = AudioRecorderService(outputURL: protectedWav)
        XCTAssertFalse(recorder.isRecording)
        XCTAssertFalse(recorder.isPaused)
        XCTAssertEqual(recorder.currentElapsedMs, 0)
        XCTAssertEqual(recorder.currentChunkIndex, 1)

        let state = recorder.currentState()
        XCTAssertEqual(state.elapsedMs, 0)
        XCTAssertFalse(state.isPaused)
        XCTAssertEqual(state.chunkIndex, 1)
        XCTAssertEqual(state.writeErrorCount, 0)

        let core = try OpenPlaudCoreService(
            baseURL: tempDir.appendingPathComponent("settings_p55"),
            userDefaults: userDefaults,
            keychain: keychain
        )
        defer {
            core.rollingBufferService.stop()
        }

        XCTAssertEqual(core.autoChunkSeconds, 480)
        XCTAssertFalse(core.rollingBufferEnabled)
        XCTAssertTrue(core.hybridUncertaintyRouting)

        let initialSettings = await core.getSettings()
        XCTAssertEqual(initialSettings["auto_chunk_seconds"] as? Int, 480)
        XCTAssertEqual(initialSettings["rolling_buffer_enabled"] as? Bool, false)
        XCTAssertEqual(initialSettings["hybrid_uncertainty_routing"] as? Bool, true)

        let updated = try await core.updateSettings([
            "auto_chunk_seconds": 300,
            "rolling_buffer_enabled": true,
            "hybrid_uncertainty_routing": false
        ])
        XCTAssertEqual(updated["auto_chunk_seconds"] as? Int, 300)
        XCTAssertEqual(updated["rolling_buffer_enabled"] as? Bool, true)
        XCTAssertEqual(updated["hybrid_uncertainty_routing"] as? Bool, false)
        XCTAssertEqual(core.autoChunkSeconds, 300)
        XCTAssertTrue(core.rollingBufferEnabled)
        XCTAssertFalse(core.hybridUncertaintyRouting)

        // Verify persistence across a new OpenPlaudCoreService instance sharing UserDefaults.
        let reloadedCore = try OpenPlaudCoreService(
            baseURL: tempDir.appendingPathComponent("settings_p55"),
            userDefaults: userDefaults,
            keychain: keychain
        )
        XCTAssertEqual(reloadedCore.autoChunkSeconds, 300)
        XCTAssertTrue(reloadedCore.rollingBufferEnabled)
        XCTAssertFalse(reloadedCore.hybridUncertaintyRouting)

        // Negative auto_chunk_seconds must be rejected and leave persisted value unchanged.
        do {
            _ = try await core.updateSettings(["auto_chunk_seconds": -1])
            XCTFail("Expected negative auto_chunk_seconds to throw OpenPlaudError.invalidArgument.")
        } catch OpenPlaudError.invalidArgument {
            // Expected.
        }
        XCTAssertEqual(core.autoChunkSeconds, 300)

        let reset = try await core.updateSettings(["rolling_buffer_enabled": false])
        XCTAssertEqual(reset["rolling_buffer_enabled"] as? Bool, false)
        XCTAssertFalse(core.rollingBufferService.isArmed)
    }

    // MARK: - 7. PCM Ring Buffer Wrap-Around & Commit

    func testPCMRingBufferWrapAroundAndCommit() throws {
        let sampleRate = 16000
        let capacitySamples = 30 * sampleRate
        let ring = PCMRingBuffer(capacitySamples: capacitySamples, sampleRate: sampleRate)

        var expected = [Int16]()
        expected.reserveCapacity(capacitySamples)

        for sec in 0..<45 {
            var chunk = [Int16](repeating: 0, count: sampleRate)
            for i in 0..<sampleRate {
                chunk[i] = Int16(sec * 100 + (i % 50))
            }
            ring.append(chunk)
            if sec >= 15 {
                expected.append(contentsOf: chunk)
            }
        }

        XCTAssertEqual(ring.bufferedSampleCount, capacitySamples)
        XCTAssertEqual(ring.bufferedDurationMs, 30000)

        let snapshot = ring.snapshotSamples()
        XCTAssertEqual(snapshot.count, capacitySamples)
        XCTAssertEqual(snapshot, expected)

        let commitURL = tempDir.appendingPathComponent("ring_commit.wav")
        let wavInfo = try ring.commitToWav(destURL: commitURL, clearAfterCommit: true)
        XCTAssertEqual(wavInfo.durationMs, 30000)
        XCTAssertEqual(wavInfo.sampleRate, sampleRate)
        XCTAssertEqual(wavInfo.frames, capacitySamples)

        let readBack = try SpectrogramDSP.readInt16Samples(url: commitURL)
        XCTAssertEqual(readBack.sampleRate, sampleRate)
        XCTAssertEqual(readBack.samples, expected)
        XCTAssertEqual(ring.bufferedSampleCount, 0)
        XCTAssertEqual(ring.bufferedDurationMs, 0)
    }

    // MARK: - 8. Auto-Chunk Rollover Creates Sequential Parts

    func testAutoChunkRolloverCreatesSequentialParts() throws {
        let core = try OpenPlaudCoreService(
            baseURL: tempDir.appendingPathComponent("chunk_rollover_test"),
            userDefaults: userDefaults,
            keychain: keychain
        )
        XCTAssertTrue(core.autoDiscardAudio)

        core.transcribeOverride = { _, durationMs, _ in
            [
                SegmentResultItem(
                    startMs: 0,
                    endMs: max(100, durationMs),
                    text: "Sequential rollover chunk transcript.",
                    pauseBeforeMs: 0,
                    words: [
                        WordResultItem(
                            word: "Sequential",
                            startMs: 0,
                            endMs: 300,
                            confidence: 0.99,
                            timingSource: "earlybird_stream"
                        ),
                        WordResultItem(
                            word: "rollover",
                            startMs: 300,
                            endMs: 650,
                            confidence: 0.98,
                            timingSource: "earlybird_stream"
                        )
                    ]
                )
            ]
        }

        let initial = try core.db.createRecording(
            title: "Long Session",
            transcriptionEngine: "apple_speech",
            status: "recording"
        )
        let chunkWavURL = core.audioDir.appendingPathComponent("\(newOpenPlaudID()).wav")
        let wavInfo = try makeSineBurstWav(url: chunkWavURL)

        let result = try core.simulateChunkRolloverForTest(
            recordingId: initial.id,
            completedWav: wavInfo,
            chunkIndex: 1,
            runSync: true
        )

        XCTAssertEqual(result.completed.id, initial.id)
        XCTAssertEqual(result.completed.title, "Long Session (Part 1)")
        XCTAssertEqual(result.completed.status, "ready")
        XCTAssertTrue(result.completed.hasSpectrogram)
        XCTAssertFalse(result.completed.hasAudio)
        XCTAssertFalse(result.completed.rawText.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: chunkWavURL.path))

        XCTAssertEqual(result.next.title, "Long Session (Part 2)")
        XCTAssertEqual(result.next.status, "recording")
        XCTAssertNotEqual(result.next.id, result.completed.id)
    }

    // MARK: - 9. Earlybird Safetensors Unpacker, Tokenizer & Math Primitives

    func testEarlybirdSafetensorsUnpackerTokenizerAndMath() throws {
        // Build synthetic earlybird.safetensors with F16, 4-bit, and 8-bit tensors.
        func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func appendFloat32LE(_ value: Float, to data: inout Data) {
            appendLE(value.bitPattern, to: &data)
        }

        var rawPayload = Data()

        let fp16Start = rawPayload.count
        appendLE(UInt16(0x3C00), to: &rawPayload) // 1.0
        appendLE(UInt16(0xC100), to: &rawPayload) // -2.5
        let fp16End = rawPayload.count

        // 4-bit codes [0, 1, 2, 15] -> low nibble first: byte0=0x10, byte1=0xF2
        let q4qStart = rawPayload.count
        rawPayload.append(contentsOf: [0x10, 0xF2])
        let q4qEnd = rawPayload.count

        let q4sStart = rawPayload.count
        appendFloat32LE(0.5, to: &rawPayload)
        let q4sEnd = rawPayload.count

        let q4zStart = rawPayload.count
        appendFloat32LE(-1.0, to: &rawPayload)
        let q4zEnd = rawPayload.count

        // 8-bit codes [0, 10, 20, 255]
        let q8qStart = rawPayload.count
        rawPayload.append(contentsOf: [0, 10, 20, 255])
        let q8qEnd = rawPayload.count

        let q8sStart = rawPayload.count
        appendFloat32LE(0.25, to: &rawPayload)
        let q8sEnd = rawPayload.count

        let q8zStart = rawPayload.count
        appendFloat32LE(1.0, to: &rawPayload)
        let q8zEnd = rawPayload.count

        let earlybirdMeta: [String: Any] = [
            "fp16_vec": ["bits": 16, "shape": [2]],
            "q4_mat": ["bits": 4, "shape": [1, 4], "n": 4, "group": 128, "codes": 4],
            "q8_mat": ["bits": 8, "shape": [1, 4], "n": 4, "group": 128, "codes": 4]
        ]
        let earlybirdMetaJson = String(
            decoding: try JSONSerialization.data(withJSONObject: earlybirdMeta, options: [.sortedKeys]),
            as: UTF8.self
        )
        let headerObj: [String: Any] = [
            "__metadata__": ["earlybird": earlybirdMetaJson],
            "fp16_vec": ["dtype": "F16", "shape": [2], "data_offsets": [fp16Start, fp16End]],
            "q4_mat.q": ["dtype": "U8", "shape": [2], "data_offsets": [q4qStart, q4qEnd]],
            "q4_mat.s": ["dtype": "F32", "shape": [1, 1], "data_offsets": [q4sStart, q4sEnd]],
            "q4_mat.z": ["dtype": "F32", "shape": [1, 1], "data_offsets": [q4zStart, q4zEnd]],
            "q8_mat.q": ["dtype": "U8", "shape": [1, 4], "data_offsets": [q8qStart, q8qEnd]],
            "q8_mat.s": ["dtype": "F32", "shape": [1, 1], "data_offsets": [q8sStart, q8sEnd]],
            "q8_mat.z": ["dtype": "F32", "shape": [1, 1], "data_offsets": [q8zStart, q8zEnd]]
        ]
        let headerData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])

        var safetensorsData = Data()
        appendLE(UInt64(headerData.count), to: &safetensorsData)
        safetensorsData.append(headerData)
        safetensorsData.append(rawPayload)

        let stURL = tempDir.appendingPathComponent("earlybird.safetensors")
        try safetensorsData.write(to: stURL)

        let unpacked = try EarlybirdMath.unpackEarlybirdSafetensors(at: stURL)
        let fp16Tensor = try XCTUnwrap(unpacked["fp16_vec"])
        XCTAssertEqual(fp16Tensor.shape, [2])
        XCTAssertEqual(fp16Tensor.data.count, 2)
        XCTAssertEqual(fp16Tensor.data[0], 1.0, accuracy: 1e-4)
        XCTAssertEqual(fp16Tensor.data[1], -2.5, accuracy: 1e-4)

        let q4Tensor = try XCTUnwrap(unpacked["q4_mat"])
        XCTAssertEqual(q4Tensor.shape, [1, 4])
        let q4Expected: [Float] = [-1.0, -0.5, 0.0, 6.5]
        XCTAssertEqual(q4Tensor.data.count, q4Expected.count)
        for (actual, exp) in zip(q4Tensor.data, q4Expected) {
            XCTAssertEqual(actual, exp, accuracy: 1e-4)
        }

        let q8Tensor = try XCTUnwrap(unpacked["q8_mat"])
        XCTAssertEqual(q8Tensor.shape, [1, 4])
        let q8Expected: [Float] = [1.0, 3.5, 6.0, 64.75]
        XCTAssertEqual(q8Tensor.data.count, q8Expected.count)
        for (actual, exp) in zip(q8Tensor.data, q8Expected) {
            XCTAssertEqual(actual, exp, accuracy: 1e-4)
        }

        // Minimal synthetic tokenizer.json verification.
        let tokObj: [String: Any] = [
            "added_tokens": [
                ["id": 0, "content": "<unk>", "special": true],
                ["id": 1, "content": "<s>", "special": true],
                ["id": 2, "content": "</s>", "special": true]
            ],
            "model": [
                "vocab": [
                    ["<unk>", 0.0],
                    ["<s>", 0.0],
                    ["</s>", 0.0],
                    ["\u{2581}hello", 0.0],
                    ["\u{2581}don", 0.0],
                    ["<0xE2>", 0.0],
                    ["<0x80>", 0.0],
                    ["<0x99>", 0.0],
                    ["t", 0.0],
                    ["\u{2581}world", 0.0]
                ]
            ]
        ]
        let tokURL = tempDir.appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: tokObj).write(to: tokURL)

        let tokenizer = try EarlybirdTokenizer(tokenizerURL: tokURL)
        XCTAssertTrue(tokenizer.isWordStart(3))
        XCTAssertFalse(tokenizer.isWordStart(8))
        XCTAssertEqual(tokenizer.decodeTokens([1, 3, 4, 5, 6, 7, 8, 9, 2]), "hello don\u{2019}t world")

        let grouped = tokenizer.groupTokensIntoWords(
            ids: [3, 4, 5, 6, 7, 8, 9],
            probs: [0.9, 0.8, 0.9, 0.9, 0.9, 0.5, 0.7],
            segStartMs: 0,
            segEndMs: 3000
        )
        XCTAssertEqual(grouped.count, 3)
        XCTAssertEqual(grouped[0].word, "hello")
        XCTAssertEqual(grouped[0].confidence, 0.9, accuracy: 1e-5)
        XCTAssertEqual(grouped[1].word, "don\u{2019}t")
        XCTAssertEqual(grouped[1].confidence, 0.8 * 0.9 * 0.9 * 0.9 * 0.5, accuracy: 1e-5)
        XCTAssertEqual(grouped[2].word, "world")
        XCTAssertEqual(grouped[2].confidence, 0.7, accuracy: 1e-5)

        // Analytical math primitives.
        let cmvnOut = EarlybirdMath.cmvn([1.0, 2.0, 3.0, 4.0])
        let cmvnMean = cmvnOut.reduce(0, +) / Float(cmvnOut.count)
        let cmvnRms = sqrtf(cmvnOut.map { $0 * $0 }.reduce(0, +) / Float(cmvnOut.count))
        XCTAssertEqual(cmvnMean, 0.0, accuracy: 1e-5)
        XCTAssertEqual(cmvnRms, 1.0, accuracy: 1e-4)

        let asinhOut = EarlybirdMath.asinhCompress([0.0, 1.0], logK: logf(2.0))
        XCTAssertEqual(asinhOut[0], 0.0, accuracy: 1e-5)
        XCTAssertEqual(asinhOut[1], asinhf(2.0), accuracy: 1e-5)

        let lnUnit = EarlybirdMath.layerNorm([1.0, 3.0], weight: [0.5, 0.5], unitOffset: true, eps: 0.0)
        XCTAssertEqual(lnUnit[0], -1.5, accuracy: 1e-5)
        XCTAssertEqual(lnUnit[1], 1.5, accuracy: 1e-5)
        let lnStd = EarlybirdMath.layerNorm([1.0, 3.0], weight: [0.5, 0.5], unitOffset: false, eps: 0.0)
        XCTAssertEqual(lnStd[0], -0.5, accuracy: 1e-5)
        XCTAssertEqual(lnStd[1], 0.5, accuracy: 1e-5)

        XCTAssertEqual(EarlybirdMath.gelu([0.0])[0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(EarlybirdMath.silu([0.0])[0], 0.0, accuracy: 1e-6)

        let swigluOut = EarlybirdMath.swiglu([3.0, -2.0, 0.0, 2.0])
        let expectedSilu2: Float = 2.0 / (1.0 + expf(-2.0))
        XCTAssertEqual(swigluOut.count, 2)
        XCTAssertEqual(swigluOut[0], 0.0, accuracy: 1e-5)
        XCTAssertEqual(swigluOut[1], expectedSilu2 * -2.0, accuracy: 1e-5)

        let headVec: [Float] = (0..<40).map { Float($0 + 1) * 0.1 }
        let invFreq = EarlybirdMath.computeInvFreq(headDim: 40, partialRotaryFactor: 0.8, ropeTheta: 10000.0)
        XCTAssertEqual(invFreq.count, 16)
        let rotated = EarlybirdMath.applyPartialRoPE(headVec, pos: 5, invFreq: invFreq)
        let angle0 = 5.0 * invFreq[0]
        XCTAssertEqual(rotated[0], headVec[0] * cosf(angle0) - headVec[1] * sinf(angle0), accuracy: 1e-5)
        XCTAssertEqual(rotated[1], headVec[1] * cosf(angle0) + headVec[0] * sinf(angle0), accuracy: 1e-5)
        XCTAssertNotEqual(rotated[0], headVec[0])
        for d in 32..<40 {
            XCTAssertEqual(rotated[d], headVec[d])
        }
    }

    // MARK: - 10. Hybrid Uncertainty Span Extraction & Merging

    func testHybridUncertaintySpanExtractionAndMerging() {
        let highConfSeg = SegmentResultItem(
            startMs: 0,
            endMs: 2000,
            text: "Clear confident speech",
            pauseBeforeMs: 0,
            words: [
                WordResultItem(word: "Clear", startMs: 0, endMs: 500, confidence: 0.95, timingSource: "earlybird_stream"),
                WordResultItem(word: "confident", startMs: 500, endMs: 1200, confidence: 0.88, timingSource: "earlybird_stream"),
                WordResultItem(word: "speech", startMs: 1200, endMs: 2000, confidence: 0.85, timingSource: "earlybird_stream")
            ]
        )
        XCTAssertTrue(HybridASRCoordinator.extractUncertainSpans(segments: [highConfSeg]).isEmpty)

        let mixedSeg = SegmentResultItem(
            startMs: 0,
            endMs: 5000,
            text: "Start maybe unclear middle end",
            pauseBeforeMs: 0,
            words: [
                WordResultItem(word: "Start", startMs: 0, endMs: 500, confidence: 0.95, timingSource: "earlybird_stream"),
                WordResultItem(word: "maybe", startMs: 1000, endMs: 1200, confidence: 0.42, timingSource: "earlybird_stream"),
                WordResultItem(word: "unclear", startMs: 1500, endMs: 1800, confidence: 0.55, timingSource: "earlybird_stream"),
                WordResultItem(word: "middle", startMs: 2500, endMs: 3000, confidence: 0.92, timingSource: "earlybird_stream"),
                WordResultItem(word: "end", startMs: 4200, endMs: 4600, confidence: 0.30, timingSource: "earlybird_stream")
            ]
        )

        let spans = HybridASRCoordinator.extractUncertainSpans(segments: [highConfSeg, mixedSeg])
        XCTAssertEqual(spans.count, 2)
        XCTAssertEqual(spans[0], HybridASRCoordinator.UncertainSpan(segmentIndex: 1, startMs: 600, endMs: 2200))
        XCTAssertEqual(spans[1], HybridASRCoordinator.UncertainSpan(segmentIndex: 1, startMs: 3800, endMs: 5000))
    }

    // MARK: - 11. Long Pauses Merge Into Single Continuous Segment & Polish Chunking

    func testLongPausesMergeIntoSingleContinuousSegment() {
        let words = [
            WordResultItem(word: "Opening", startMs: 0, endMs: 1000, confidence: 0.99, timingSource: "earlybird_stream"),
            WordResultItem(word: "statement", startMs: 1000, endMs: 2000, confidence: 0.98, timingSource: "earlybird_stream"),
            WordResultItem(word: "after", startMs: 7000, endMs: 8500, confidence: 0.97, timingSource: "earlybird_stream"),
            WordResultItem(word: "pause", startMs: 8500, endMs: 9500, confidence: 0.96, timingSource: "earlybird_stream"),
            WordResultItem(word: "closing", startMs: 17500, endMs: 18500, confidence: 0.95, timingSource: "earlybird_stream")
        ]

        let segments = SpeechService.groupWordsIntoSegments(words, durationMs: 20000)
        XCTAssertEqual(segments.count, 1)
        XCTAssertEqual(segments[0].startMs, 0)
        XCTAssertEqual(segments[0].endMs, 18500)
        XCTAssertEqual(segments[0].pauseBeforeMs, 0)
        XCTAssertEqual(segments[0].words.count, words.count)
        XCTAssertEqual(segments[0].words.first?.startMs, 0)
        XCTAssertEqual(segments[0].words.last?.endMs, 18500)
        XCTAssertEqual(segments[0].words, words)
        XCTAssertEqual(segments[0].text, "Opening statement after pause closing")

        // Short 20-word input returns 1 chunk equal to trimmed input.
        let shortWords = (1...20).map { "word\($0)" }.joined(separator: " ")
        let shortChunks = AppleFoundationRefinementProvider.splitIntoSentenceChunks("  \(shortWords)  ")
        XCTAssertEqual(shortChunks, [shortWords])

        // Long 1,500-word punctuated input stays <= 650 words per chunk with zero words dropped/duplicated.
        var punctuatedSentences: [String] = []
        var expectedPunctuatedWords: [String] = []
        for sIdx in 0..<100 {
            var sentenceWords: [String] = []
            for wIdx in 0..<15 {
                let tok = wIdx == 14 ? "w\(sIdx)_\(wIdx)." : "w\(sIdx)_\(wIdx)"
                sentenceWords.append(tok)
                expectedPunctuatedWords.append(tok)
            }
            punctuatedSentences.append(sentenceWords.joined(separator: " "))
        }
        let punctuatedText = punctuatedSentences.joined(separator: " ")
        let punctuatedChunks = AppleFoundationRefinementProvider.splitIntoSentenceChunks(
            punctuatedText,
            maxWordsPerChunk: 650
        )
        XCTAssertGreaterThan(punctuatedChunks.count, 1)
        for chunk in punctuatedChunks {
            let count = chunk.split(whereSeparator: { $0.isWhitespace }).count
            XCTAssertGreaterThan(count, 0)
            XCTAssertLessThanOrEqual(count, 650)
        }
        let rejoinedPunctuatedWords = punctuatedChunks
            .joined(separator: " ")
            .split(whereSeparator: { $0.isWhitespace })
            .map(String.init)
        XCTAssertEqual(rejoinedPunctuatedWords, expectedPunctuatedWords)

        // Long 1,500-word unpunctuated monologue splits on whitespace with <= 650 words per chunk and zero loss.
        let unpunctuatedWords = (0..<1500).map { "token\($0)" }
        let unpunctuatedText = unpunctuatedWords.joined(separator: " ")
        let unpunctuatedChunks = AppleFoundationRefinementProvider.splitIntoSentenceChunks(
            unpunctuatedText,
            maxWordsPerChunk: 650
        )
        XCTAssertEqual(unpunctuatedChunks.count, 3)
        for chunk in unpunctuatedChunks {
            let count = chunk.split(whereSeparator: { $0.isWhitespace }).count
            XCTAssertGreaterThan(count, 0)
            XCTAssertLessThanOrEqual(count, 650)
        }
        let rejoinedUnpunctuatedWords = unpunctuatedChunks
            .joined(separator: " ")
            .split(whereSeparator: { $0.isWhitespace })
            .map(String.init)
        XCTAssertEqual(rejoinedUnpunctuatedWords, unpunctuatedWords)
    }

    // MARK: - 12. Bluetooth Mic Audio Session Config & Settings Persistence

    func testBluetoothMicAudioSessionConfigAndSettingsPersistence() async throws {
        #if os(iOS)
        let builtInConfig = AudioRecorderService.resolvedAudioSessionConfig(useBluetoothMic: false)
        XCTAssertEqual(builtInConfig.mode, .measurement)
        XCTAssertFalse(builtInConfig.options.contains(.allowBluetoothHFP))
        XCTAssertTrue(builtInConfig.preferBuiltInMic)
        if #available(iOS 26.0, *) {
            XCTAssertFalse(builtInConfig.options.contains(.bluetoothHighQualityRecording))
        }

        let bluetoothConfig = AudioRecorderService.resolvedAudioSessionConfig(useBluetoothMic: true)
        XCTAssertEqual(bluetoothConfig.mode, .default)
        XCTAssertTrue(bluetoothConfig.options.contains(.allowBluetoothHFP))
        XCTAssertFalse(bluetoothConfig.preferBuiltInMic)
        if #available(iOS 26.0, *) {
            XCTAssertTrue(bluetoothConfig.options.contains(.bluetoothHighQualityRecording))
        }
        #endif

        let baseURL = tempDir.appendingPathComponent("bt_settings_test")
        let core = try OpenPlaudCoreService(
            baseURL: baseURL,
            userDefaults: userDefaults,
            keychain: keychain
        )
        defer {
            core.rollingBufferService.stop()
        }

        XCTAssertFalse(core.useBluetoothMic)
        let initial = await core.getSettings()
        XCTAssertEqual(initial["use_bluetooth_mic"] as? Bool, false)

        let updated = try await core.updateSettings(["use_bluetooth_mic": true])
        XCTAssertEqual(updated["use_bluetooth_mic"] as? Bool, true)
        XCTAssertTrue(core.useBluetoothMic)

        let reloaded = try OpenPlaudCoreService(
            baseURL: baseURL,
            userDefaults: userDefaults,
            keychain: keychain
        )
        XCTAssertTrue(reloaded.useBluetoothMic)
    }

    // MARK: - 13. Database Migration Supports Apple Dictation Engine

    func testDatabaseMigrationSupportsAppleDictationEngine() throws {
        let legacyURL = tempDir.appendingPathComponent("legacy_openplaud.db")
        var rawDB: OpaquePointer?
        XCTAssertEqual(sqlite3_open(legacyURL.path, &rawDB), SQLITE_OK)
        guard let handle = rawDB else {
            XCTFail("Failed to open legacy SQLite database.")
            return
        }

        let legacySQL = """
        PRAGMA foreign_keys = ON;
        CREATE TABLE audio_assets (
            id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            sample_rate INTEGER NOT NULL DEFAULT 16000,
            channels INTEGER NOT NULL DEFAULT 1,
            duration_ms INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            audio_discarded INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE recordings (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('recording','transcribing','ready','error')),
            transcription_engine TEXT NOT NULL CHECK(transcription_engine IN ('earlybird','google_agy','apple_speech')),
            active_audio_asset_id TEXT REFERENCES audio_assets(id),
            spectrogram_path TEXT,
            active_revision_id TEXT,
            total_duration_ms INTEGER NOT NULL DEFAULT 0,
            is_stitched INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE recording_clips (
            id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            order_index INTEGER NOT NULL,
            source_asset_id TEXT NOT NULL REFERENCES audio_assets(id),
            source_start_ms INTEGER NOT NULL,
            source_end_ms INTEGER NOT NULL,
            timeline_start_ms INTEGER NOT NULL,
            timeline_end_ms INTEGER NOT NULL,
            source_recording_id TEXT
        );
        CREATE TABLE transcript_segments (
            id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            clip_id TEXT NOT NULL REFERENCES recording_clips(id) ON DELETE CASCADE,
            order_index INTEGER NOT NULL,
            start_ms INTEGER NOT NULL,
            end_ms INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            pause_before_ms INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE transcript_words (
            id TEXT PRIMARY KEY,
            segment_id TEXT NOT NULL REFERENCES transcript_segments(id) ON DELETE CASCADE,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            order_index INTEGER NOT NULL,
            word TEXT NOT NULL,
            start_ms INTEGER NOT NULL,
            end_ms INTEGER NOT NULL,
            confidence REAL NOT NULL DEFAULT 1.0,
            timing_source TEXT NOT NULL CHECK(timing_source IN ('earlybird_stream','vad_interpolated'))
        );
        CREATE TABLE refinement_revisions (
            id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            provider TEXT NOT NULL CHECK(provider IN ('stub','google_agy','local_llm','apple_foundation','manual')),
            model_name TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            parent_revision_id TEXT,
            segment_map_json TEXT NOT NULL,
            full_refined_text TEXT NOT NULL,
            retention_score REAL NOT NULL DEFAULT 1.0,
            flagged_segment_ids_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );

        INSERT INTO audio_assets (id, file_path, sample_rate, channels, duration_ms, sha256, audio_discarded, created_at)
        VALUES ('asset-1', '/tmp/legacy.wav', 16000, 1, 2000, 'abc123', 0, '2026-01-01T00:00:00.000Z');
        INSERT INTO recordings (
            id, title, status, transcription_engine, active_audio_asset_id,
            spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
            error_message, created_at, updated_at, archived
        )
        VALUES (
            'rec-1', 'Legacy Recording', 'ready', 'apple_speech', 'asset-1',
            NULL, 'rev-1', 2000, 0,
            NULL, '2026-01-01T00:00:00.000Z', '2026-01-01T00:00:00.000Z', 0
        );
        INSERT INTO recording_clips (
            id, recording_id, order_index, source_asset_id, source_start_ms,
            source_end_ms, timeline_start_ms, timeline_end_ms, source_recording_id
        )
        VALUES ('clip-1', 'rec-1', 0, 'asset-1', 0, 2000, 0, 2000, NULL);
        INSERT INTO transcript_segments (
            id, recording_id, clip_id, order_index, start_ms, end_ms, raw_text, pause_before_ms
        )
        VALUES ('seg-1', 'rec-1', 'clip-1', 0, 0, 2000, 'hello world', 0);
        INSERT INTO transcript_words (
            id, segment_id, recording_id, order_index, word, start_ms, end_ms, confidence, timing_source
        )
        VALUES ('word-1', 'seg-1', 'rec-1', 0, 'hello', 0, 900, 0.99, 'earlybird_stream');
        INSERT INTO refinement_revisions (
            id, recording_id, provider, model_name, prompt_version, parent_revision_id,
            segment_map_json, full_refined_text, retention_score, flagged_segment_ids_json, created_at
        )
        VALUES (
            'rev-1', 'rec-1', 'manual', 'user', 'manual_v1', NULL,
            '{"seg-1":"Hello world."}', 'Hello world.', 1.0, '[]', '2026-01-01T00:00:00.000Z'
        );
        """

        var errMsg: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(handle, legacySQL, nil, nil, &errMsg)
        if let errMsg = errMsg {
            let msg = String(cString: errMsg)
            sqlite3_free(errMsg)
            sqlite3_close(handle)
            XCTFail("Failed to seed legacy DB: \(msg)")
            return
        }
        XCTAssertEqual(rc, SQLITE_OK)
        sqlite3_close(handle)

        let migratedDB = try RecordingDatabase(dbURL: legacyURL)
        let legacyDetail = try XCTUnwrap(migratedDB.getRecordingDetail(id: "rec-1"))
        XCTAssertEqual(legacyDetail.title, "Legacy Recording")
        XCTAssertEqual(legacyDetail.transcriptionEngine, "apple_speech")
        XCTAssertEqual(legacyDetail.clips.count, 1)
        XCTAssertEqual(legacyDetail.clips.first?.id, "clip-1")
        XCTAssertEqual(legacyDetail.segments.count, 1)
        XCTAssertEqual(legacyDetail.segments.first?.id, "seg-1")
        XCTAssertEqual(legacyDetail.segments.first?.words.count, 1)
        XCTAssertEqual(legacyDetail.segments.first?.words.first?.id, "word-1")
        XCTAssertEqual(legacyDetail.revisions.count, 1)
        XCTAssertEqual(legacyDetail.revisions.first?.id, "rev-1")
        XCTAssertEqual(legacyDetail.activeRevisionId, "rev-1")

        let dictationRec = try migratedDB.createRecording(
            title: "Dictation Note",
            transcriptionEngine: "apple_dictation",
            status: "ready"
        )
        XCTAssertEqual(dictationRec.transcriptionEngine, "apple_dictation")
        let dictationReadBack = try XCTUnwrap(migratedDB.getRecordingDetail(id: dictationRec.id))
        XCTAssertEqual(dictationReadBack.transcriptionEngine, "apple_dictation")
    }

    // MARK: - 14. Personal Dictionary Parsing, Persistence & Prompt Injection

    func testPersonalDictionaryParsingPersistenceAndPromptInjection() async throws {
        let tooLong = String(repeating: "x", count: PersonalDictionaryParser.maxTermLength + 1)
        let rawInput = "  OpenPlaud, Earlybird\r\nopenplaud\n\u{0007}CoreML\u{001B}, , \(tooLong),   SwiftUI  "
        let parsed = PersonalDictionaryParser.parse(rawInput)
        XCTAssertEqual(parsed, ["OpenPlaud", "Earlybird", "CoreML", "SwiftUI"])

        var manyTerms = (0..<115).map { "Term\($0)" }
        manyTerms.insert("term0", at: 50)
        let capped = PersonalDictionaryParser.parse(manyTerms.joined(separator: "\n"))
        XCTAssertEqual(capped.count, PersonalDictionaryParser.maxTerms)
        XCTAssertEqual(capped.first, "Term0")
        XCTAssertEqual(capped.last, "Term99")

        let serialized = PersonalDictionaryParser.serialize(["  Alpha ", "alpha", "Beta, Gamma", "", tooLong])
        XCTAssertEqual(serialized, "Alpha\nBeta\nGamma")

        let emptyInstructions = AppleFoundationRefinementProvider.buildInstructions(customTerms: [])
        XCTAssertFalse(emptyInstructions.contains("Personal dictionary"))

        let dictInstructions = AppleFoundationRefinementProvider.buildInstructions(customTerms: ["OpenPlaud", "Earlybird"])
        XCTAssertTrue(dictInstructions.contains("Personal dictionary"))
        XCTAssertTrue(dictInstructions.contains("OpenPlaud, Earlybird"))

        let baseURL = tempDir.appendingPathComponent("dict_settings_test")
        let core = try OpenPlaudCoreService(
            baseURL: baseURL,
            userDefaults: userDefaults,
            keychain: keychain
        )

        XCTAssertEqual(core.personalDictionary, "")
        XCTAssertTrue(core.personalDictionaryTerms.isEmpty)

        let updated = try await core.updateSettings(["personal_dictionary": rawInput])
        XCTAssertEqual(updated["personal_dictionary"] as? String, "OpenPlaud\nEarlybird\nCoreML\nSwiftUI")
        XCTAssertEqual(core.personalDictionaryTerms, ["OpenPlaud", "Earlybird", "CoreML", "SwiftUI"])

        let reloaded = try OpenPlaudCoreService(
            baseURL: baseURL,
            userDefaults: userDefaults,
            keychain: keychain
        )
        XCTAssertEqual(reloaded.personalDictionary, "OpenPlaud\nEarlybird\nCoreML\nSwiftUI")
        XCTAssertEqual(reloaded.personalDictionaryTerms, ["OpenPlaud", "Earlybird", "CoreML", "SwiftUI"])

        let cleared = try await reloaded.updateSettings(["personal_dictionary": ""])
        XCTAssertEqual(cleared["personal_dictionary"] as? String, "")
        XCTAssertTrue(reloaded.personalDictionaryTerms.isEmpty)
    }

    // MARK: - 15. Stitch Retains Recording Titles in Raw, Words, Revisions & Polish

    func testStitchRetainsRecordingTitlesInRawWordsRevisionsAndPolish() async throws {
        let core = try OpenPlaudCoreService(
            baseURL: tempDir.appendingPathComponent("stitch_titles_test"),
            userDefaults: userDefaults,
            keychain: keychain
        )

        // Seed R1 with 2 segments and words.
        let r1Summary = try core.db.createRecording(
            title: "R1",
            transcriptionEngine: "apple_speech",
            status: "transcribing"
        )
        let r1AssetId = newOpenPlaudID()
        let r1WavURL = core.audioDir.appendingPathComponent("\(r1AssetId).wav")
        let r1SpecURL = core.spectrogramDir.appendingPathComponent("\(r1AssetId).spec")
        let r1WavInfo = try makeSineBurstWav(url: r1WavURL)
        _ = try SpectrogramDSP.computeSpectrogram(wavURL: r1WavURL, outSpecURL: r1SpecURL)
        let r1Asset = try core.db.createAudioAsset(
            id: r1AssetId,
            filePath: r1WavInfo.filePath,
            durationMs: r1WavInfo.durationMs,
            sha256: r1WavInfo.sha256,
            sampleRate: r1WavInfo.sampleRate,
            channels: r1WavInfo.channels,
            audioDiscarded: false
        )
        let r1ClipId = newOpenPlaudID()
        let r1Seg0Id = newOpenPlaudID()
        let r1Seg1Id = newOpenPlaudID()
        let r1Seg0Words: [TranscriptWordRecord] = [
            TranscriptWordRecord(
                id: newOpenPlaudID(),
                segmentId: r1Seg0Id,
                recordingId: r1Summary.id,
                orderIndex: 0,
                word: "hello",
                startMs: 250,
                endMs: 500,
                confidence: 0.99,
                timingSource: "earlybird_stream"
            ),
            TranscriptWordRecord(
                id: newOpenPlaudID(),
                segmentId: r1Seg0Id,
                recordingId: r1Summary.id,
                orderIndex: 1,
                word: "world",
                startMs: 500,
                endMs: 750,
                confidence: 0.99,
                timingSource: "earlybird_stream"
            )
        ]
        let r1Seg1Words: [TranscriptWordRecord] = [
            TranscriptWordRecord(
                id: newOpenPlaudID(),
                segmentId: r1Seg1Id,
                recordingId: r1Summary.id,
                orderIndex: 0,
                word: "second",
                startMs: 1250,
                endMs: 1500,
                confidence: 0.99,
                timingSource: "earlybird_stream"
            ),
            TranscriptWordRecord(
                id: newOpenPlaudID(),
                segmentId: r1Seg1Id,
                recordingId: r1Summary.id,
                orderIndex: 1,
                word: "part",
                startMs: 1500,
                endMs: 1750,
                confidence: 0.99,
                timingSource: "earlybird_stream"
            )
        ]
        try core.db.saveTranscriptionAtomic(
            recordingId: r1Summary.id,
            audioAsset: r1Asset,
            clips: [
                RecordingClipRecord(
                    id: r1ClipId,
                    recordingId: r1Summary.id,
                    orderIndex: 0,
                    sourceAssetId: r1Asset.id,
                    sourceStartMs: 0,
                    sourceEndMs: r1WavInfo.durationMs,
                    timelineStartMs: 0,
                    timelineEndMs: r1WavInfo.durationMs,
                    sourceRecordingId: nil
                )
            ],
            segments: [
                TranscriptSegmentRecord(
                    id: r1Seg0Id,
                    recordingId: r1Summary.id,
                    clipId: r1ClipId,
                    orderIndex: 0,
                    startMs: 250,
                    endMs: 750,
                    rawText: "hello world",
                    pauseBeforeMs: 250,
                    words: r1Seg0Words
                ),
                TranscriptSegmentRecord(
                    id: r1Seg1Id,
                    recordingId: r1Summary.id,
                    clipId: r1ClipId,
                    orderIndex: 1,
                    startMs: 1250,
                    endMs: 1750,
                    rawText: "second part",
                    pauseBeforeMs: 500,
                    words: r1Seg1Words
                )
            ],
            engine: "apple_speech",
            spectrogramPath: r1SpecURL.path
        )
        let r1 = try core.getRecordingDetail(id: r1Summary.id)

        // Seed R2 with 1 segment and apply a manual edit so carryover revision is tested.
        let r2Seeded = try seedReadyRecording(
            core: core,
            title: "R2",
            text: "um i think this works"
        )
        let r2SegId = try XCTUnwrap(r2Seeded.segments.first?.id)
        let r2 = try core.manualEdit(
            id: r2Seeded.id,
            segmentEdits: [r2SegId: "I think this works."]
        )

        let stitched = try core.stitchRecordings(recordingIds: [r1.id, r2.id])

        XCTAssertTrue(stitched.rawText.hasPrefix("[R1] "))
        let r1Range = try XCTUnwrap(stitched.rawText.range(of: "[R1] "))
        let r2Range = try XCTUnwrap(stitched.rawText.range(of: "[R2] "))
        XCTAssertLessThan(r1Range.lowerBound, r2Range.lowerBound)

        XCTAssertEqual(stitched.segments.count, 3)
        XCTAssertTrue(stitched.segments[0].rawText.hasPrefix("[R1] "))
        XCTAssertFalse(stitched.segments[1].rawText.hasPrefix("[R1]"))
        XCTAssertTrue(stitched.segments[2].rawText.hasPrefix("[R2] "))

        let seg0FirstWord = try XCTUnwrap(stitched.segments[0].words.first)
        XCTAssertEqual(seg0FirstWord.word, "[R1]")
        XCTAssertEqual(seg0FirstWord.orderIndex, 0)
        XCTAssertEqual(seg0FirstWord.startMs, stitched.segments[0].startMs)
        XCTAssertEqual(seg0FirstWord.endMs, stitched.segments[0].startMs)
        XCTAssertEqual(stitched.segments[0].words[1].orderIndex, 1)
        XCTAssertEqual(stitched.segments[2].words.first?.word, "[R2]")

        let carryoverRev = try XCTUnwrap(stitched.activeRevision)
        XCTAssertTrue(carryoverRev.fullRefinedText.contains("[R1] "))
        XCTAssertTrue(carryoverRev.fullRefinedText.contains("[R2] "))
        XCTAssertGreaterThanOrEqual(carryoverRev.retentionScore, 0.95)

        let stubInputs = stitched.segments.map { SegmentInputItem(id: $0.id, text: $0.rawText) }
        let polished = try await StubRefinementProvider().refine(segments: stubInputs)
        XCTAssertEqual(polished.segmentMap[stitched.segments[0].id], "[R1] Hello world.")
        XCTAssertEqual(polished.segmentMap[stitched.segments[1].id], "Second part.")
        XCTAssertEqual(polished.segmentMap[stitched.segments[2].id], "[R2] I think this works.")

        let exportedRaw = ExportService.formatRecordingPlaintext(
            stitched,
            version: "raw",
            includeTimestamps: false
        )
        XCTAssertTrue(exportedRaw.contains("[R1]"))
        XCTAssertTrue(exportedRaw.contains("[R2]"))

        let noDouble = OpenPlaudCoreService.prependMarkerIfNeeded("[R1] hello", marker: "[R1]")
        XCTAssertEqual(noDouble.text, "[R1] hello")
        XCTAssertTrue(noDouble.applied)
        XCTAssertFalse(noDouble.text.hasPrefix("[R1] [R1]"))

        let instructions = AppleFoundationRefinementProvider.buildInstructions(customTerms: [])
        XCTAssertTrue(instructions.contains("bracketed title markers"))

        let splitMarker = TextTitleMarkerHelper.splitLeadingTitleMarker("[My Note]  hello world")
        XCTAssertEqual(splitMarker.marker, "[My Note]")
        XCTAssertEqual(splitMarker.body, "hello world")
    }

    // MARK: - 16. Apple Foundation Plain String Sanitizer & Refusal Guard

    func testAppleFoundationPlainStringSanitizerAndRefusalGuard() {
        let instructions = AppleFoundationRefinementProvider.buildInstructions(customTerms: [])
        XCTAssertTrue(instructions.contains("Return ONLY the cleaned text"))
        XCTAssertTrue(instructions.contains("bracketed title markers"))

        // Strips markdown code fence.
        let fenced = "```text\nAncient accounts describe recurring cycles.\n```"
        XCTAssertEqual(
            AppleFoundationRefinementProvider.sanitizePlainStringResponse(
                fenced,
                originalChunk: "ancient accounts describe recurring cycles"
            ),
            "Ancient accounts describe recurring cycles."
        )

        // Strips boilerplate preamble line.
        let preambled = "Here is the polished transcript:\n\nAncient accounts describe recurring cycles."
        XCTAssertEqual(
            AppleFoundationRefinementProvider.sanitizePlainStringResponse(
                preambled,
                originalChunk: "ancient accounts describe recurring cycles"
            ),
            "Ancient accounts describe recurring cycles."
        )

        // Strips outer straight double quotes when original chunk was unquoted.
        let wrapped = "\"Ancient accounts describe recurring cycles.\""
        XCTAssertEqual(
            AppleFoundationRefinementProvider.sanitizePlainStringResponse(
                wrapped,
                originalChunk: "ancient accounts describe recurring cycles"
            ),
            "Ancient accounts describe recurring cycles."
        )

        // Preserves outer quotes when original chunk started with quotes.
        XCTAssertEqual(
            AppleFoundationRefinementProvider.sanitizePlainStringResponse(
                wrapped,
                originalChunk: "\"ancient accounts describe recurring cycles\""
            ),
            wrapped
        )

        // Leaves ordinary clean text untouched.
        let clean = "Ancient accounts describe recurring cycles."
        XCTAssertEqual(
            AppleFoundationRefinementProvider.sanitizePlainStringResponse(
                clean,
                originalChunk: "ancient accounts describe recurring cycles"
            ),
            clean
        )

        // Collapses 3+ consecutive newlines to \n\n.
        let spaced = "First paragraph.\n\n\nSecond paragraph.\n\n\n\nThird paragraph."
        XCTAssertEqual(
            AppleFoundationRefinementProvider.sanitizePlainStringResponse(
                spaced,
                originalChunk: "first paragraph second paragraph third paragraph"
            ),
            "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        )

        // Refusal guard catches canned refusal against benign historical/mythological passage.
        let historicalChunk = "um ancient oral traditions from several distant regions describe recurring global catastrophe reshaping coastlines rivers valleys and human settlements over centuries"
        XCTAssertTrue(
            AppleFoundationRefinementProvider.isLikelySafetyRefusal(
                "I'm sorry, I can't help with that.",
                originalChunk: historicalChunk
            )
        )

        // Refusal guard allows a properly polished version of that same passage.
        let polishedHistorical = "Ancient oral traditions from several distant regions describe recurring global catastrophe reshaping coastlines, rivers, valleys, and human settlements over centuries."
        XCTAssertFalse(
            AppleFoundationRefinementProvider.isLikelySafetyRefusal(
                polishedHistorical,
                originalChunk: historicalChunk
            )
        )

        // Refusal guard does not flag literal spoken apology phrase present in original chunk.
        XCTAssertFalse(
            AppleFoundationRefinementProvider.isLikelySafetyRefusal(
                "I'm sorry, I can't help with that.",
                originalChunk: "um i'm sorry i can't help with that"
            )
        )
    }

    // MARK: - 17. Ollama Registry v2 Reference & Manifest Parsing

    func testOllamaReferenceAndManifestParsing() throws {
        let sparkRef = try LocalGGUFModelManager.parseOllamaReference("maternion/spark-x2.5-heretic:4b")
        XCTAssertEqual(sparkRef.namespace, "maternion")
        XCTAssertEqual(sparkRef.repo, "spark-x2.5-heretic")
        XCTAssertEqual(sparkRef.tag, "4b")
        XCTAssertEqual(
            sparkRef.manifestURL.absoluteString,
            "https://registry.ollama.ai/v2/maternion/spark-x2.5-heretic/manifests/4b"
        )

        let llamaRef = try LocalGGUFModelManager.parseOllamaReference("llama3.2:3b")
        XCTAssertEqual(llamaRef.namespace, "library")
        XCTAssertEqual(llamaRef.repo, "llama3.2")
        XCTAssertEqual(llamaRef.tag, "3b")

        let urlWithTag = try LocalGGUFModelManager.parseOllamaReference(
            "https://ollama.com/maternion/spark-x2.5-heretic:4b"
        )
        XCTAssertEqual(urlWithTag, sparkRef)

        let urlDefaultTag = try LocalGGUFModelManager.parseOllamaReference(
            "https://ollama.com/maternion/spark-x2.5-heretic"
        )
        XCTAssertEqual(urlDefaultTag.namespace, "maternion")
        XCTAssertEqual(urlDefaultTag.repo, "spark-x2.5-heretic")
        XCTAssertEqual(urlDefaultTag.tag, "latest")

        let invalidRefs = [
            "",
            "../etc/passwd",
            "a/b/c:latest",
            "foo:bar:baz",
            "owner/repo:../x"
        ]
        for badRef in invalidRefs {
            XCTAssertThrowsError(
                try LocalGGUFModelManager.parseOllamaReference(badRef),
                "Expected invalid reference to throw: \(badRef)"
            )
        }

        let digestHex = "849d8922dc52791b099574836b1b78b2b7c316aca14ae5d7ee406ee4659ef46d"
        let manifestJSON = """
        {
          "schemaVersion": 2,
          "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
          "layers": [
            {
              "mediaType": "application/vnd.ollama.image.model",
              "digest": "sha256:\(digestHex)",
              "size": 2600224288,
              "from": "spark-x2.5-4b-heretic-q4_K_M.gguf"
            }
          ]
        }
        """
        let resolved = try LocalGGUFModelManager.parseOllamaManifest(
            data: Data(manifestJSON.utf8),
            ref: sparkRef
        )
        XCTAssertEqual(
            resolved.downloadURL.absoluteString,
            "https://registry.ollama.ai/v2/maternion/spark-x2.5-heretic/blobs/sha256:\(digestHex)"
        )
        XCTAssertEqual(resolved.expectedSizeBytes, 2_600_224_288)
        XCTAssertEqual(resolved.expectedSha256, digestHex)
        XCTAssertEqual(resolved.filename, "spark-x2.5-4b-heretic-q4_K_M.gguf")
        XCTAssertEqual(resolved.displayName, LocalGGUFModelManager.presetDisplayName)

        let manifestWithoutModel = """
        {
          "schemaVersion": 2,
          "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
          "layers": [
            {
              "mediaType": "application/vnd.ollama.image.license",
              "digest": "sha256:\(digestHex)",
              "size": 1024
            }
          ]
        }
        """
        XCTAssertThrowsError(
            try LocalGGUFModelManager.parseOllamaManifest(
                data: Data(manifestWithoutModel.utf8),
                ref: sparkRef
            )
        )

        let directHTTPS = try LocalGGUFModelManager.resolveDirectHTTPSURL(
            "https://huggingface.co/example/model.gguf"
        )
        XCTAssertEqual(directHTTPS.downloadURL.absoluteString, "https://huggingface.co/example/model.gguf")
        XCTAssertEqual(directHTTPS.filename, "model.gguf")
        XCTAssertEqual(directHTTPS.source, "https")

        XCTAssertThrowsError(
            try LocalGGUFModelManager.resolveDirectHTTPSURL("http://example.com/model.gguf")
        )
    }

    // MARK: - 18. GGUF Chat Templates, Thinking Cleaner & Dynamic Context

    func testGGUFChatTemplateFormattingThinkingCleanerAndDynamicContext() {
        XCTAssertEqual(
            GGUFChatTemplateFormatter.detectFamily(template: "{{ messages }}<|Bot|>", modelName: "custom"),
            .spark2_5
        )
        XCTAssertEqual(
            GGUFChatTemplateFormatter.detectFamily(template: nil, modelName: "maternion/spark-x2.5-heretic:4b"),
            .spark2_5
        )
        XCTAssertEqual(
            GGUFChatTemplateFormatter.detectFamily(template: "<|im_start|>user\n<think>", modelName: "qwen"),
            .chatMLThinking
        )
        XCTAssertEqual(
            GGUFChatTemplateFormatter.detectFamily(template: "<s>[INST] {{ content }} [/INST]", modelName: "mistral"),
            .genericTemplate
        )
        XCTAssertEqual(
            GGUFChatTemplateFormatter.detectFamily(template: nil, modelName: "generic-model"),
            .chatMLFallback
        )
        XCTAssertEqual(
            GGUFChatTemplateFormatter.detectFamily(template: "   ", modelName: "generic-model"),
            .chatMLFallback
        )

        let sparkNoThink = GGUFChatTemplateFormatter.formatPrompt(
            family: .spark2_5,
            systemPrompt: "Polish text.",
            userPrompt: "hello world",
            thinkingEnabled: false
        )
        XCTAssertTrue(sparkNoThink.contains("<|System|>"))
        XCTAssertTrue(sparkNoThink.contains("<|User|>"))
        XCTAssertTrue(sparkNoThink.contains("<|Bot|></think>"))
        XCTAssertFalse(sparkNoThink.hasSuffix("<think>"))

        let sparkThink = GGUFChatTemplateFormatter.formatPrompt(
            family: .spark2_5,
            systemPrompt: "Polish text.",
            userPrompt: "hello world",
            thinkingEnabled: true
        )
        XCTAssertTrue(sparkThink.hasSuffix("<|Bot|><think>"))

        let chatMLNoThink = GGUFChatTemplateFormatter.formatPrompt(
            family: .chatMLThinking,
            systemPrompt: "Polish text.",
            userPrompt: "hello world",
            thinkingEnabled: false
        )
        XCTAssertTrue(chatMLNoThink.hasSuffix("<think>\n\n</think>\n"))

        let chatMLThink = GGUFChatTemplateFormatter.formatPrompt(
            family: .chatMLThinking,
            systemPrompt: "Polish text.",
            userPrompt: "hello world",
            thinkingEnabled: true
        )
        XCTAssertTrue(chatMLThink.hasSuffix("<think>\n"))

        // Thinking tag stripping
        XCTAssertEqual(
            GGUFResponseCleaner.stripThinkingTags("<think>quick plan</think>Clean sentence."),
            "Clean sentence."
        )
        XCTAssertEqual(
            GGUFResponseCleaner.stripThinkingTags("<think>\nline one\nline two\n</think>\nClean sentence."),
            "Clean sentence."
        )
        XCTAssertEqual(
            GGUFResponseCleaner.stripThinkingTags("<THINK>upper plan</THINK>Clean sentence."),
            "Clean sentence."
        )
        XCTAssertEqual(
            GGUFResponseCleaner.stripThinkingTags("</think>\n\nClean sentence."),
            "Clean sentence."
        )
        XCTAssertEqual(
            GGUFResponseCleaner.stripThinkingTags("Valid prefix.<think>unclosed reasoning tail"),
            "Valid prefix."
        )
        XCTAssertEqual(
            GGUFResponseCleaner.stripThinkingTags("<think>starts unclosed with no answer"),
            ""
        )

        // Combined cleaner: think tags + markdown fence + preamble
        let noisyOutput = "<think>Check punctuation and casing.</think>\n```text\nHere is the polished transcript:\nWe are testing OpenPlaud.\n```"
        XCTAssertEqual(
            GGUFResponseCleaner.cleanOutput(noisyOutput, originalChunk: "we are testing openplaud"),
            "We are testing OpenPlaud."
        )

        // Dynamic context sizing
        let tinyCtx = LocalGGUFRefinementProvider.computeDynamicContextTokens(
            estimatedInputTokens: 100,
            thinkingEnabled: false,
            modelMaxCtx: 1_048_576
        )
        XCTAssertEqual(tinyCtx, 2048)

        let mediumCtx = LocalGGUFRefinementProvider.computeDynamicContextTokens(
            estimatedInputTokens: 2000,
            thinkingEnabled: false,
            modelMaxCtx: 1_048_576
        )
        XCTAssertEqual(mediumCtx % 512, 0)
        XCTAssertGreaterThan(mediumCtx, 4096)
        XCTAssertLessThanOrEqual(mediumCtx, 16384)

        let mediumThinkingCtx = LocalGGUFRefinementProvider.computeDynamicContextTokens(
            estimatedInputTokens: 2000,
            thinkingEnabled: true,
            modelMaxCtx: 1_048_576
        )
        XCTAssertGreaterThan(mediumThinkingCtx, mediumCtx)

        let hugeCtx = LocalGGUFRefinementProvider.computeDynamicContextTokens(
            estimatedInputTokens: 12000,
            thinkingEnabled: true,
            modelMaxCtx: 1_048_576
        )
        XCTAssertEqual(hugeCtx, 16384)

        let cappedCtx = LocalGGUFRefinementProvider.computeDynamicContextTokens(
            estimatedInputTokens: 2000,
            thinkingEnabled: true,
            modelMaxCtx: 4096
        )
        XCTAssertEqual(cappedCtx, 4096)

        // Sentence chunking with LocalGGUFRefinementProvider.maxWordsPerChunk (5000)
        let sentence = "One two three four five six seven eight nine ten."
        let note2500 = Array(repeating: sentence, count: 250).joined(separator: " ")
        let chunks2500 = AppleFoundationRefinementProvider.splitIntoSentenceChunks(
            note2500,
            maxWordsPerChunk: LocalGGUFRefinementProvider.maxWordsPerChunk
        )
        XCTAssertEqual(chunks2500.count, 1)

        let note6500 = Array(repeating: sentence, count: 650).joined(separator: " ")
        let chunks6500 = AppleFoundationRefinementProvider.splitIntoSentenceChunks(
            note6500,
            maxWordsPerChunk: LocalGGUFRefinementProvider.maxWordsPerChunk
        )
        XCTAssertEqual(chunks6500.count, 2)
        let originalWords = note6500.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        let chunkedWords = chunks6500
            .flatMap { $0.split(whereSeparator: { $0.isWhitespace }).map(String.init) }
        XCTAssertEqual(chunkedWords.count, 6500)
        XCTAssertEqual(chunkedWords, originalWords)
    }

    // MARK: - 19. Local GGUF Model Manager Scan, SHA-256 & Delete

    func testLocalGGUFModelManagerScanSha256AndDelete() throws {
        let managerBase = tempDir.appendingPathComponent("gguf_manager_test", isDirectory: true)
        let manager = LocalGGUFModelManager(baseURL: managerBase)

        // Streaming SHA-256 over a > 1.1 MB synthetic payload (crosses 1 MB chunk boundary)
        var payload = Data(count: 1_200_000)
        payload.withUnsafeMutableBytes { rawBuf in
            guard let ptr = rawBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for i in 0..<1_200_000 {
                ptr[i] = UInt8((i * 31 + 17) & 0xFF)
            }
        }
        let shaURL = tempDir.appendingPathComponent("large_sample.bin")
        try payload.write(to: shaURL)
        let expectedSha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let actualSha = try LocalGGUFModelManager.streamingSha256Hex(of: shaURL)
        XCTAssertEqual(actualSha, expectedSha)

        // Auto-discovery of a fake .gguf file written directly into modelsDir
        let ggufMagic: [UInt8] = [0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00]
        let droppedURL = manager.modelsDir.appendingPathComponent("dropped_model.gguf")
        try Data(ggufMagic).write(to: droppedURL)

        let scanned = manager.listModels()
        XCTAssertEqual(scanned.count, 1)
        XCTAssertEqual(scanned[0].id, "dropped_model.gguf")
        XCTAssertEqual(scanned[0].source, "local_file")
        XCTAssertTrue(FileManager.default.fileExists(atPath: manager.manifestURL.path))

        // Importing a valid .gguf file copies it into modelsDir with source == "files_import"
        let validSourceURL = tempDir.appendingPathComponent("imported_model.gguf")
        try Data(ggufMagic + [0x01, 0x02, 0x03, 0x04]).write(to: validSourceURL)
        let imported = try manager.importLocalFile(from: validSourceURL)
        XCTAssertEqual(imported.id, "imported_model.gguf")
        XCTAssertEqual(imported.source, "files_import")
        let importedDestURL = manager.modelsDir.appendingPathComponent(imported.filename)
        XCTAssertTrue(FileManager.default.fileExists(atPath: importedDestURL.path))

        // Reject file without GGUF magic header
        let invalidSourceURL = tempDir.appendingPathComponent("not_a_model.gguf")
        try Data("NOT_A_GGUF_HEADER".utf8).write(to: invalidSourceURL)
        XCTAssertThrowsError(try manager.importLocalFile(from: invalidSourceURL))

        // Delete imported model -> file removed and active id switches to remaining model
        let afterFirstDelete = try manager.deleteModel(id: imported.id, currentActiveModelId: imported.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: importedDestURL.path))
        XCTAssertEqual(afterFirstDelete.activeModelId, "dropped_model.gguf")

        // Delete remaining model -> file removed and active id cleared
        let afterSecondDelete = try manager.deleteModel(
            id: "dropped_model.gguf",
            currentActiveModelId: afterFirstDelete.activeModelId
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: droppedURL.path))
        XCTAssertNil(afterSecondDelete.activeModelId)
        XCTAssertFalse(afterSecondDelete.installed)
        XCTAssertTrue(afterSecondDelete.models.isEmpty)
    }

    // MARK: - 20. Local GGUF End-to-End Refinement & Live Rollover Reset

    func testLocalGGUFRefinementEndToEndAndLiveRolloverReset() async throws {
        let unique = UUID().uuidString.lowercased()
        let isolatedTempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("OpenPlaudGGUFTest-\(unique)", isDirectory: true)
        try FileManager.default.createDirectory(at: isolatedTempDir, withIntermediateDirectories: true)
        let isolatedSuite = "com.micahamd.openplaud.tests.gguf.\(unique)"
        let isolatedDefaults = try XCTUnwrap(UserDefaults(suiteName: isolatedSuite))
        defer {
            isolatedDefaults.removePersistentDomain(forName: isolatedSuite)
            try? FileManager.default.removeItem(at: isolatedTempDir)
        }

        let core = try OpenPlaudCoreService(
            baseURL: isolatedTempDir,
            userDefaults: isolatedDefaults,
            keychain: keychain
        )

        _ = try await core.updateSettings([
            "personal_dictionary": "OpenPlaud\nSpark-X2.5",
            "default_refinement_provider": "local_llm",
            "local_llm_model": "maternion/spark-x2.5-heretic:4b",
            "local_llm_thinking_enabled": false
        ])

        let settings = await core.getSettings()
        XCTAssertEqual(settings["local_llm_thinking_enabled"] as? Bool, false)
        XCTAssertEqual(settings["local_llm_model"] as? String, "maternion/spark-x2.5-heretic:4b")
        XCTAssertNotNil(settings["local_gguf_status"] as? [String: Any])

        let seeded = try seedReadyRecording(
            core: core,
            title: "GGUF E2E",
            text: "[Intro] uh we are testing openplaud and spark x2.5 today."
        )
        let recId = seeded.id

        var capturedPrompt = ""
        var capturedThinking = true
        core.localGGUFChunkRunnerOverride = { prompt, _, thinkingEnabled in
            capturedPrompt = prompt
            capturedThinking = thinkingEnabled
            return "<think>Internal reasoning about punctuation.</think>\n[Intro] We are testing OpenPlaud and Spark-X2.5 today."
        }

        let refined = try await core.refine(id: recId, provider: "local_llm")
        XCTAssertTrue(capturedPrompt.contains("OpenPlaud"))
        XCTAssertTrue(capturedPrompt.contains("Spark-X2.5"))
        XCTAssertTrue(capturedPrompt.contains("[Title]"))
        XCTAssertTrue(capturedPrompt.hasSuffix("<|Bot|></think>"))
        XCTAssertFalse(capturedThinking)

        let activeRev = try XCTUnwrap(refined.activeRevision)
        XCTAssertEqual(activeRev.provider, "local_llm")
        XCTAssertEqual(activeRev.modelName, "maternion/spark-x2.5-heretic:4b")
        XCTAssertEqual(refined.activeText, "[Intro] We are testing OpenPlaud and Spark-X2.5 today.")
        XCTAssertFalse(refined.activeText.contains("<think>"))
        XCTAssertGreaterThanOrEqual(activeRev.retentionScore, 0.85)

        // Verify thinking_enabled = true routes <think> suffix
        _ = try await core.updateSettings(["local_llm_thinking_enabled": true])
        capturedPrompt = ""
        capturedThinking = false
        _ = try await core.refine(id: recId, provider: "local_llm")
        XCTAssertTrue(capturedPrompt.hasSuffix("<|Bot|><think>"))
        XCTAssertTrue(capturedThinking)

        // Verify LiveSpeechSession.resetCommittedLines() compiles and executes safely
        if #available(iOS 26.0, *) {
            let liveSession = LiveSpeechSession(mode: .speechTranscriber, customTerms: []) { _ in }
            liveSession.resetCommittedLines()
        }
    }
}
