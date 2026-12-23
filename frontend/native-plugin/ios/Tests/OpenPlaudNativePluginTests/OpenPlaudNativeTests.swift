import Foundation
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
}
