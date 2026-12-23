import Foundation

enum SmtpClient {
    static func validateNoCRLF(_ value: String, fieldName: String) throws {
        if value.unicodeScalars.contains(where: { $0 == "\r" || $0 == "\n" || $0 == "\0" }) {
            throw OpenPlaudError.smtpError("Invalid \(fieldName): control characters (CR/LF/NUL) are not allowed.")
        }
    }

    private static func formatRFC5322Date(_ date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss '+0000'"
        return formatter.string(from: date)
    }

    private static func encodeHeaderValue(_ value: String) -> String {
        let isPureASCII = value.unicodeScalars.allSatisfy { $0.isASCII }
        if isPureASCII {
            return value
        }
        let b64 = Data(value.utf8).base64EncodedString()
        return "=?UTF-8?B?\(b64)?="
    }

    private static func encodeBase64CRLF(_ data: Data) -> Data {
        data.base64EncodedData(options: [.lineLength76Characters, .endLineWithCarriageReturn, .endLineWithLineFeed])
    }

    static func buildMimeMessage(
        fromEmail: String,
        toEmail: String,
        subject: String,
        bodyText: String,
        attachmentFilename: String? = nil,
        date: Date = Date()
    ) throws -> Data {
        try validateNoCRLF(fromEmail, fieldName: "fromEmail")
        try validateNoCRLF(toEmail, fieldName: "toEmail")
        try validateNoCRLF(subject, fieldName: "subject")

        if let filename = attachmentFilename {
            try validateNoCRLF(filename, fieldName: "attachmentFilename")
            if filename.isEmpty || filename.contains("/") || filename.contains("\\") || filename.contains("\"") {
                throw OpenPlaudError.smtpError("Invalid attachment filename.")
            }
            if !filename.lowercased().hasSuffix(".txt") {
                throw OpenPlaudError.smtpError("Only .txt plaintext attachments are permitted.")
            }
        }

        let messageId = "<\(UUID().uuidString.lowercased())@openplaud.local>"
        let bodyData = Data(bodyText.utf8)
        let encodedBody = encodeBase64CRLF(bodyData)

        var headerLines = [
            "From: \(fromEmail)",
            "To: \(toEmail)",
            "Subject: \(encodeHeaderValue(subject))",
            "Date: \(formatRFC5322Date(date))",
            "Message-ID: \(messageId)",
            "MIME-Version: 1.0"
        ]

        var message = Data()
        if let filename = attachmentFilename {
            let boundary = "----=_OpenPlaud_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))"
            headerLines.append("Content-Type: multipart/mixed; boundary=\"\(boundary)\"")
            message.append(Data((headerLines.joined(separator: "\r\n") + "\r\n\r\n").utf8))

            let part1Header = [
                "--\(boundary)",
                "Content-Type: text/plain; charset=\"utf-8\"",
                "Content-Transfer-Encoding: base64",
                "",
                ""
            ].joined(separator: "\r\n")
            message.append(Data(part1Header.utf8))
            message.append(encodedBody)
            message.append(Data("\r\n\r\n".utf8))

            let part2Header = [
                "--\(boundary)",
                "Content-Type: text/plain; charset=\"utf-8\"; name=\"\(filename)\"",
                "Content-Disposition: attachment; filename=\"\(filename)\"",
                "Content-Transfer-Encoding: base64",
                "",
                ""
            ].joined(separator: "\r\n")
            message.append(Data(part2Header.utf8))
            message.append(encodedBody)
            message.append(Data("\r\n--\(boundary)--\r\n".utf8))
        } else {
            headerLines.append("Content-Type: text/plain; charset=\"utf-8\"")
            headerLines.append("Content-Transfer-Encoding: base64")
            message.append(Data((headerLines.joined(separator: "\r\n") + "\r\n\r\n").utf8))
            message.append(encodedBody)
            message.append(Data("\r\n".utf8))
        }
        return message
    }

    static func dotStuff(_ data: Data) -> Data {
        var out = Data()
        out.reserveCapacity(data.count + 64)

        let bytes = [UInt8](data)
        var i = 0
        var atLineStart = true
        while i < bytes.count {
            let b = bytes[i]
            if atLineStart && b == 0x2E { // '.'
                out.append(0x2E)
            }
            if b == 0x0D { // '\r'
                out.append(0x0D)
                out.append(0x0A)
                if i + 1 < bytes.count && bytes[i + 1] == 0x0A {
                    i += 1
                }
                atLineStart = true
            } else if b == 0x0A { // '\n'
                out.append(0x0D)
                out.append(0x0A)
                atLineStart = true
            } else {
                out.append(b)
                atLineStart = false
            }
            i += 1
        }
        return out
    }

    static func sendEmail(
        host: String,
        port: Int,
        username: String?,
        password: String?,
        fromEmail: String,
        toEmail: String,
        subject: String,
        bodyText: String,
        useTLS: Bool,
        attachmentFilename: String? = nil,
        timeoutSeconds: TimeInterval = 30
    ) async throws -> Int {
        let trimmedHost = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedHost.isEmpty else {
            throw OpenPlaudError.smtpError("SMTP host is empty.")
        }
        guard (1...65535).contains(port) else {
            throw OpenPlaudError.smtpError("SMTP port must be between 1 and 65535.")
        }
        try validateNoCRLF(trimmedHost, fieldName: "host")
        try validateNoCRLF(fromEmail, fieldName: "fromEmail")
        try validateNoCRLF(toEmail, fieldName: "toEmail")
        try validateNoCRLF(subject, fieldName: "subject")
        if let username = username {
            try validateNoCRLF(username, fieldName: "username")
        }
        if let attachmentFilename = attachmentFilename {
            try validateNoCRLF(attachmentFilename, fieldName: "attachmentFilename")
        }

        let mimeData = try buildMimeMessage(
            fromEmail: fromEmail,
            toEmail: toEmail,
            subject: subject,
            bodyText: bodyText,
            attachmentFilename: attachmentFilename
        )
        var stuffed = dotStuff(mimeData)
        if stuffed.count < 2 || stuffed[stuffed.count - 2] != 0x0D || stuffed[stuffed.count - 1] != 0x0A {
            stuffed.append(Data("\r\n".utf8))
        }
        let payloadToSend = stuffed
        let bytesSent = mimeData.count

        return try await withCheckedThrowingContinuation { continuation in
            let worker = DispatchQueue(label: "com.micahamd.openplaud.smtp")
            worker.async {
                do {
                    try performSmtpSession(
                        host: trimmedHost,
                        port: port,
                        username: username,
                        password: password,
                        fromEmail: fromEmail,
                        toEmail: toEmail,
                        useTLS: useTLS,
                        payload: payloadToSend,
                        timeoutSeconds: timeoutSeconds
                    )
                    continuation.resume(returning: bytesSent)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Stream Session

    private struct SmtpResponse {
        let code: Int
        let lines: [String]
        var joinedText: String { lines.joined(separator: "\n") }
    }

    private final class StreamConnection {
        let input: InputStream
        let output: OutputStream
        private var readBuffer = Data()
        private let timeoutSeconds: TimeInterval

        init(host: String, port: Int, implicitTLS: Bool, timeoutSeconds: TimeInterval) throws {
            var inStream: InputStream?
            var outStream: OutputStream?
            Stream.getStreamsToHost(withName: host, port: port, inputStream: &inStream, outputStream: &outStream)
            guard let resolvedIn = inStream, let resolvedOut = outStream else {
                throw OpenPlaudError.smtpError("Failed to create TCP streams to \(host):\(port).")
            }
            self.input = resolvedIn
            self.output = resolvedOut
            self.timeoutSeconds = timeoutSeconds

            if implicitTLS {
                enableTLS()
            }
            self.input.open()
            self.output.open()
        }

        func enableTLS() {
            input.setProperty(StreamSocketSecurityLevel.negotiatedSSL, forKey: .socketSecurityLevelKey)
            output.setProperty(StreamSocketSecurityLevel.negotiatedSSL, forKey: .socketSecurityLevelKey)
        }

        func close() {
            input.close()
            output.close()
        }

        func writeAll(_ data: Data) throws {
            let deadline = Date().addingTimeInterval(timeoutSeconds)
            let bytes = [UInt8](data)
            var offset = 0
            while offset < bytes.count {
                if Date() >= deadline {
                    throw OpenPlaudError.smtpError("SMTP write timed out.")
                }
                let status = output.streamStatus
                if status == .error || status == .closed {
                    let msg = output.streamError?.localizedDescription ?? "Stream closed"
                    throw OpenPlaudError.smtpError("SMTP write failed: \(msg)")
                }
                if output.hasSpaceAvailable {
                    let written = bytes.withUnsafeBufferPointer { buf in
                        output.write(buf.baseAddress! + offset, maxLength: bytes.count - offset)
                    }
                    if written < 0 {
                        let msg = output.streamError?.localizedDescription ?? "write error"
                        throw OpenPlaudError.smtpError("SMTP write failed: \(msg)")
                    }
                    if written > 0 {
                        offset += written
                        continue
                    }
                }
                Thread.sleep(forTimeInterval: 0.005)
            }
        }

        func readLine() throws -> String {
            let deadline = Date().addingTimeInterval(timeoutSeconds)
            var chunk = [UInt8](repeating: 0, count: 4096)

            while true {
                if let nlIdx = readBuffer.firstIndex(of: 0x0A) {
                    let lineData = readBuffer.subdata(in: 0..<nlIdx)
                    readBuffer.removeSubrange(0...nlIdx)
                    var line = String(decoding: lineData, as: UTF8.self)
                    if line.hasSuffix("\r") {
                        line.removeLast()
                    }
                    return line
                }

                if Date() >= deadline {
                    throw OpenPlaudError.smtpError("SMTP read timed out.")
                }
                let status = input.streamStatus
                if status == .error {
                    let msg = input.streamError?.localizedDescription ?? "stream error"
                    throw OpenPlaudError.smtpError("SMTP read failed: \(msg)")
                }
                if status == .atEnd || status == .closed {
                    throw OpenPlaudError.smtpError("SMTP connection closed unexpectedly by server.")
                }
                if input.hasBytesAvailable {
                    let count = input.read(&chunk, maxLength: chunk.count)
                    if count < 0 {
                        let msg = input.streamError?.localizedDescription ?? "read error"
                        throw OpenPlaudError.smtpError("SMTP read failed: \(msg)")
                    }
                    if count == 0 {
                        throw OpenPlaudError.smtpError("SMTP connection closed by peer.")
                    }
                    readBuffer.append(contentsOf: chunk[0..<count])
                    continue
                }
                Thread.sleep(forTimeInterval: 0.005)
            }
        }

        func readResponse() throws -> SmtpResponse {
            var lines: [String] = []
            var code = 0
            while true {
                let line = try readLine()
                guard line.count >= 3, let parsed = Int(line.prefix(3)) else {
                    throw OpenPlaudError.smtpError("Malformed SMTP response: \(line)")
                }
                code = parsed
                lines.append(line)
                if line.count == 3 {
                    break
                }
                let sepIndex = line.index(line.startIndex, offsetBy: 3)
                if line[sepIndex] != "-" {
                    break
                }
            }
            return SmtpResponse(code: code, lines: lines)
        }

        func sendCommand(_ command: String, expecting expectedCodes: Set<Int>) throws -> SmtpResponse {
            try writeAll(Data("\(command)\r\n".utf8))
            let resp = try readResponse()
            guard expectedCodes.contains(resp.code) else {
                throw OpenPlaudError.smtpError("SMTP command failed (\(resp.code)): \(resp.joinedText)")
            }
            return resp
        }
    }

    private static func performSmtpSession(
        host: String,
        port: Int,
        username: String?,
        password: String?,
        fromEmail: String,
        toEmail: String,
        useTLS: Bool,
        payload: Data,
        timeoutSeconds: TimeInterval
    ) throws {
        let implicitTLS = useTLS && port == 465
        let conn = try StreamConnection(
            host: host,
            port: port,
            implicitTLS: implicitTLS,
            timeoutSeconds: timeoutSeconds
        )
        defer { conn.close() }

        let greeting = try conn.readResponse()
        guard greeting.code == 220 else {
            throw OpenPlaudError.smtpError("SMTP greeting rejected (\(greeting.code)): \(greeting.joinedText)")
        }

        var ehloResp = try conn.sendCommand("EHLO openplaud.local", expecting: [250])

        if useTLS && !implicitTLS {
            _ = try conn.sendCommand("STARTTLS", expecting: [220])
            conn.enableTLS()
            ehloResp = try conn.sendCommand("EHLO openplaud.local", expecting: [250])
        }

        let user = username?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !user.isEmpty, let pass = password, !pass.isEmpty {
            let authLine = ehloResp.lines.first { $0.uppercased().contains("AUTH") }?.uppercased() ?? ""
            let supportsPlain = authLine.isEmpty || authLine.contains("PLAIN")
            var authenticated = false

            if supportsPlain {
                let rawToken = "\0\(user)\0\(pass)"
                let b64Token = Data(rawToken.utf8).base64EncodedString()
                try conn.writeAll(Data("AUTH PLAIN \(b64Token)\r\n".utf8))
                let plainResp = try conn.readResponse()
                if plainResp.code == 235 {
                    authenticated = true
                } else if plainResp.code == 535 {
                    throw OpenPlaudError.smtpError("SMTP authentication failed (535): \(plainResp.joinedText)")
                } else if plainResp.code != 504 && plainResp.code != 503 && plainResp.code != 500 {
                    throw OpenPlaudError.smtpError("SMTP AUTH PLAIN failed (\(plainResp.code)): \(plainResp.joinedText)")
                }
            }

            if !authenticated {
                _ = try conn.sendCommand("AUTH LOGIN", expecting: [334])
                let userB64 = Data(user.utf8).base64EncodedString()
                _ = try conn.sendCommand(userB64, expecting: [334])
                let passB64 = Data(pass.utf8).base64EncodedString()
                _ = try conn.sendCommand(passB64, expecting: [235])
            }
        }

        _ = try conn.sendCommand("MAIL FROM:<\(fromEmail)>", expecting: [250])
        _ = try conn.sendCommand("RCPT TO:<\(toEmail)>", expecting: [250, 251])
        _ = try conn.sendCommand("DATA", expecting: [354])
        try conn.writeAll(payload)
        try conn.writeAll(Data(".\r\n".utf8))
        let dataResp = try conn.readResponse()
        guard dataResp.code == 250 else {
            throw OpenPlaudError.smtpError("SMTP DATA rejected (\(dataResp.code)): \(dataResp.joinedText)")
        }

        try? conn.writeAll(Data("QUIT\r\n".utf8))
    }
}
