import Foundation
import Security

final class KeychainHelper {
    static let shared = KeychainHelper()

    private let service: String
    private let account: String

    init(
        service: String = "com.micahamd.openplaud.smtp",
        account: String = "smtp_password"
    ) {
        self.service = service
        self.account = account
    }

    var hasPassword: Bool {
        guard let value = getPassword() else {
            return false
        }
        return !value.isEmpty
    }

    func setPassword(_ password: String) throws {
        if password.isEmpty {
            try deletePassword()
            return
        }
        guard let data = password.data(using: .utf8) else {
            throw OpenPlaudError.ioError("Failed to encode SMTP password as UTF-8.")
        }

        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]

        let attributesToUpdate: [String: Any] = [
            kSecValueData as String: data,
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        ]

        let updateStatus = SecItemUpdate(query as CFDictionary, attributesToUpdate as CFDictionary)
        if updateStatus == errSecSuccess {
            return
        }
        if updateStatus != errSecItemNotFound {
            throw OpenPlaudError.ioError("Keychain update failed with status \(updateStatus).")
        }

        var addQuery = query
        addQuery[kSecValueData as String] = data
        addQuery[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let addStatus = SecItemAdd(addQuery as CFDictionary, nil)
        guard addStatus == errSecSuccess else {
            throw OpenPlaudError.ioError("Keychain add failed with status \(addStatus).")
        }
    }

    func getPassword() -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]

        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess,
              let data = item as? Data,
              let password = String(data: data, encoding: .utf8) else {
            return nil
        }
        return password
    }

    func deletePassword() throws {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw OpenPlaudError.ioError("Keychain delete failed with status \(status).")
        }
    }
}
