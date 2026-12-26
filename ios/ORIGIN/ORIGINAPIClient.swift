import Foundation
import Security

enum ORIGINAPIError: LocalizedError {
    case invalidBaseURL
    case insecureTransport
    case missingAPIKey
    case invalidResponse
    case server(status: Int, message: String)

    var errorDescription: String? {
        switch self {
        case .invalidBaseURL: return "APIサーバーURLが正しくありません。"
        case .insecureTransport: return "API接続にはHTTPSが必要です（localhostでの開発接続を除く）。"
        case .missingAPIKey: return "ORIGIN APIキーを設定してください。"
        case .invalidResponse: return "ORIGIN APIから読み取れない応答が返されました。"
        case .server(let status, let message): return "ORIGIN APIエラー (\(status)): \(message)"
        }
    }
}

struct ORIGINAPIMessage: Encodable {
    let role: String
    let content: String
}

private struct ORIGINChatRequest: Encodable {
    let model: String
    let conversation_id: String?
    let messages: [ORIGINAPIMessage]
    let max_tokens: Int
    let temperature: Double
    let stream: Bool
}

private struct ORIGINChatResponse: Decodable {
    struct Choice: Decodable {
        struct Message: Decodable {
            let role: String
            let content: String
        }
        let message: Message
    }
    let choices: [Choice]
}

private struct ORIGINStreamChunk: Decodable {
    struct Choice: Decodable {
        struct Delta: Decodable {
            let content: String?
        }
        let delta: Delta
    }
    let choices: [Choice]
}

private struct ORIGINAPIErrorBody: Decodable {
    let detail: String?
    let error: String?
    let message: String?

    var displayMessage: String? {
        if let message, !message.isEmpty { return message }
        if let detail, !detail.isEmpty { return detail }
        if let error, !error.isEmpty { return error }
        return nil
    }
}

private struct ORIGINModelsResponse: Decodable {
    struct Model: Decodable { let id: String }
    let data: [Model]
}

struct ORIGINAPIClient {
    func testConnection(baseURL: String, apiKey: String) async throws -> String {
        let trimmedURL = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var components = URLComponents(string: trimmedURL),
              let scheme = components.scheme?.lowercased(),
              let host = components.host, !host.isEmpty else {
            throw ORIGINAPIError.invalidBaseURL
        }
        let isLocalDevelopmentHost = ["localhost", "127.0.0.1"].contains(host)
        guard scheme == "https" || (scheme == "http" && isLocalDevelopmentHost) else {
            throw ORIGINAPIError.insecureTransport
        }
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ORIGINAPIError.missingAPIKey
        }
        components.path = components.path.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        components.path = (components.path.isEmpty ? "" : "/" + components.path) + "/v1/models"
        guard let endpoint = components.url else { throw ORIGINAPIError.invalidBaseURL }

        var request = URLRequest(url: endpoint)
        request.httpMethod = "GET"
        request.timeoutInterval = 60
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw ORIGINAPIError.invalidResponse }
        guard (200..<300).contains(http.statusCode) else {
            let body = try? JSONDecoder().decode(ORIGINAPIErrorBody.self, from: data)
            throw ORIGINAPIError.server(
                status: http.statusCode,
                message: body?.displayMessage ?? (String(data: data, encoding: .utf8) ?? "Unknown server error")
            )
        }
        guard let models = try? JSONDecoder().decode(ORIGINModelsResponse.self, from: data) else {
            throw ORIGINAPIError.invalidResponse
        }
        let knownModelIDs: Set<String> = ["origin", "origin-architect", "origin-companion", "origin-cycle63", "origin-cycle82", "origin-cycle99", "origin-cycle114", "origin-cycle122"]
        if models.data.contains(where: { knownModelIDs.contains($0.id) }) {
            return "接続成功：ORIGIN推論APIとAPIキー認証を確認しました。"
        }
        return "接続成功：ORIGIN APIとキー認証を確認しました。ただし現在のモデル一覧は空です。学習済みチェックポイントを推論サーバーへ配置する必要があります。"
    }

    func send(
        model: String = "origin-cycle122",
        baseURL: String,
        apiKey: String,
        messages: [ORIGINAPIMessage],
        conversationID: String? = nil,
        maxTokens: Int = 96,
        temperature: Double = 0.2
    ) async throws -> String {
        let trimmedURL = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var components = URLComponents(string: trimmedURL),
              let scheme = components.scheme?.lowercased(),
              let host = components.host,
              !host.isEmpty else {
            throw ORIGINAPIError.invalidBaseURL
        }
        let isLocalDevelopmentHost = ["localhost", "127.0.0.1"].contains(host)
        guard scheme == "https" || (scheme == "http" && isLocalDevelopmentHost) else {
            throw ORIGINAPIError.insecureTransport
        }
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ORIGINAPIError.missingAPIKey
        }

        components.path = components.path
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        components.path = (components.path.isEmpty ? "" : "/" + components.path)
            + "/v1/chat/completions"
        guard let endpoint = components.url else {
            throw ORIGINAPIError.invalidBaseURL
        }

        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.httpBody = try JSONEncoder().encode(
            ORIGINChatRequest(
                model: model,
                conversation_id: conversationID,
                messages: messages,
                max_tokens: maxTokens,
                temperature: temperature,
                stream: false
            )
        )

        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ORIGINAPIError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            let body = try? JSONDecoder().decode(ORIGINAPIErrorBody.self, from: data)
            let fallback = String(data: data, encoding: .utf8) ?? "Unknown server error"
            throw ORIGINAPIError.server(status: http.statusCode, message: body?.displayMessage ?? fallback)
        }
        guard let decoded = try? JSONDecoder().decode(ORIGINChatResponse.self, from: data),
              let answer = decoded.choices.first?.message.content else {
            throw ORIGINAPIError.invalidResponse
        }
        return answer
    }

    @MainActor
    func sendStreaming(
        model: String = "origin-cycle122",
        baseURL: String,
        apiKey: String,
        messages: [ORIGINAPIMessage],
        conversationID: String? = nil,
        maxTokens: Int = 96,
        temperature: Double = 0.2,
        onDelta: (String) -> Void
    ) async throws -> String {
        let trimmedURL = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var components = URLComponents(string: trimmedURL),
              let scheme = components.scheme?.lowercased(),
              let host = components.host, !host.isEmpty else {
            throw ORIGINAPIError.invalidBaseURL
        }
        let isLocalDevelopmentHost = ["localhost", "127.0.0.1"].contains(host)
        guard scheme == "https" || (scheme == "http" && isLocalDevelopmentHost) else {
            throw ORIGINAPIError.insecureTransport
        }
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ORIGINAPIError.missingAPIKey
        }

        components.path = components.path.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        components.path = (components.path.isEmpty ? "" : "/" + components.path) + "/v1/chat/completions"
        guard let endpoint = components.url else { throw ORIGINAPIError.invalidBaseURL }

        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.httpBody = try JSONEncoder().encode(
            ORIGINChatRequest(
                model: model,
                conversation_id: conversationID,
                messages: messages,
                max_tokens: maxTokens,
                temperature: temperature,
                stream: true
            )
        )

        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ORIGINAPIError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            var errorData = Data()
            for try await byte in bytes { errorData.append(byte) }
            let body = try? JSONDecoder().decode(ORIGINAPIErrorBody.self, from: errorData)
            let fallback = String(data: errorData, encoding: .utf8) ?? "Unknown server error"
            throw ORIGINAPIError.server(status: http.statusCode, message: body?.displayMessage ?? fallback)
        }

        var answer = ""
        var receivedDone = false
        for try await line in bytes.lines {
            guard line.hasPrefix("data: ") else { continue }
            let payload = String(line.dropFirst(6))
            if payload == "[DONE]" {
                receivedDone = true
                break
            }
            guard let data = payload.data(using: .utf8),
                  let chunk = try? JSONDecoder().decode(ORIGINStreamChunk.self, from: data) else {
                throw ORIGINAPIError.invalidResponse
            }
            for choice in chunk.choices {
                if let content = choice.delta.content, !content.isEmpty {
                    answer += content
                    onDelta(content)
                }
            }
        }
        guard receivedDone else { throw ORIGINAPIError.invalidResponse }
        return answer
    }
}

enum ORIGINAPIKeychain {
    private static let service = "com.rihiii.origin.api"
    private static let account = "production-api-key"

    static func load() -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var result: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess,
              let data = result as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func save(_ key: String) throws {
        let data = Data(key.utf8)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]
        let attributes: [String: Any] = [kSecValueData as String: data]
        let status = SecItemUpdate(query as CFDictionary, attributes as CFDictionary)
        if status == errSecItemNotFound {
            var insert = query
            attributes.forEach { insert[$0.key] = $0.value }
            let addStatus = SecItemAdd(insert as CFDictionary, nil)
            guard addStatus == errSecSuccess else {
                throw NSError(domain: NSOSStatusErrorDomain, code: Int(addStatus))
            }
        } else if status != errSecSuccess {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(status))
        }
    }

    static func delete() {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]
        SecItemDelete(query as CFDictionary)
    }
}
