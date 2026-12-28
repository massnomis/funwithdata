import CryptoKit
import Foundation

/// A server answer plus when it was fetched. `error` is set when the fetch failed
/// and `value` is the last good answer from disk.
public struct Loaded<Value: Sendable>: Sendable {
    public let value: Value
    public let asOf: Date
    public let fromCache: Bool
    public let error: String?

    public init(value: Value, asOf: Date, fromCache: Bool = false, error: String? = nil) {
        self.value = value
        self.asOf = asOf
        self.fromCache = fromCache
        self.error = error
    }
}

public struct APIError: LocalizedError, Sendable {
    public let message: String
    public let status: Int?
    public var errorDescription: String? { message }
    public init(_ message: String, status: Int? = nil) {
        self.message = message
        self.status = status
    }
}

public protocol HTTPTransport: Sendable {
    func data(for request: URLRequest) async throws -> (Data, URLResponse)
}

extension URLSession: HTTPTransport {}

/// Read-only JSON client. Every good answer is kept on disk and served again,
/// marked as cached, when the server cannot be reached.
public actor APIClient {
    public let baseURL: URL
    private let transport: HTTPTransport
    private let cacheDirectory: URL
    /// Hash of the last answer written per cache file, so a poll that
    /// returns the same bytes does not rewrite the file every cycle.
    private var writtenHashes: [String: String] = [:]

    public init(baseURL: URL, transport: HTTPTransport = URLSession.shared, cacheDirectory: URL? = nil) {
        self.baseURL = baseURL
        self.transport = transport
        let root = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        self.cacheDirectory = cacheDirectory ?? root.appendingPathComponent("ziondata", isDirectory: true)
        try? FileManager.default.createDirectory(at: self.cacheDirectory, withIntermediateDirectories: true)
    }

    public static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    public func get<T: Decodable & Sendable>(
        _ path: String, query: [String: String] = [:], timeout: TimeInterval = 45
    ) async throws -> Loaded<T> {
        var request = URLRequest(url: url(path, query))
        request.timeoutInterval = timeout
        // Live answers must never come from URLSession's own cache: the disk
        // copy below is the fallback, and it is labelled with its real age.
        request.cachePolicy = .reloadIgnoringLocalCacheData
        return try await load(request)
    }

    public func post<T: Decodable & Sendable, Body: Encodable & Sendable>(
        _ path: String, body: Body, timeout: TimeInterval = 90
    ) async throws -> Loaded<T> {
        var request = URLRequest(url: url(path, [:]))
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        request.httpBody = try encoder.encode(body)
        return try await load(request)
    }

    func url(_ path: String, _ query: [String: String]) -> URL {
        var parts = URLComponents(url: baseURL.appendingPathComponent(path), resolvingAgainstBaseURL: false)!
        if !query.isEmpty {
            parts.queryItems = query.sorted { $0.key < $1.key }.map { URLQueryItem(name: $0.key, value: $0.value) }
        }
        return parts.url!
    }

    private func cacheFile(_ request: URLRequest) -> URL {
        var key = Data((request.url?.absoluteString ?? "").utf8)
        key.append(request.httpBody ?? Data())
        let name = SHA256.hash(data: key).map { String(format: "%02x", $0) }.joined()
        return cacheDirectory.appendingPathComponent(name + ".json")
    }

    private func load<T: Decodable & Sendable>(_ request: URLRequest) async throws -> Loaded<T> {
        let file = cacheFile(request)
        do {
            let (data, response) = try await transport.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 200
            guard (200..<300).contains(status) else {
                throw APIError(Self.serverMessage(data) ?? "HTTP \(status)", status: status)
            }
            let value = try Self.decoder().decode(T.self, from: data)
            let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            if writtenHashes[file.lastPathComponent] != hash {
                writtenHashes[file.lastPathComponent] = hash
                try? data.write(to: file, options: .atomic)
            }
            return Loaded(value: value, asOf: Date())
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            let message = Self.describe(error)
            if let data = try? Data(contentsOf: file),
               let value = try? Self.decoder().decode(T.self, from: data) {
                let saved = (try? file.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
                return Loaded(value: value, asOf: saved ?? .distantPast, fromCache: true, error: message)
            }
            throw APIError(message, status: (error as? APIError)?.status)
        }
    }

    /// FastAPI says `detail`, the other servers say `error`.
    static func serverMessage(_ data: Data) -> String? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return (object["detail"] as? String) ?? (object["error"] as? String)
    }

    static func describe(_ error: Error) -> String {
        if let error = error as? APIError { return error.message }
        if error is DecodingError { return tr("The server sent an answer this app cannot read.", "התקבלה תשובה שהאפליקציה לא מצליחה לקרוא.") }
        return error.localizedDescription
    }
}
