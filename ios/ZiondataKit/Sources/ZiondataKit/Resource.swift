import Foundation
import Observation

/// What a screen shows: the value, when it is from, and what went wrong.
@MainActor @Observable
public final class Resource<Value: Sendable> {
    public private(set) var value: Value?
    public private(set) var asOf: Date?
    public private(set) var error: String?
    public private(set) var isCached = false
    public private(set) var isLoading = false
    @ObservationIgnored private var generation = 0

    public init() {}

    public func load(_ fetch: () async throws -> Loaded<Value>) async {
        generation += 1
        let mine = generation
        isLoading = true
        do {
            let loaded = try await fetch()
            guard mine == generation else { return }
            value = loaded.value
            asOf = loaded.asOf
            isCached = loaded.fromCache
            error = loaded.error
        } catch is CancellationError {
        } catch {
            guard mine == generation else { return }
            self.error = error.localizedDescription
        }
        if mine == generation { isLoading = false }
    }

    /// Load now and then every `seconds`, until the surrounding task is cancelled.
    public func poll(every seconds: Double, _ fetch: () async throws -> Loaded<Value>) async {
        while !Task.isCancelled {
            await load(fetch)
            try? await Task.sleep(for: .seconds(seconds))
        }
    }

    public func clear() {
        generation += 1
        value = nil
        asOf = nil
        error = nil
        isCached = false
        isLoading = false
    }
}
