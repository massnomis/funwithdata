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

    /// How long to wait before the next poll. Healthy: the rest of the
    /// interval (at least a breath). Failing: double per consecutive
    /// failure, capped at two minutes, so a down server is not hit
    /// every interval forever and the radio is not spun for nothing.
    /// The saved copy stays on screen, labelled, the whole time.
    public static func pollDelay(interval: Double, elapsed: Double,
                                 consecutiveFailures: Int) -> Double {
        let healthy = max(interval - elapsed, 1)
        guard consecutiveFailures > 0 else { return healthy }
        let backoff = interval * pow(2, Double(min(consecutiveFailures, 4)))
        return max(healthy, min(backoff, 120))
    }

    /// Load now and then every `seconds`, until the surrounding task is cancelled.
    /// The interval is the period, not the gap after a load: a slow fetch must not
    /// push every later refresh further behind the data. Failures back
    /// off (see `pollDelay`); the first success restores the interval.
    public func poll(every seconds: Double, _ fetch: () async throws -> Loaded<Value>) async {
        var failures = 0
        while !Task.isCancelled {
            let started = ContinuousClock.now
            await load(fetch)
            failures = error == nil ? 0 : failures + 1
            let elapsed = started.duration(to: .now)
            let elapsedSeconds = Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) / 1e18
            let delay = Self.pollDelay(interval: seconds, elapsed: elapsedSeconds,
                                       consecutiveFailures: failures)
            try? await Task.sleep(for: .seconds(delay))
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
