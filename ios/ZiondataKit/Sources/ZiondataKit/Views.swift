import SwiftUI

/// "As of 16:13", amber when it is the saved answer rather than a fresh one.
///
/// With `live: true` the age itself is shown and ticks every second — "As of
/// 21:13 · 42s ago" — turning amber past 90 seconds and red past 300, so a
/// feed falling behind is visible without doing clock arithmetic. Screens
/// whose data is not live (prices, timetables) leave it off: their age
/// growing on screen is not a fault.
public struct AsOfBar: View {
    let asOf: Date?
    let cached: Bool
    let note: String?
    let live: Bool
    /// Optional plain-text status word shown before "As of" (for example
    /// "Live", "Paused", "Saved copy"). Never a colour on its own.
    let status: String?

    public init(asOf: Date?, cached: Bool = false, note: String? = nil, live: Bool = false,
                status: String? = nil) {
        self.asOf = asOf
        self.cached = cached
        self.note = note
        self.live = live
        self.status = status
    }

    /// Freshness of a live age: green to 90s, amber to 300s, red beyond.
    public enum AgeLevel: Equatable, Sendable {
        case fresh, ageing, stale
    }

    public static func ageLevel(ageSeconds: Double) -> AgeLevel {
        if ageSeconds > 300 { return .stale }
        if ageSeconds > 90 { return .ageing }
        return .fresh
    }

    public static func ageText(ageSeconds: Double) -> String {
        let age = max(0, Int(ageSeconds.rounded()))
        if age < 60 { return tr("\(age)s ago", "לפני \(age) שנ׳") }
        return tr("\(age / 60)m \(age % 60)s ago", "לפני \(age / 60) דק׳ \(age % 60) שנ׳")
    }

    /// How often the age label needs to tick at a given age. Every second
    /// while fresh (the seconds are the point), then slower: a label
    /// reading "7m 12s ago" does not need sixty wake-ups a minute, and
    /// each one re-renders whatever screen carries the bar.
    public static func tickInterval(ageSeconds: Double) -> Double {
        if ageSeconds <= 90 { return 1 }
        if ageSeconds <= 300 { return 5 }
        return 15
    }

    private struct AgeSchedule: TimelineSchedule {
        let asOf: Date
        func entries(from startDate: Date, mode: Mode) -> Entries {
            Entries(asOf: asOf, upcoming: startDate)
        }
        struct Entries: Sequence, IteratorProtocol {
            let asOf: Date
            var upcoming: Date
            mutating func next() -> Date? {
                let current = upcoming
                let age = current.timeIntervalSince(asOf)
                upcoming = current.addingTimeInterval(AsOfBar.tickInterval(ageSeconds: age))
                return current
            }
        }
    }

    public var body: some View {
        if let asOf {
            if live {
                TimelineView(AgeSchedule(asOf: asOf)) { context in
                    bar(asOf: asOf, now: context.date)
                }
            } else {
                bar(asOf: asOf, now: nil)
            }
        }
    }

    private func bar(asOf: Date, now: Date?) -> some View {
        let age = now.map { $0.timeIntervalSince(asOf) }
        let level = age.map(Self.ageLevel(ageSeconds:))
        let dot: Color = level == .stale ? Theme.red
            : cached || level == .ageing ? Theme.amber : Theme.green
        // At accessibility text sizes the one-line capsule no longer fits:
        // stack the saved-copy/note under the time instead of clipping it.
        return ViewThatFits(in: .horizontal) {
            row(asOf: asOf, age: age, level: level, dot: dot, stacked: false)
            row(asOf: asOf, age: age, level: level, dot: dot, stacked: true)
        }
        .font(.caption)
        .foregroundStyle(Theme.ink2)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
        .accessibilityElement(children: .combine)
    }

    private func row(asOf: Date, age: Double?, level: AgeLevel?, dot: Color, stacked: Bool) -> some View {
        let head = HStack(spacing: 6) {
            Circle().fill(dot).frame(width: 7, height: 7)
            if let status { Text(status) }
            Text(tr("As of ", "נכון ל־") + Format.clock(asOf))
            if let age {
                Text("· " + Self.ageText(ageSeconds: age))
                    .foregroundStyle(level == .stale ? Theme.red
                                     : level == .ageing ? Theme.amber : Theme.ink2)
                    .monospacedDigit()
            }
            if !stacked {
                if cached { Text(tr("· saved copy", "· עותק שמור")) }
                // No line limit: a truncating note reports a fitting
                // width, so ViewThatFits never chose the stacked
                // variant and the note clipped ("46 with no known
                // tow…"). Fixed horizontally, an over-wide row
                // honestly does not fit and the stacked row is used.
                if let note { Text("· " + note).fixedSize(horizontal: true, vertical: false) }
            }
        }
        return Group {
            if stacked {
                VStack(alignment: .leading, spacing: 2) {
                    head
                    if cached { Text(tr("Saved copy", "עותק שמור")) }
                    if let note { Text(note).fixedSize(horizontal: false, vertical: true) }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                head
            }
        }
    }
}

public struct EmptyState: View {
    let title: String
    let symbol: String
    let message: String?
    let retry: (() -> Void)?

    public init(_ title: String, symbol: String, message: String? = nil, retry: (() -> Void)? = nil) {
        self.title = title
        self.symbol = symbol
        self.message = message
        self.retry = retry
    }

    public var body: some View {
        ContentUnavailableView {
            Label(title, systemImage: symbol)
        } description: {
            if let message { Text(message) }
        } actions: {
            if let retry {
                Button(tr("Try again", "לנסות שוב"), action: retry).buttonStyle(.borderedProminent)
            }
        }
    }
}

/// Loading, error and content for one `Resource`.
public struct ResourceView<Value: Sendable, Content: View>: View {
    let resource: Resource<Value>
    let retry: () -> Void
    let content: (Value) -> Content

    public init(_ resource: Resource<Value>, retry: @escaping () -> Void, @ViewBuilder content: @escaping (Value) -> Content) {
        self.resource = resource
        self.retry = retry
        self.content = content
    }

    public var body: some View {
        if let value = resource.value {
            content(value)
        } else if let error = resource.error {
            EmptyState(tr("Could not load", "הטעינה נכשלה"), symbol: "wifi.exclamationmark", message: error, retry: retry)
        } else {
            ProgressView(tr("Loading…", "טוען…")).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

public struct StatTile: View {
    let value: String
    let label: String
    let tint: Color

    public init(_ value: String, _ label: String, tint: Color = Theme.ink) {
        self.value = value
        self.label = label
        self.tint = tint
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value).font(.title2.weight(.bold)).monospacedDigit().foregroundStyle(tint)
                .lineLimit(1).minimumScaleFactor(0.6)
            Text(label).font(.caption).foregroundStyle(Theme.ink2).lineLimit(2)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .accessibilityElement(children: .combine)
    }
}
