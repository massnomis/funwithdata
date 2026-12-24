import SwiftUI

/// "As of 16:13", amber when it is the saved answer rather than a fresh one.
public struct AsOfBar: View {
    let asOf: Date?
    let cached: Bool
    let note: String?

    public init(asOf: Date?, cached: Bool = false, note: String? = nil) {
        self.asOf = asOf
        self.cached = cached
        self.note = note
    }

    public var body: some View {
        if let asOf {
            HStack(spacing: 6) {
                Circle().fill(cached ? Theme.amber : Theme.green).frame(width: 7, height: 7)
                Text(tr("As of ", "נכון ל־") + Format.clock(asOf))
                if cached { Text(tr("· saved copy", "· עותק שמור")) }
                if let note { Text("· " + note).lineLimit(1) }
            }
            .font(.caption)
            .foregroundStyle(Theme.ink2)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(.ultraThinMaterial, in: Capsule())
            .accessibilityElement(children: .combine)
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
