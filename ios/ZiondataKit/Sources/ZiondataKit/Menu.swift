import SwiftUI

/// The family menu pattern, shared by all four apps (Dec 2026 revamp):
///
/// - Tabs are the app's main jobs, named in plain words. The last tab is
///   always "More" (עוד), so a stranger knows where everything else lives.
/// - "More" is a list of named categories. Each category heading says
///   what kind of thing is inside ("Food prices", "Saved", "Data"), and
///   every row carries a one-line plain explanation under its name, so
///   nobody has to tap a row to learn what it does.
/// - The same row shape everywhere: symbol, name, explanation. Text wraps
///   at accessibility sizes instead of truncating, and VoiceOver reads
///   "name. explanation" as one element. Layout follows the app's
///   layout direction, so Hebrew reads right-to-left throughout.
///
/// An app declares its menu as data (`MenuCategory` / `MenuItem`) and
/// renders it with `MenuSection` / `MenuRow`. Declaring it as data is
/// what lets a unit test prove no feature was lost in a reshuffle:
/// every destination id the app had before must still be in the menu.

/// One menu row, as data. `id` is the navigation destination id (or a
/// tab/website id the app handles itself); titles are already localised
/// with `tr(...)` at the place the menu is declared.
public struct MenuItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let title: String
    public let detail: String
    public let symbol: String

    public init(id: String, title: String, detail: String, symbol: String) {
        self.id = id
        self.title = title
        self.detail = detail
        self.symbol = symbol
    }
}

/// One named group of menu rows, e.g. "Stores" or "About this data".
public struct MenuCategory: Identifiable, Equatable, Sendable {
    public let id: String
    public let title: String
    /// Optional plain sentence under the heading, shown as the section
    /// footer: what this group is for, in words a first-time visitor
    /// understands without knowing the site's vocabulary.
    public let detail: String?
    public let items: [MenuItem]

    public init(id: String, title: String, detail: String? = nil, items: [MenuItem]) {
        self.id = id
        self.title = title
        self.detail = detail
        self.items = items
    }
}

extension Array where Element == MenuCategory {
    /// Every destination id in the menu, in display order.
    public var menuItemIDs: [String] { flatMap { $0.items.map(\.id) } }

    /// True when no destination appears twice and no category is empty:
    /// the two ways a hand-edited menu quietly loses or repeats a screen.
    public var menuIsWellFormed: Bool {
        let ids = menuItemIDs
        return Set(ids).count == ids.count
            && Set(map(\.id)).count == count
            && allSatisfy { !$0.items.isEmpty }
    }
}

/// A category in a menu list: plain heading, rows, optional explanation
/// underneath. Use inside a `List`.
public struct MenuSection<Content: View>: View {
    let category: MenuCategory
    let content: Content

    public init(_ category: MenuCategory, @ViewBuilder content: () -> Content) {
        self.category = category
        self.content = content()
    }

    public init(title: String, detail: String? = nil,
                @ViewBuilder content: () -> Content) {
        self.category = MenuCategory(id: title, title: title, detail: detail, items: [])
        self.content = content()
    }

    public var body: some View {
        Section {
            content
        } header: {
            Text(category.title)
                .accessibilityAddTraits(.isHeader)
        } footer: {
            if let detail = category.detail {
                Text(detail)
            }
        }
    }
}

/// One menu row: symbol, name, and a one-line explanation that wraps
/// instead of truncating, so it survives Hebrew and accessibility text
/// sizes. Wrap it in a `NavigationLink`, `Button` or `Link`.
public struct MenuRow: View {
    let item: MenuItem

    public init(_ item: MenuItem) {
        self.item = item
    }

    public init(title: String, detail: String, symbol: String) {
        self.item = MenuItem(id: title, title: title, detail: detail, symbol: symbol)
    }

    public var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: item.symbol)
                .font(.body)
                .frame(minWidth: 28)
                .padding(.top, 2)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(item.title)
                    .font(.body.weight(.semibold))
                    .foregroundStyle(Theme.ink)
                    .fixedSize(horizontal: false, vertical: true)
                Text(item.detail)
                    .font(.caption)
                    .foregroundStyle(Theme.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(item.title). \(item.detail)")
    }
}

/// The "Cool 3D" map option as a menu row, for the Map category of a
/// More screen. Bound to the same `coolMap` default the map screens
/// read, so changing it here changes the map, and the 2D/3D button on
/// the map changes it here.
public struct CoolMapMenuToggle: View {
    @AppStorage("coolMap") private var cool = CoolMapToggle.initial

    public init() {}

    public var body: some View {
        Toggle(isOn: $cool) {
            MenuRow(title: tr("Cool 3D map", "מפה תלת־ממדית"),
                    detail: tr("Pitched 3D at city zoom, flat at country zoom. The 2D/3D button on the map does the same.",
                               "מפה מוטה בתלת־ממד בזום עירוני, שטוחה בזום ארצי. כפתור 2D/3D במפה עושה את אותו דבר."),
                    symbol: "cube")
        }
        .accessibilityHint(tr("Applies to this app's maps", "חל על מפות האפליקציה הזו"))
    }
}
