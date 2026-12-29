import SwiftUI
import ZiondataKit

enum Screen: String {
    case map, rankings, estimate, hot, more

    /// Launch tab names, including the old About tab, which now
    /// opens More with About the data pushed.
    init?(launchValue: String?) {
        switch launchValue {
        case "map": self = .map
        case "rankings": self = .rankings
        case "estimate": self = .estimate
        case "hot": self = .hot
        case "more", "about": self = .more
        default: return nil
        }
    }
}

/// The bundled nadlan2 snapshot, decoded once off the main thread: the
/// bundle is ~2.5 MB of JSON and geojson, and decoding it synchronously
/// in init held the first frame (and the launch screen) hostage. A
/// decode failure is shown, never papered over with invented figures.
@MainActor @Observable
final class NadlanData {
    private(set) var snapshot: Snapshot?
    private(set) var error: String?
    /// Last town picked on the price map, so Estimate opens on the
    /// town the person was just looking at instead of Jerusalem.
    var selectedTownCode: Int?

    func load() async {
        guard snapshot == nil, error == nil else { return }
        do {
            snapshot = try await Task.detached(priority: .userInitiated) {
                try Snapshot.load()
            }.value
        } catch {
            self.error = error.localizedDescription
        }
    }
}

@main
struct NadlanApp: App {
    @State private var data = NadlanData()
    @State private var screen = Screen(launchValue: Launch.value("tab")) ?? .map

    var body: some Scene {
        WindowGroup {
            Group {
                if let snapshot = data.snapshot {
                    TabView(selection: $screen) {
                        MapScreen(snapshot: snapshot, data: data)
                            .tabItem { Label(NadlanMenuNames.map, systemImage: "map") }.tag(Screen.map)
                        RankingsScreen(snapshot: snapshot)
                            .tabItem { Label(NadlanMenuNames.rankings, systemImage: "list.number") }.tag(Screen.rankings)
                        EstimateScreen(snapshot: snapshot, data: data)
                            .tabItem { Label(NadlanMenuNames.estimate, systemImage: "house") }.tag(Screen.estimate)
                        HotScreen(snapshot: snapshot)
                            .tabItem { Label(NadlanMenuNames.hot, systemImage: "flame") }.tag(Screen.hot)
                        MoreScreen(snapshot: snapshot, screen: $screen)
                            .tabItem { Label(NadlanMenuNames.more, systemImage: "ellipsis.circle") }.tag(Screen.more)
                    }
                } else if let error = data.error {
                    EmptyState(tr("Could not read the bundled data", "לא ניתן לקרוא את הנתונים בחבילה"),
                               symbol: "doc.badge.exclamationmark", message: error)
                } else {
                    ProgressView(tr("Loading prices…", "טוען מחירים…"))
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .task { await data.load() }
            .ziondataStyle(accent: Color(hex: Ramp.accent))
        }
    }
}

/// "Records to 17 Sep 2026 · bundled snapshot" — on every screen, so the
/// age of the figures is never a guess. It sits in the bottom safe-area
/// inset (list content scrolls clear of it) and is dismissible for the
/// rest of this launch, so it never permanently covers a row; the next
/// launch shows it again, because a stale snapshot must not look fresh.
struct DealsThroughBar: View {
    let snapshot: Snapshot
    @State private var dismissed = DealsThroughBar.dismissedThisLaunch
    private static var dismissedThisLaunch = false

    var body: some View {
        if !dismissed {
            HStack(spacing: 6) {
                Circle().fill(Theme.amber).frame(width: 7, height: 7)
                Text(tr("Records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) · snapshot, not live",
                        "עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) · תמונת־מצב, לא חי")
                     + ageSuffix)
                    // At AX sizes the pill ballooned over content:
                    // the words wrap inside the pill instead.
                    .fixedSize(horizontal: false, vertical: true)
                Button {
                    DealsThroughBar.dismissedThisLaunch = true
                    dismissed = true
                } label: {
                    Image(systemName: "xmark.circle.fill")
                }
                .accessibilityLabel(tr("Hide the snapshot-date pill for this session",
                                       "הסתרת תג תאריך הנתונים להפעלה זו"))
            }
            .font(.caption)
            .foregroundStyle(Theme.ink2)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            .padding(.horizontal, 12)
        }
    }

    /// Once the records are over two months old, say so in days: a
    /// stale snapshot must not look the same as a fresh one.
    private var ageSuffix: String {
        guard let days = Fmt.snapshotAgeDays(dealsThrough: snapshot.meta.dealsThrough),
              days > 60 else { return "" }
        return tr(" · \(days)d old", " · לפני \(days) ימים")
    }
}

/// A gated change: the percentage when both years are reliable, a dash
/// otherwise. The reason for a dash is spelled out on the town screen.
struct ChangeChip: View {
    let label: String
    let value: Double?

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(Fmt.pct(value))
                .font(.headline).monospacedDigit()
                // Same direction as the map: falling green, rising red.
                .foregroundStyle(value == nil ? Theme.ink2 : (value! > 0 ? Theme.red : Theme.green))
            Text(label).font(.caption).foregroundStyle(Theme.ink2)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(value == nil
            ? "\(label): " + tr("not shown, too few sales", "לא מוצג, מעט מדי מכירות")
            : "\(label): \(Fmt.pct(value))")
    }
}

struct TownRow: View {
    let snapshot: Snapshot
    let town: Town
    var rank: Int?
    /// Keep the rank column's width for unranked rows (rise rankings), so
    /// town names stay aligned whether or not a row carries a number.
    var reserveRankSpace = false

    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 4))
            : AnyLayout(HStackLayout(spacing: 10))
        layout {
            if let rank {
                Text("\(rank)").font(.headline).monospacedDigit().foregroundStyle(Theme.ink2)
                    .frame(minWidth: 28, alignment: .trailing)
            } else if reserveRankSpace {
                Text("").frame(minWidth: 28)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(town.name).font(.headline).lineLimit(1).minimumScaleFactor(0.8)
                Text(subtitle).font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            .layoutPriority(1)
            if !dynamicTypeSize.isAccessibilitySize { Spacer() }
            VStack(alignment: .trailing, spacing: 2) {
                Text(Fmt.ppm(town.ppm)).font(.headline).monospacedDigit()
                    .lineLimit(1).minimumScaleFactor(0.8)
                Text(Fmt.ils(town.price)).font(.caption).foregroundStyle(Theme.ink2).monospacedDigit()
                    .lineLimit(1)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var subtitle: String {
        var parts: [String] = []
        if town.ppmYear != snapshot.meta.latestFullYear {
            parts.append(tr("latest figure \(town.ppmYear)", "נתון אחרון \(town.ppmYear)"))
        } else if snapshot.isBelowGate(town) {
            parts.append(tr("\(Fmt.count(town.cleanSales)) sales in \(town.ppmYear) · below the \(Gate.townSales)-sale gate, not ranked",
                            "\(Fmt.count(town.cleanSales)) מכירות ב־\(town.ppmYear) · מתחת לסף \(Gate.townSales) המכירות, לא מדורג"))
        } else if !town.reliable {
            parts.append(tr("few sales", "מעט מכירות"))
        } else {
            parts.append(tr("\(Fmt.count(town.cleanSales)) sales in \(town.ppmYear)",
                            "\(Fmt.count(town.cleanSales)) מכירות ב־\(town.ppmYear)"))
        }
        if town.largeHomes {
            parts.append(tr("large homes", "בתים גדולים"))
        }
        return parts.joined(separator: " · ")
    }
}

/// Searchable town list, shared by the map and the estimator. Unreliable
/// towns stay findable, labelled; they are never silently dropped.
struct TownPicker: View {
    let snapshot: Snapshot
    let pick: (Town) -> Void
    @State private var query = Launch.value("query") ?? ""
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                if filtered.isEmpty {
                    Text(tr("No towns match “\(query)”. Try the Hebrew or English name.",
                            "אין יישובים שמתאימים ל״\(query)״. נסו את השם בעברית או באנגלית."))
                        .foregroundStyle(Theme.ink2)
                }
                ForEach(filtered) { town in
                    Button { pick(town) } label: { TownRow(snapshot: snapshot, town: town) }
                        .foregroundStyle(Theme.ink)
                }
            }
            .ziondataList()
            .searchable(text: $query, prompt: tr("Town, in English or Hebrew", "יישוב, בעברית או באנגלית"))
            .navigationTitle(tr("Towns", "יישובים"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(tr("Cancel", "ביטול")) { dismiss() }
                }
            }
        }
    }

    private var filtered: [Town] {
        // Gate-passing towns first, then below-gate, then the rest:
        // every town stays findable, labelled by its row.
        func tier(_ town: Town) -> Int {
            if snapshot.passesGate(town) { return 0 }
            if snapshot.isBelowGate(town) { return 1 }
            return 2
        }
        let sorted = snapshot.towns.sorted {
            if tier($0) != tier($1) { return tier($0) < tier($1) }
            return ($0.cleanSales ?? 0) > ($1.cleanSales ?? 0)
        }
        guard !query.isEmpty else { return sorted }
        return sorted.filter { $0.matches(searchQuery: query) }
    }
}
