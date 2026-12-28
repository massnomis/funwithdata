import SwiftUI
import ZiondataKit

enum Screen: String {
    case map, trip, stops, lines, more

    /// Launch tab names, including the old Delays tab (`alerts`),
    /// which now opens More with Delays pushed.
    init?(launchValue: String?) {
        switch launchValue {
        case "map": self = .map
        case "trip": self = .trip
        case "stops": self = .stops
        case "lines": self = .lines
        case "more", "alerts", "delays": self = .more
        case "corridors": self = .trip
        default: return nil
        }
    }
}

@MainActor @Observable
final class Buses {
    let api = APIClient(baseURL: URL(string: "https://bus2.ziondata.link")!)
    let savedStops = SavedList<Stop>(key: "savedStops")
    let savedLines = SavedList<SavedLine>(key: "savedLines")
    /// Stops/lines picked recently, most recent first, for typeahead.
    let recentStops = SavedList<Stop>(key: "recentStops")
    let recentLines = SavedList<SavedLine>(key: "recentLines")

    func recordRecent(_ stop: Stop) {
        recentStops.replaceAll(Recents.merged(recentStops.items, adding: stop))
    }

    func recordRecentLine(_ line: String) {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return }
        recentLines.replaceAll(Recents.merged(recentLines.items, adding: SavedLine(line: trimmed)))
    }
    let status = Resource<FeedStatus>()
    /// A race from a `bus2://race/...` link or a tapped race alert,
    /// waiting to be opened from the trip tab.
    var pendingRaceIDs: [Int]?
    /// The live map's Busy corridors chip (or `-tab corridors`) asks
    /// the planner tab to push the corridors screen.
    var pendingCorridors = Launch.value("tab") == "corridors"

    init() {
        #if DEBUG
        // Screenshot seed: `-seedrecents 1` fills recent stops so the
        // typeahead can be shown without waiting on the network.
        if Launch.value("seedrecents") == "1", recentStops.items.isEmpty {
            recentStops.replaceAll([
                Stop(id: 1, code: "20700", name: "אבן גבירול/ארלוזורוב", city: "תל אביב יפו",
                     address: nil, street: nil, lat: 32.0849, lon: 34.7818, distanceM: nil, walk: nil),
                Stop(id: 2, code: "3206", name: "ארלוזורוב/בן יהודה", city: "הרצליה",
                     address: nil, street: nil, lat: 32.1603, lon: 34.8448, distanceM: nil, walk: nil),
                Stop(id: 3, code: "27997", name: "ת. רכבת תל אביב - סבידור", city: "תל אביב יפו",
                     address: nil, street: nil, lat: 32.0828, lon: 34.7966, distanceM: nil, walk: nil),
            ])
        }
        #endif
    }

    func loadStatus() async {
        await status.load { try await api.get("api/status") }
    }

    /// Shown wherever live positions are: the feed upstream sometimes stops.
    var feedWarning: String? {
        guard let status = status.value, status.feedStopped == true || status.positionsStale == true else { return nil }
        let newest = Format.clock(status.feedNewestPing)
        if let age = status.feedAgeS, age >= 120 {
            return tr("The bus position feed is behind. Newest report: \(newest), \(age / 60) min ago.",
                      "נתוני המיקום של האוטובוסים מתעכבים. הדיווח האחרון: \(newest), לפני \(age / 60) דק׳.")
        }
        return tr("The bus position feed is behind. Newest report: \(newest).",
                  "נתוני המיקום של האוטובוסים מתעכבים. הדיווח האחרון: \(newest).")
    }
}

@main
struct Bus2App: App {
    @State private var buses = Buses()
    @State private var screen = Screen(launchValue: Launch.value("tab")) ?? .map

    var body: some Scene {
        WindowGroup {
            TabView(selection: $screen) {
                LiveMapScreen(screen: $screen)
                    .tabItem { Label(tr("Live map", "מפה חיה"), systemImage: "bus.fill") }.tag(Screen.map)
                TripScreen()
                    .tabItem { Label(tr("Plan trip", "תכנון נסיעה"), systemImage: "arrow.triangle.swap") }.tag(Screen.trip)
                StopsScreen()
                    .tabItem { Label(tr("Stops", "תחנות"), systemImage: "signpost.right") }.tag(Screen.stops)
                LinesScreen()
                    .tabItem { Label(tr("Lines", "קווים"), systemImage: "point.topleft.down.to.point.bottomright.curvepath") }.tag(Screen.lines)
                MoreScreen(screen: $screen)
                    .tabItem { Label(tr("More", "עוד"), systemImage: "ellipsis.circle") }.tag(Screen.more)
            }
            .environment(buses)
            .ziondataStyle()
            .task { await buses.loadStatus() }
            .onOpenURL { url in
                // bus2://race/from1,to1,from2,to2 (the shareable web
                // link opens the website; universal links need signing
                // plus a website file, out of scope here).
                if let ids = RaceLink.parse(url) {
                    buses.pendingRaceIDs = ids
                    screen = .trip
                }
            }
            .task {
                RaceNotifier.shared.onOpenRace = { ids in
                    buses.pendingRaceIDs = ids
                    screen = .trip
                }
            }
        }
    }
}
