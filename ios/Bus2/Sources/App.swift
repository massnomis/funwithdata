import SwiftUI
import ZiondataKit

enum Screen: String {
    case map, trip, stops, lines, alerts
}

@MainActor @Observable
final class Buses {
    let api = APIClient(baseURL: URL(string: "https://bus2.ziondata.link")!)
    let savedStops = SavedList<Stop>(key: "savedStops")
    let savedLines = SavedList<SavedLine>(key: "savedLines")
    let status = Resource<FeedStatus>()

    func loadStatus() async {
        await status.load { try await api.get("api/status") }
    }

    /// Shown wherever live positions are: the feed upstream sometimes stops.
    var feedWarning: String? {
        guard let status = status.value, status.feedStopped == true || status.positionsStale == true else { return nil }
        let newest = Format.clock(status.feedNewestPing)
        return tr("The bus position feed is behind. Newest report: \(newest).",
                  "נתוני המיקום של האוטובוסים מתעכבים. הדיווח האחרון: \(newest).")
    }
}

@main
struct Bus2App: App {
    @State private var buses = Buses()
    @State private var screen = Screen(rawValue: Launch.value("tab") ?? "") ?? .map

    var body: some Scene {
        WindowGroup {
            TabView(selection: $screen) {
                LiveMapScreen()
                    .tabItem { Label(tr("Live map", "מפה חיה"), systemImage: "bus.fill") }.tag(Screen.map)
                TripScreen()
                    .tabItem { Label(tr("Trip", "מסלול"), systemImage: "arrow.triangle.swap") }.tag(Screen.trip)
                StopsScreen()
                    .tabItem { Label(tr("Stops", "תחנות"), systemImage: "signpost.right") }.tag(Screen.stops)
                LinesScreen()
                    .tabItem { Label(tr("Lines", "קווים"), systemImage: "point.topleft.down.to.point.bottomright.curvepath") }.tag(Screen.lines)
                AlertsScreen()
                    .tabItem { Label(tr("Delays", "עיכובים"), systemImage: "exclamationmark.triangle") }.tag(Screen.alerts)
            }
            .environment(buses)
            .ziondataStyle()
            .task { await buses.loadStatus() }
        }
    }
}
