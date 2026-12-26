import SwiftUI
import ZiondataKit

/// One sky app (merged Dec 2026): Sky Radar keeps its name and bundle id,
/// and reads both sky services. planes.ziondata.link gives the live picture,
/// fleets, landings and numbers; flights.ziondata.link adds Israeli-airline
/// flight progress and the richer Ben Gurion board. Either service can be
/// down without taking the whole app with it.
enum Screen: String {
    case map, airport, airlines, numbers

    init?(launchValue: String?) {
        switch launchValue {
        case "map", "world": self = .map
        case "airport", "board": self = .airport
        case "airlines", "flights", "fleet": self = .airlines
        case "numbers", "charts": self = .numbers
        default: return nil
        }
    }
}

@MainActor @Observable
final class Radar {
    let planesAPI = APIClient(baseURL: URL(string: "https://planes.ziondata.link")!)
    /// `-api http://127.0.0.1:8765` points a debug build at apps/flight_radar/api.py on this Mac.
    let flightsAPI: APIClient = {
        #if DEBUG
        if let local = Launch.value("api").flatMap(URL.init(string:)) { return APIClient(baseURL: local) }
        #endif
        return APIClient(baseURL: URL(string: "https://flights.ziondata.link")!)
    }()

    /// Live picture from planes.ziondata.link (summary, inbound, schedule, landings).
    let live = Resource<Live>()
    /// Israeli-airline flights with route progress, from flights.ziondata.link.
    let airlines = Resource<LiveAnswer>()
    /// Ben Gurion board from flights.ziondata.link (city, code, operator).
    let board = Resource<BoardAnswer>()
    let fleets = Resource<Fleets>()
    let world = Resource<WorldSnapshot>()
    private(set) var worldPlanes: [WorldPlane] = []

    func loadLive() async { await live.load { try await planesAPI.get("api/live") } }
    func loadAirlines() async { await airlines.load { try await flightsAPI.get("api/live", timeout: 90) } }
    func loadBoard() async { await board.load { try await flightsAPI.get("api/board", timeout: 60) } }
    func loadFleets() async { await fleets.load { try await planesAPI.get("api/fleets") } }
    func loadWorld() async {
        await world.load { try await planesAPI.get("api/world") }
        worldPlanes = world.value?.planes() ?? []
    }
}

@main
struct SkyRadarApp: App {
    @State private var radar = Radar()
    @State private var screen = Screen(launchValue: Launch.value("tab")) ?? .map
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            TabView(selection: $screen) {
                MapScreen()
                    .tabItem { Label(tr("Sky", "שמיים"), systemImage: "airplane") }.tag(Screen.map)
                AirportScreen()
                    .tabItem { Label(tr("Ben Gurion", "נתב״ג"), systemImage: "airplane.arrival") }.tag(Screen.airport)
                AirlinesScreen()
                    .tabItem { Label(tr("Airlines", "חברות"), systemImage: "flag") }.tag(Screen.airlines)
                ChartsScreen()
                    .tabItem { Label(tr("Numbers", "נתונים"), systemImage: "chart.bar") }.tag(Screen.numbers)
            }
            .environment(radar)
            .ziondataStyle(accent: Theme.sky)
            .task(id: phase) {
                // Refresh only while the app is on screen.
                guard phase == .active else { return }
                var tick = 0
                while !Task.isCancelled {
                    // Planes every 20s; the slower flights service every ~60s,
                    // so board and airline progress never pose as fresh for hours.
                    if tick % 3 == 0 {
                        async let live: Void = radar.loadLive()
                        async let airlines: Void = radar.loadAirlines()
                        async let board: Void = radar.loadBoard()
                        _ = await (live, airlines, board)
                    } else {
                        await radar.loadLive()
                    }
                    tick += 1
                    try? await Task.sleep(for: .seconds(20))
                }
            }
        }
    }
}
