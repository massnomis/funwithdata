import SwiftUI
import ZiondataKit

/// One sky app (merged Dec 2026): Sky Radar keeps its name and bundle id,
/// and reads both sky services. planes.ziondata.link gives the live picture,
/// fleets, landings and numbers; flights.ziondata.link adds Israeli-airline
/// flight progress and the richer Ben Gurion board. Either service can be
/// down without taking the whole app with it.
enum Screen: String {
    case map, airport, airlines, more

    /// Launch tab names, including the old Numbers tab, which now
    /// opens More with Numbers pushed.
    init?(launchValue: String?) {
        switch launchValue {
        case "map", "world", "sky": self = .map
        case "airport", "board": self = .airport
        case "airlines", "flights", "fleet": self = .airlines
        case "more", "numbers", "charts": self = .more
        default: return nil
        }
    }
}

@MainActor @Observable
final class Radar {
    /// `-planesapi http://127.0.0.1:9` points a debug build at a dead
    /// server, to prove the cached/offline states honestly.
    let planesAPI: APIClient = {
        #if DEBUG
        if let local = Launch.value("planesapi").flatMap(URL.init(string:)) { return APIClient(baseURL: local) }
        #endif
        return APIClient(baseURL: URL(string: "https://planes.ziondata.link")!)
    }()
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

    var screen = Screen(launchValue: Launch.value("tab")) ?? .map
    /// The followed plane, shared so a row in any tab can start following
    /// and land the user on the map, like tapping a row on the websites.
    var followHex: String?
    var followMessage: String?
    var paused = false

    func follow(_ plane: Plane) {
        followHex = plane.hex
        followMessage = nil
        screen = .map
    }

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
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            TabView(selection: Binding(get: { radar.screen }, set: { radar.screen = $0 })) {
                MapScreen()
                    .tabItem { Label(tr("Live map", "מפה חיה"), systemImage: "airplane") }.tag(Screen.map)
                AirportScreen()
                    .tabItem { Label(tr("Ben Gurion", "נתב״ג"), systemImage: "airplane.arrival") }.tag(Screen.airport)
                AirlinesScreen()
                    .tabItem { Label(tr("Airlines", "חברות"), systemImage: "flag") }.tag(Screen.airlines)
                MoreScreen()
                    .tabItem { Label(tr("More", "עוד"), systemImage: "ellipsis.circle") }.tag(Screen.more)
            }
            .environment(radar)
            .ziondataStyle(accent: Theme.sky)
            // Two independent loops: the slow flights service (up to 90 s
            // timeout) must never stall the 20 s live map refresh.
            .task(id: phase) {
                guard phase == .active else { return }
                while !Task.isCancelled {
                    let started = ContinuousClock.now
                    if !radar.paused { await radar.loadLive() }
                    let rest = Duration.seconds(20) - started.duration(to: .now)
                    try? await Task.sleep(for: max(rest, .seconds(1)))
                }
            }
            .task(id: phase) {
                guard phase == .active else { return }
                while !Task.isCancelled {
                    let started = ContinuousClock.now
                    if !radar.paused {
                        async let airlines: Void = radar.loadAirlines()
                        async let board: Void = radar.loadBoard()
                        _ = await (airlines, board)
                    }
                    let rest = Duration.seconds(60) - started.duration(to: .now)
                    try? await Task.sleep(for: max(rest, .seconds(1)))
                }
            }
        }
    }
}
