import SwiftUI
import ZiondataKit

enum Screen: String {
    case map, airport, fleet, charts
}

@MainActor @Observable
final class Sky {
    let api = APIClient(baseURL: URL(string: "https://planes.ziondata.link")!)
    let live = Resource<Live>()
    let fleets = Resource<Fleets>()
    let world = Resource<WorldSnapshot>()
    private(set) var worldPlanes: [WorldPlane] = []

    func loadLive() async {
        await live.load { try await api.get("api/live") }
    }

    func loadFleets() async {
        await fleets.load { try await api.get("api/fleets") }
    }

    func loadWorld() async {
        await world.load { try await api.get("api/world") }
        worldPlanes = world.value?.planes() ?? []
    }
}

@main
struct SkyIsraelApp: App {
    @State private var sky = Sky()
    @State private var screen = Screen(rawValue: Launch.value("tab") ?? "") ?? .map
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            TabView(selection: $screen) {
                MapScreen()
                    .tabItem { Label(tr("Sky", "שמיים"), systemImage: "airplane") }.tag(Screen.map)
                AirportScreen()
                    .tabItem { Label(tr("Ben Gurion", "נתב״ג"), systemImage: "airplane.arrival") }.tag(Screen.airport)
                FleetScreen()
                    .tabItem { Label(tr("Our fleet", "הצי שלנו"), systemImage: "flag") }.tag(Screen.fleet)
                ChartsScreen()
                    .tabItem { Label(tr("Numbers", "נתונים"), systemImage: "chart.bar") }.tag(Screen.charts)
            }
            .environment(sky)
            .ziondataStyle(accent: Theme.sky)
            .task(id: phase) {
                // Refresh only while the app is on screen.
                guard phase == .active else { return }
                while !Task.isCancelled {
                    await sky.loadLive()
                    try? await Task.sleep(for: .seconds(20))
                }
            }
        }
    }
}
