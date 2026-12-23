import SwiftUI
import ZiondataKit

enum Screen: String {
    case map, flights, world, board
}

@MainActor @Observable
final class Radar {
    /// `-api http://127.0.0.1:8765` points a debug build at apps/flight_radar/api.py on this Mac.
    let api = APIClient(baseURL: Launch.value("api").flatMap(URL.init(string:)) ?? URL(string: "https://flights.ziondata.link")!)
    let live = Resource<LiveAnswer>()
    let board = Resource<BoardAnswer>()
    let world = Resource<WorldSnapshot>()
    private(set) var worldPlanes: [WorldPlane] = []

    func loadLive() async { await live.load { try await api.get("api/live", timeout: 90) } }
    func loadBoard() async { await board.load { try await api.get("api/board", timeout: 60) } }
    func loadWorld() async {
        await world.load { try await api.get("api/world", timeout: 90) }
        worldPlanes = world.value?.planes() ?? []
    }

    var notLiveHint: String {
        tr("This app needs the Sky Radar data service, which is not published on flights.ziondata.link yet.",
           "האפליקציה צריכה את שירות הנתונים של מכ״ם השמיים, שעדיין לא פורסם ב־flights.ziondata.link.")
    }
}

@main
struct SkyRadarApp: App {
    @State private var radar = Radar()
    @State private var screen = Screen(rawValue: Launch.value("tab") ?? "") ?? .map
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            TabView(selection: $screen) {
                AirlinesMapScreen()
                    .tabItem { Label(tr("Ours live", "שלנו בשידור"), systemImage: "dot.radiowaves.left.and.right") }.tag(Screen.map)
                FlightsScreen()
                    .tabItem { Label(tr("Flights", "טיסות"), systemImage: "airplane") }.tag(Screen.flights)
                WorldScreen()
                    .tabItem { Label(tr("World", "עולם"), systemImage: "globe.europe.africa") }.tag(Screen.world)
                BoardScreen()
                    .tabItem { Label(tr("Board", "לוח טיסות"), systemImage: "list.bullet.rectangle") }.tag(Screen.board)
            }
            .environment(radar)
            .ziondataStyle(accent: Theme.gold)
            .task(id: phase) {
                guard phase == .active else { return }
                while !Task.isCancelled {
                    await radar.loadLive()
                    try? await Task.sleep(for: .seconds(30))
                }
            }
        }
    }
}

/// Error with the reason the service may be missing.
struct RadarContent<Value: Sendable, Content: View>: View {
    @Environment(Radar.self) private var radar
    let resource: Resource<Value>
    let retry: () async -> Void
    @ViewBuilder let content: (Value) -> Content

    var body: some View {
        if let value = resource.value {
            content(value)
        } else if let error = resource.error {
            EmptyState(tr("No data yet", "אין עדיין נתונים"), symbol: "antenna.radiowaves.left.and.right.slash",
                       message: radar.notLiveHint + "\n\n" + error) { Task { await retry() } }
        } else {
            ProgressView(tr("Loading…", "טוען…")).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}
