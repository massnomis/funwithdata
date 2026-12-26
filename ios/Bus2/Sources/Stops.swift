import SwiftUI
import ZiondataKit

struct StopRow: View {
    let stop: Stop

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(stop.name).font(.headline)
            Text([stop.city, stop.code.map { tr("Stop \($0)", "תחנה \($0)") }].compactMap { $0 }.joined(separator: " · "))
                .font(.caption).foregroundStyle(Theme.ink2)
            if let minutes = stop.walk?.minutes {
                Label(tr("About \(minutes) min walk", "כ־\(minutes) דק׳ הליכה"), systemImage: "figure.walk")
                    .font(.caption).foregroundStyle(Theme.green)
            }
        }
    }
}

struct StopBoardScreen: View {
    @Environment(Buses.self) private var buses
    let stop: Stop
    @State private var board = Resource<StopBoard>()

    var body: some View {
        ResourceView(board, retry: { Task { await load() } }) { value in
            List {
                Section(tr("Next 90 minutes, Israel time", "90 הדקות הקרובות, שעון ישראל")) {
                    if value.departures.isEmpty {
                        Text(tr("No departures in the next 90 minutes.", "אין יציאות ב־90 הדקות הקרובות.")).foregroundStyle(Theme.ink2)
                    }
                    ForEach(value.departures) { departure in
                        NavigationLink {
                            RouteScreen(line: departure.line, lineRef: departure.lineRef, operatorRef: departure.operatorRef)
                        } label: {
                            HStack(spacing: 12) {
                                Text(departure.line).font(.headline).monospacedDigit().foregroundStyle(.black)
                                    .frame(minWidth: 44).padding(.vertical, 4)
                                    .background(Theme.green, in: Capsule())
                                VStack(alignment: .leading) {
                                    Text(departure.to ?? "").font(.subheadline).lineLimit(1)
                                    Text(departure.operatorName ?? "").font(.caption).foregroundStyle(Theme.ink2)
                                }
                                Spacer()
                                VStack(alignment: .trailing) {
                                    if let minutes = departure.inMin { Text(tr("\(minutes) min", "\(minutes) דק׳")).font(.headline) }
                                    Text(Format.clock(departure.depart)).font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                            .accessibilityElement(children: .combine)
                        }
                    }
                }
            }
            .ziondataList()
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: board.asOf, cached: board.isCached) }
        }
        .navigationTitle(stop.name)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            Button {
                buses.savedStops.toggle(stop)
            } label: {
                Image(systemName: buses.savedStops.contains(stop.id) ? "star.fill" : "star")
            }
            .accessibilityLabel(tr("Save stop", "שמירת תחנה"))
        }
        .task { await board.poll(every: 45) { try await buses.api.get("api/stop-board", query: ["stop_id": "\(stop.id)"]) } }
    }

    private func load() async {
        await board.load { try await buses.api.get("api/stop-board", query: ["stop_id": "\(stop.id)"]) }
    }
}

struct StopsScreen: View {
    @Environment(Buses.self) private var buses
    @State private var query = Launch.value("q") ?? ""
    @State private var results = Resource<Stops>()
    @State private var path: [Int] = []

    var body: some View {
        NavigationStack(path: $path) {
            List {
                if query.trimmingCharacters(in: .whitespaces).count < 2 {
                    Section(tr("Saved stops", "תחנות שמורות")) {
                        if buses.savedStops.items.isEmpty {
                            Text(tr("Search for a stop by name, city or number, then tap the star.",
                                    "חפשו תחנה לפי שם, עיר או מספר, ולחצו על הכוכב."))
                                .foregroundStyle(Theme.ink2)
                        }
                        ForEach(buses.savedStops.items) { stop in NavigationLink(value: stop.id) { StopRow(stop: stop) } }
                    }
                } else {
                    Section(tr("Results", "תוצאות")) {
                        if let error = results.error { Text(error).foregroundStyle(Theme.amber) }
                        if results.value?.stops.isEmpty == true {
                            Text(tr("No stop matches.", "לא נמצאה תחנה.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(results.value?.stops ?? []) { stop in NavigationLink(value: stop.id) { StopRow(stop: stop) } }
                        if results.isLoading { ProgressView() }
                    }
                }
            }
            .ziondataList()
            .navigationTitle(tr("Stops", "תחנות"))
            .navigationDestination(for: Int.self) { id in
                if let stop = (results.value?.stops ?? []).first(where: { $0.id == id }) ?? buses.savedStops.items.first(where: { $0.id == id }) {
                    StopBoardScreen(stop: stop)
                }
            }
            .searchable(text: $query, prompt: tr("Stop name, city or number", "שם תחנה, עיר או מספר"))
            .task(id: query) {
                let term = query.trimmingCharacters(in: .whitespaces)
                guard term.count >= 2 else { results.clear(); return }
                try? await Task.sleep(for: .milliseconds(350))
                if Task.isCancelled { return }
                await results.load { try await buses.api.get("api/stops", query: ["q": term]) }
                if Launch.value("open") == "1", path.isEmpty, let first = results.value?.stops.first { path = [first.id] }
            }
        }
    }
}

struct NearScreen: View {
    /// When set, tapping a stop picks it (trip planner) instead of opening its board.
    var pick: ((Stop) -> Void)? = nil
    @Environment(Buses.self) private var buses
    @State private var location = LocationProvider()
    @State private var nearby = Resource<Stops>()
    @State private var around = Resource<BusFeed>()
    @State private var area: MapArea?

    var body: some View {
        NavigationStack {
            Group {
                if let here = location.location {
                    list(here.coordinate.latitude, here.coordinate.longitude)
                } else {
                    ContentUnavailableView {
                        Label(tr("Buses near you", "אוטובוסים בסביבה"), systemImage: "location.circle")
                    } description: {
                        Text(location.isDenied
                             ? tr("Location is off for Bus2. Turn it on in Settings to see stops near you, or search by name in Stops.",
                                  "המיקום כבוי עבור Bus2. אפשר להפעיל אותו בהגדרות, או לחפש לפי שם בלשונית תחנות.")
                             : tr("Allow location to list the closest stops and the buses around them. Your position is used only for this and is not saved.",
                                  "אשרו גישה למיקום כדי לראות את התחנות הקרובות והאוטובוסים שסביבן. המיקום משמש רק לזה ולא נשמר."))
                        if let error = location.error { Text(error) }
                    } actions: {
                        if location.isDenied {
                            Link(tr("Open Settings", "פתיחת ההגדרות"), destination: URL(string: UIApplication.openSettingsURLString)!)
                        } else {
                            Button(tr("Use my location", "להשתמש במיקום שלי")) { location.request() }.buttonStyle(.borderedProminent)
                        }
                    }
                }
            }
            .navigationTitle(tr("Near me", "לידי"))
            .onAppear { if location.isAllowed { location.request() } }
        }
    }

    private func list(_ lat: Double, _ lon: Double) -> some View {
        let query = ["lat": String(format: "%.4f", lat), "lon": String(format: "%.4f", lon)]
        let near = (around.value?.buses ?? []).filter { abs($0.lat - lat) < 0.008 && abs($0.lon - lon) < 0.009 }
        return List {
            Section {
                ZiondataMap(items: near.map { busItem($0) } + (nearby.value?.stops ?? []).compactMap { stop in
                    guard let y = stop.lat, let x = stop.lon else { return nil }
                    return MapItem(id: "stop\(stop.id)", lat: y, lon: x, title: stop.name, symbol: "mappin.circle.fill", color: 0x6EA8FF)
                }, initial: MapArea(lat: lat, lon: lon, latSpan: 0.012, lonSpan: 0.012), showsUser: true)
                .frame(height: 240)
                .listRowInsets(EdgeInsets())
            }
            if let warning = buses.feedWarning { Text(warning).font(.footnote).foregroundStyle(Theme.amber) }
            Section(tr("Closest stops", "התחנות הקרובות")) {
                if let error = nearby.error { Text(error).foregroundStyle(Theme.amber) }
                if nearby.value?.stops.isEmpty == true {
                    Text(tr("No stops within 800 m.", "אין תחנות ברדיוס 800 מטר.")).foregroundStyle(Theme.ink2)
                }
                ForEach(nearby.value?.stops ?? []) { stop in
                    if let pick {
                        Button { pick(stop) } label: { StopRow(stop: stop) }
                    } else {
                        NavigationLink { StopBoardScreen(stop: stop) } label: { StopRow(stop: stop) }
                    }
                }
                if nearby.isLoading && nearby.value == nil { ProgressView() }
            }
        }
        .ziondataList()
        .safeAreaInset(edge: .bottom) { AsOfBar(asOf: nearby.asOf, cached: nearby.isCached) }
        .task(id: query["lat"]! + query["lon"]!) {
            await nearby.load { try await buses.api.get("api/nearby", query: query) }
            await around.load {
                try await buses.api.get("api/area", query: ["y": "\(Int((lat * 10).rounded(.down)))", "x": "\(Int((lon * 10).rounded(.down)))"])
            }
        }
    }
}
