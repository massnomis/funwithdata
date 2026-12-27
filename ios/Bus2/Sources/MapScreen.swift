import CoreLocation
import SwiftUI
import ZiondataKit

func busItem(_ bus: Bus, clusters: Bool = false, label: Bool = true) -> MapItem {
    // Same colours as the bus2 website: grey stopped, green moving,
    // orange fast, red ring when late by 5+ minutes.
    let late = (bus.delayMin ?? 0) >= 5
    let speed = bus.speed ?? 0
    let color: UInt32 = speed >= 40 ? 0xE76624 : speed >= 3 ? 0x4CCB7A : 0x8A8A8A
    // No public line number: a plain dot, not a long internal reference.
    return MapItem(id: bus.id, lat: bus.lat, lon: bus.lon,
                   title: bus.lineName.map { tr("Line \($0)", "קו \($0)") } ?? tr("Bus", "אוטובוס"),
                   subtitle: bus.to ?? "", color: color, label: label ? bus.lineName : nil, clusters: clusters, ring: late)
}

struct LiveMapScreen: View {
    @Environment(Buses.self) private var buses
    @Environment(\.scenePhase) private var phase
    @State private var area = MapArea(lat: 32.075, lon: 34.79, latSpan: 0.05, lonSpan: 0.05)
    @State private var found: [Bus] = []
    @State private var asOf: Date?
    @State private var cached = false
    @State private var error: String?
    @State private var selected: Bus?
    @State private var filter = Launch.value("line") ?? ""
    @State private var cool = CoolMapToggle.initial
    @State private var clustersOn = false
    @State private var location = LocationProvider()
    @State private var focus: MapArea?
    @State private var wantNearMe = false
    @State private var traffic = false
    @State private var trafficNote: String?

    private var tooWide: Bool { area.latSpan > 0.35 }

    private var filterEmpty: Bool { filter.trimmingCharacters(in: .whitespaces).isEmpty }

    /// Zoomed out, hundreds of labels are an unreadable pile: cluster and
    /// cap what is drawn. One filtered line always shows in full.
    private var clusters: Bool { clustersOn && filterEmpty }

    private var inside: [Bus] {
        let wanted = filter.trimmingCharacters(in: .whitespaces)
        // Sorted by id so the capped subset is stable between refreshes,
        // not whichever buses the dictionary happened to yield first.
        return found.filter { area.contains(lat: $0.lat, lon: $0.lon) && (wanted.isEmpty || $0.lineName == wanted) }
            .sorted { $0.id < $1.id }
    }

    private var shown: [Bus] {
        Array(inside.prefix(LiveMapRules.cap(span: area.latSpan, filterEmpty: filterEmpty)))
    }

    /// Say when the cap hides buses: "350 buses shown" alone reads as all of them.
    private var shownNote: String {
        if shown.count < inside.count {
            return tr("\(shown.count) of \(inside.count) buses shown — zoom in or filter a line",
                      "\(shown.count) מתוך \(inside.count) אוטובוסים מוצגים — התקרבו או סננו קו")
        }
        return tr("\(shown.count) buses shown", "\(shown.count) אוטובוסים מוצגים")
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: tooWide ? [] : shown.map { busItem($0, clusters: clusters, label: LiveMapRules.showsLabels(span: area.latSpan, filterEmpty: filterEmpty)) },
                        initial: MapArea(lat: 32.075, lon: 34.79, latSpan: 0.05, lonSpan: 0.05),
                        circles: traffic && !tooWide ? trafficCircles : [],
                        focus: focus, showsUser: location.isAllowed,
                        cool: cool, onSelect: { id in selected = found.first { $0.id == id } },
                        onSelectCircle: { id in
                            if let cell = LiveMapRules.trafficCells(found).first(where: { $0.id == id }) {
                                trafficNote = tr("~\(cell.speed) km/h · median of \(cell.buses) moving buses",
                                                 "כ־\(cell.speed) קמ״ש · חציון של \(cell.buses) אוטובוסים בתנועה")
                            }
                        },
                        onRegion: { newArea in
                            area = newArea
                            clustersOn = LiveMapRules.clusters(span: newArea.latSpan, filterEmpty: filterEmpty, current: clustersOn)
                        })
                .ignoresSafeArea(edges: .top)
            VStack(spacing: 8) {
                TextField(tr("Show one line, e.g. 5", "להציג קו אחד, למשל 5"), text: $filter)
                    .padding(10)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .submitLabel(.done)
                if tooWide {
                    notice(tr("Zoom in to see buses.", "התקרבו כדי לראות אוטובוסים."))
                } else if let error {
                    notice(error)
                } else if let warning = buses.feedWarning {
                    notice(warning)
                }
                if asOf == nil && error == nil && !tooWide {
                    HStack { ProgressView(); Text(tr("Loading buses…", "טוען אוטובוסים…")).font(.footnote) }
                        .padding(8).background(.ultraThinMaterial, in: Capsule())
                }
                AsOfBar(asOf: asOf, cached: cached, note: shownNote)
                legend
                if let trafficNote, traffic { notice(trafficNote) }
            }
            .padding(.horizontal)
            VStack { Spacer(); HStack {
                Button {
                    wantNearMe = true
                    if let here = location.location { goNearMe(here) } else { location.request() }
                } label: {
                    Label(tr("Near me", "לידי"), systemImage: "location.fill")
                        .font(.footnote.bold()).padding(.horizontal, 12).padding(.vertical, 10)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                .accessibilityHint(tr("Centre the map on your location", "מרכוז המפה על המיקום שלכם"))
                Button {
                    traffic.toggle()
                    if !traffic { trafficNote = nil }
                } label: {
                    Label(tr("Traffic", "תנועה"), systemImage: "gauge.with.dots.needle.33percent")
                        .font(.footnote.bold()).padding(.horizontal, 12).padding(.vertical, 10)
                        .background(traffic ? Theme.green.opacity(0.35) : Color.clear, in: Capsule())
                        .background(.ultraThinMaterial, in: Capsule())
                }
                .accessibilityHint(tr("Show traffic-speed discs from moving buses", "הצגת דיסקיות מהירות תנועה מאוטובוסים בתנועה"))
                Spacer(); CoolMapToggle(cool: $cool)
            } }
                .padding()
            if location.isDenied && wantNearMe {
                VStack { Spacer()
                    notice(tr("Location is off for Bus2. Turn it on in Settings, or pan the map.", "המיקום כבוי עבור Bus2. אפשר להפעיל אותו בהגדרות, או להזיז את המפה."))
                        .padding(.bottom, 64)
                }
            }
        }
        .onChange(of: location.location?.timestamp) { _, _ in
            if wantNearMe, let here = location.location { goNearMe(here) }
        }
        .sheet(item: $selected) { BusDetail(bus: $0).presentationDetents([.medium, .large]) }
        .task(id: "\(area)|\(phase == .active)") {
            guard phase == .active, !tooWide else { return }
            try? await Task.sleep(for: .milliseconds(400))  // wait for the map to settle
            while !Task.isCancelled {
                await load()
                try? await Task.sleep(for: .seconds(45))
            }
        }
    }

    /// Traffic discs under the buses, OG colours: green 30+, amber
    /// 15-30, red under 15 km/h, radius 220 m.
    private var trafficCircles: [MapCircle] {
        LiveMapRules.trafficCells(found).map { cell in
            let fill: UInt32 = cell.speed >= 30 ? 0x4CCB7A : cell.speed >= 15 ? 0xEFAA3B : 0xEF4444
            return MapCircle(id: cell.id, lat: cell.lat, lon: cell.lon, radiusMetres: 220,
                             style: MapShapeStyle(fill: fill, fillAlpha: 0.55, stroke: fill, strokeAlpha: 0.9, lineWidth: 1))
        }
    }

    private var legend: some View {
        HStack(spacing: 10) {
            dot(Theme.grey, tr("stopped", "עומד"))
            dot(Theme.green, tr("moving", "נוסע"))
            dot(Theme.orange, tr("fast", "מהיר"))
            HStack(spacing: 4) {
                Circle().stroke(Theme.red, lineWidth: 2).frame(width: 10, height: 10)
                Text(tr("late 5+", "איחור 5+")).font(.caption2)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private func dot(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 10, height: 10)
            Text(text).font(.caption2)
        }
    }

    private func notice(_ text: String) -> some View {
        Text(text).font(.footnote).foregroundStyle(Theme.amber).multilineTextAlignment(.center)
            .padding(8).background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }

    private func goNearMe(_ here: CLLocation) {
        wantNearMe = false
        focus = MapArea(lat: here.coordinate.latitude, lon: here.coordinate.longitude,
                        latSpan: 0.03, lonSpan: 0.03)
    }

    private func load() async {
        let squares = Tiles.covering(south: area.lat - area.latSpan / 2, north: area.lat + area.latSpan / 2,
                                     west: area.lon - area.lonSpan / 2, east: area.lon + area.lonSpan / 2)
        // Keep what is already drawn while the new squares arrive, three at a time.
        var byID = Dictionary(found.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        var fresh: Set<String> = []
        var oldest: Date?
        var anyCached = false
        var failure: String?
        let api = buses.api
        await withTaskGroup(of: Result<Loaded<BusFeed>, Error>.self) { group in
            var waiting = squares[...]
            func next() {
                guard let square = waiting.popFirst() else { return }
                group.addTask {
                    do { return .success(try await api.get("api/area", query: ["y": "\(square.y)", "x": "\(square.x)"])) }
                    catch { return .failure(error) }
                }
            }
            for _ in 0..<3 { next() }
            for await result in group {
                if Task.isCancelled { return }
                switch result {
                case .success(let loaded):
                    for bus in loaded.value.buses where !fresh.contains(bus.id) || (byID[bus.id]?.at ?? "") <= (bus.at ?? "") {
                        byID[bus.id] = bus
                        fresh.insert(bus.id)
                    }
                    let tileTime = LiveMapRules.tileAsOf(fetchedAt: loaded.value.fetchedAt, receivedAt: loaded.asOf)
                    oldest = min(oldest ?? tileTime, tileTime)
                    anyCached = anyCached || loaded.fromCache
                    found = Array(byID.values)
                    asOf = oldest
                    cached = anyCached
                case .failure(let problem):
                    if !(problem is CancellationError) { failure = problem.localizedDescription }
                }
                next()
            }
        }
        if Task.isCancelled { return }
        // Drop buses no square reported this time.
        if failure == nil { found = byID.values.filter { fresh.contains($0.id) } }
        error = failure
    }
}

/// Share-out link in the bus2 website's own parameters, so it opens
/// the same view there. (Opening it in the app needs universal links.)
func shareURL(line: String, operatorRef: String?) -> URL {
    var parts = URLComponents(string: "https://bus2.ziondata.link/")!
    parts.queryItems = [URLQueryItem(name: "line", value: line)]
        + (operatorRef.map { [URLQueryItem(name: "op", value: $0)] } ?? [])
    return parts.url!
}

struct BusDetail: View {
    let bus: Bus

    var body: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent(tr("Operator", "מפעיל"), value: bus.operatorName ?? "–")
                    LabeledContent(tr("From", "מ־"), value: bus.from ?? "–")
                    LabeledContent(tr("To", "אל"), value: bus.to ?? "–")
                    LabeledContent(tr("Speed", "מהירות"), value: tr("\(Int(bus.speed ?? 0)) km/h", "\(Int(bus.speed ?? 0)) קמ״ש"))
                    LabeledContent(tr("Position reported", "דיווח מיקום"), value: Format.clock(bus.at))
                    if let late = bus.delayMin, late >= 5 {
                        LabeledContent(tr("Running late", "מאחר"), value: tr("\(late) min", "\(late) דק׳"))
                            .foregroundStyle(Theme.red)
                    }
                }
                if let line = bus.lineName {
                    ShareLink(item: shareURL(line: line, operatorRef: bus.operatorRef)) {
                        Label(tr("Share this line", "שיתוף הקו"), systemImage: "square.and.arrow.up")
                    }
                    NavigationLink(tr("Route of line \(line)", "מסלול קו \(line)")) {
                        RouteScreen(line: line, lineRef: bus.lineRef, operatorRef: bus.operatorRef)
                    }
                }
            }
            .ziondataList()
            .navigationTitle(bus.lineName.map { tr("Line \($0)", "קו \($0)") } ?? tr("Bus", "אוטובוס"))
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}
