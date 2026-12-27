import CoreLocation
import SwiftUI
import ZiondataKit

func busItem(_ bus: Bus, clusters: Bool = false, label: Bool = true, now: Date = Date()) -> MapItem {
    // Same colours as the bus2 website: grey stopped, green moving,
    // orange fast, red ring when late by 5+ minutes.
    let late = (bus.delayMin ?? 0) >= 5
    let speed = bus.speed ?? 0
    let color: UInt32 = speed >= 40 ? 0xE76624 : speed >= 3 ? 0x4CCB7A : 0x8A8A8A
    // No public line number: a plain dot, not a long internal reference.
    return MapItem(id: bus.id, lat: bus.lat, lon: bus.lon,
                   title: bus.lineName.map { tr("Line \($0)", "קו \($0)") } ?? tr("Bus", "אוטובוס"),
                   subtitle: bus.to ?? "", color: color, label: label ? bus.lineName : nil, clusters: clusters, ring: late,
                   opacity: LiveMapRules.opacity(ageSeconds: LiveMapRules.pingAge(bus, now: now)))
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
    @State private var selectedDisc: TrafficDisc?
    @State private var filter = Launch.value("line") ?? ""
    @State private var cool = CoolMapToggle.initial
    @State private var clustersOn = false
    @State private var location = LocationProvider()
    @State private var focus: MapArea?
    /// Alternates a hair of span so asking for the same focus twice
    /// (reset, then reset again after a pan) still moves the map: the
    /// kit only applies a focus that differs from the last one.
    @State private var focusFlip = false
    @State private var wantNearMe = false
    /// Traffic-speed discs, off by default as on the OG buses site.
    @State private var traffic = Launch.value("traffic") == "1"
    /// Ticks so pins fade and drop as their reports age, between polls too.
    @State private var now = Date()

    private var tooWide: Bool { area.latSpan > 0.35 }

    private var filterEmpty: Bool { filter.trimmingCharacters(in: .whitespaces).isEmpty }

    /// Saved and recent lines matching the filter, as tappable chips.
    private var lineSuggestions: [SavedLine] {
        let wanted = filter.trimmingCharacters(in: .whitespaces)
        guard !wanted.isEmpty else { return [] }
        var seen = Set<String>()
        return (buses.recentLines.items + buses.savedLines.items).filter {
            seen.insert($0.line).inserted && $0.line.hasPrefix(wanted) && $0.line != wanted
        }.prefix(8).map { $0 }
    }

    /// Zoomed out, hundreds of labels are an unreadable pile: cluster and
    /// cap what is drawn. One filtered line always shows in full.
    private var clusters: Bool { clustersOn && filterEmpty }

    private var inside: [Bus] {
        let wanted = filter.trimmingCharacters(in: .whitespaces)
        // Sorted by id so the capped subset is stable between refreshes,
        // not whichever buses the dictionary happened to yield first.
        return found.filter {
            area.contains(lat: $0.lat, lon: $0.lon) && (wanted.isEmpty || $0.lineName == wanted)
                && !LiveMapRules.isDropped(ageSeconds: LiveMapRules.pingAge($0, now: now))
        }
        .sorted { $0.id < $1.id }
    }

    private var shown: [Bus] {
        Array(inside.prefix(LiveMapRules.cap(span: area.latSpan, filterEmpty: filterEmpty)))
    }

    /// Traffic discs rest on every bus in view, not the capped/filtered
    /// pins: a line filter must not turn one line's speed into "traffic",
    /// and the pin cap must not thin the sample.
    private var discs: [TrafficDisc] {
        guard traffic, !tooWide else { return [] }
        return TrafficSpeed.discs(from: found.filter {
            area.contains(lat: $0.lat, lon: $0.lon)
                && !LiveMapRules.isDropped(ageSeconds: LiveMapRules.pingAge($0, now: now))
        })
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
            ZiondataMap(items: tooWide ? [] : shown.map { busItem($0, clusters: clusters, label: LiveMapRules.showsLabels(span: area.latSpan, filterEmpty: filterEmpty), now: now) },
                        circles: discs.map { disc in
                            MapCircle(id: disc.id, lat: disc.lat, lon: disc.lon,
                                      radiusMetres: TrafficSpeed.radiusMetres,
                                      // OG: colour alpha 210 under a 0.6 layer opacity.
                                      style: MapShapeStyle(fill: disc.colour, fillAlpha: 0.5,
                                                           stroke: disc.colour, strokeAlpha: 0.9, lineWidth: 1),
                                      selected: disc.id == selectedDisc?.id)
                        },
                        initial: MapArea(lat: 32.075, lon: 34.79, latSpan: 0.05, lonSpan: 0.05),
                        focus: focus, showsUser: location.isAllowed,
                        cool: cool, onSelect: { id in selected = found.first { $0.id == id } },
                        onSelectCircle: { id in selectedDisc = discs.first { $0.id == id } },
                        onRegion: { newArea in
                            area = newArea
                            clustersOn = LiveMapRules.clusters(span: newArea.latSpan, filterEmpty: filterEmpty, current: clustersOn)
                        })
                .ignoresSafeArea(edges: .top)
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    TextField(tr("Show one line, e.g. 5", "להציג קו אחד, למשל 5"), text: $filter)
                        .autocorrectionDisabled(true)
                        .textInputAutocapitalization(.never)
                        // Not the numbers keyboard: lines like 5א carry a
                        // Hebrew suffix that keyboard cannot type.
                        .keyboardType(.default)
                        .submitLabel(.done)
                        .onSubmit { buses.recordRecentLine(filter) }
                        .accessibilityLabel(tr("Show one line", "הצגת קו אחד"))
                        .accessibilityHint(tr("Type a line number; saved and recent lines appear below",
                                              "הקלידו מספר קו; קווים שמורים ואחרונים יופיעו מתחת"))
                    if !filter.isEmpty {
                        Button { filter = "" } label: {
                            Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.ink2)
                        }
                        .accessibilityLabel(tr("Clear line filter", "ניקוי סינון הקו"))
                    }
                }
                .padding(10)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                if !lineSuggestions.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(lineSuggestions) { saved in
                                Button {
                                    filter = saved.line
                                    buses.recordRecentLine(saved.line)
                                } label: {
                                    Text(tr("Line \(saved.line)", "קו \(saved.line)"))
                                        .font(.footnote.bold())
                                        .padding(.horizontal, 12).padding(.vertical, 8)
                                        .background(.ultraThinMaterial, in: Capsule())
                                }
                                .accessibilityHint(tr("Show only this line on the map",
                                                      "הצגת הקו הזה בלבד במפה"))
                            }
                        }
                    }
                }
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
                // Zoomed out the map draws nothing, so a bus count here
                // would describe a view the rider is not looking at.
                AsOfBar(asOf: asOf, cached: cached, note: tooWide ? nil : shownNote, live: true)
                if !tooWide, asOf != nil, !inside.isEmpty { kpiStrip }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) { legend; trafficToggle }
                    VStack(spacing: 8) { legend; trafficToggle }
                }
                if traffic && !tooWide {
                    if discs.isEmpty && asOf != nil {
                        notice(tr("Traffic speed needs at least 3 moving buses in a 300 m cell — not enough here yet.",
                                  "מהירות תנועה דורשת לפחות 3 אוטובוסים נוסעים בתא של 300 מטר — אין כאן מספיק עדיין."))
                    } else if !discs.isEmpty {
                        trafficLegend
                    }
                }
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
                    focusFlip.toggle()
                    let span = focusFlip ? 0.050001 : 0.05
                    focus = MapArea(lat: 32.075, lon: 34.79, latSpan: span, lonSpan: span)
                } label: {
                    Label(tr("Reset view", "איפוס תצוגה"), systemImage: "arrow.counterclockwise")
                        .font(.footnote.bold()).padding(.horizontal, 12).padding(.vertical, 10)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                .accessibilityHint(tr("Back to central Tel Aviv, as the map opens", "חזרה למרכז תל אביב, כפי שהמפה נפתחת"))
                Spacer(); CoolMapToggle(cool: $cool)
            } }
                .padding()
            if location.isDenied && wantNearMe {
                VStack { Spacer()
                    HStack(spacing: 8) {
                        notice(tr("Location is off for Bus2. Turn it on in Settings, or pan the map.", "המיקום כבוי עבור Bus2. אפשר להפעיל אותו בהגדרות, או להזיז את המפה."))
                        Button { wantNearMe = false } label: {
                            Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.ink2)
                        }
                        .accessibilityLabel(tr("Dismiss", "סגירה"))
                    }
                    .padding(.horizontal).padding(.bottom, 64)
                }
            }
        }
        .onChange(of: location.location?.timestamp) { _, _ in
            if wantNearMe, let here = location.location { goNearMe(here) }
        }
        .sheet(item: $selected) { BusDetail(bus: $0).presentationDetents([.medium, .large]) }
        .sheet(item: $selectedDisc) { TrafficDiscDetail(disc: $0, asOf: asOf).presentationDetents([.medium]) }
        .onChange(of: traffic) { _, on in if !on { selectedDisc = nil } }
        .task(id: "\(area)|\(phase == .active)") {
            guard phase == .active, !tooWide else { return }
            try? await Task.sleep(for: .milliseconds(400))  // wait for the map to settle
            while !Task.isCancelled {
                let started = ContinuousClock.now
                await load()
                // 15s period, not 15s after the load: a slow answer must not
                // push every later refresh further behind the buses.
                let rest = Duration.seconds(15) - started.duration(to: .now)
                if rest > .zero { try? await Task.sleep(for: rest) }
            }
        }
        .task(id: phase == .active) {
            guard phase == .active else { return }
            while !Task.isCancelled {
                now = Date()
                try? await Task.sleep(for: .seconds(5))
            }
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

    private var trafficToggle: some View {
        Button { traffic.toggle() } label: {
            HStack(spacing: 6) {
                Circle().fill(traffic ? Theme.green : Theme.grey).frame(width: 10, height: 10)
                Text(tr("Traffic speed", "מהירות תנועה")).font(.caption2)
                    .foregroundStyle(traffic ? Theme.green : Theme.ink2)
            }
            .padding(.horizontal, 10).padding(.vertical, 6)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(Capsule().stroke(traffic ? Theme.green : Color.clear, lineWidth: 1))
        }
        .accessibilityLabel(tr("Traffic speed from buses", "מהירות תנועה מאוטובוסים"))
        .accessibilityValue(traffic ? tr("On", "פעיל") : tr("Off", "כבוי"))
        .accessibilityHint(tr("Colour the map by how fast buses are moving, from their own GPS reports",
                              "צביעת המפה לפי מהירות האוטובוסים, מדיווחי ה־GPS שלהם"))
    }

    private var trafficLegend: some View {
        VStack(spacing: 2) {
            HStack(spacing: 10) {
                dot(Color(hex: 0x4CCB7A), tr("30+ km/h", "30+ קמ״ש"))
                dot(Color(hex: 0xEFAA3B), tr("15–30", "15–30"))
                dot(Color(hex: 0xEF4444), tr("under 15", "מתחת ל־15"))
            }
            Text(tr("Median of at least 3 moving buses in each 300 m cell. Tap a disc for its sample.",
                    "חציון של לפחות 3 אוטובוסים נוסעים בכל תא של 300 מטר. הקישו על עיגול לפרטי המדגם."))
                .font(.caption2).foregroundStyle(Theme.ink2).multilineTextAlignment(.center)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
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
        focusFlip.toggle()
        let span = focusFlip ? 0.030001 : 0.03
        focus = MapArea(lat: here.coordinate.latitude, lon: here.coordinate.longitude,
                        latSpan: span, lonSpan: span)
    }

    /// The OG live page's headline numbers, from the buses already on
    /// the phone: lines running here, share moving, typical (median
    /// moving) speed, operators. Rests on every bus in view, not the
    /// capped pins, and follows the line filter when one is set.
    private var kpiStrip: some View {
        let kpis = LiveMapRules.kpis(inside)
        return HStack(spacing: 12) {
            kpi("\(kpis.lines)", tr("lines", "קווים"))
            kpi("\(kpis.movingShare)%", tr("moving", "נוסעים"))
            if let speed = kpis.medianMovingKmh {
                kpi(tr("\(speed) km/h", "\(speed) קמ״ש"), tr("typical", "טיפוסי"))
            }
            kpi("\(kpis.operators)", tr("operators", "מפעילים"))
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
        .accessibilityElement(children: .combine)
    }

    private func kpi(_ value: String, _ label: String) -> some View {
        HStack(spacing: 4) {
            Text(value).font(.caption.bold()).monospacedDigit()
            Text(label).font(.caption2).foregroundStyle(Theme.ink2)
        }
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
                    do { return .success(try await api.get("api/area", query: ["y": "\(square.y)", "x": "\(square.x)"], timeout: 20)) }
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
                    // As-of is the median bus report, not the fetch: a fast fetch
                    // of a lagging feed must not read as fresh positions. The
                    // server ages the median to serving time, so it converts
                    // back to a moment without trusting the phone clock against
                    // the server's. Older answers fall back to fetched_at.
                    let tileTime = loaded.value.medianPingAgeS.map {
                        loaded.asOf.addingTimeInterval(-$0)
                    } ?? LiveMapRules.tileAsOf(fetchedAt: loaded.value.fetchedAt, receivedAt: loaded.asOf)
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
                    LabeledContent(tr("Position reported", "דיווח מיקום"),
                                   value: Format.clock(bus.at)
                                       + (LiveMapRules.pingAge(bus, now: Date()).map {
                                           " · " + AsOfBar.ageText(ageSeconds: $0)
                                       } ?? ""))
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

/// Tap a traffic disc: the speed, and exactly what it rests on.
struct TrafficDiscDetail: View {
    let disc: TrafficDisc
    let asOf: Date?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent(tr("Median speed", "מהירות חציונית"),
                                   value: tr("~\(disc.kmh) km/h", "כ־\(disc.kmh) קמ״ש"))
                    LabeledContent(tr("Moving buses in this cell", "אוטובוסים נוסעים בתא זה"),
                                   value: "\(disc.vehicles)")
                    LabeledContent(tr("Cell", "תא"),
                                   value: tr("300 m across", "300 מטר"))
                    if let asOf {
                        LabeledContent(tr("Positions as of", "מיקומים נכון ל־"),
                                       value: asOf.formatted(date: .omitted, time: .shortened))
                    }
                }
                Section {
                    Text(tr("A rough signal from the buses' own GPS reports, not a road-traffic feed. "
                            + "Only moving buses (3 km/h or more) count, so buses stopped at stops or lights "
                            + "are left out, and a cell needs at least 3 moving buses before it is drawn. "
                            + "With a small sample the median can jump between refreshes.",
                            "אות גס מדיווחי ה־GPS של האוטובוסים עצמם, לא נתוני תנועה מהכביש. "
                            + "נספרים רק אוטובוסים נוסעים (3 קמ״ש ומעלה), כך שאוטובוסים שעומדים בתחנות או ברמזורים "
                            + "לא נכללים, ותא מצויר רק אם יש בו לפחות 3 אוטובוסים נוסעים. "
                            + "במדגם קטן החציון עלול לקפוץ בין רענונים."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
            .ziondataList()
            .navigationTitle(tr("Traffic speed from buses", "מהירות תנועה מאוטובוסים"))
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}
