import CoreLocation
import SwiftUI
import ZiondataKit

func busItem(_ bus: Bus, clusters: Bool = false, label: Bool = true, now: Date = Date(),
             vehicleDetails: Bool = UserDefaults.standard.object(forKey: VehiclePrefs.detailsKey) as? Bool ?? true,
             filteredOut: Bool = false) -> MapItem {
    // Same colours as the bus2 website: grey stopped, green moving,
    // orange fast, red ring when late by 5+ minutes. Between reports a
    // white-ringed marker is estimated: projected forward from the last
    // real report (BusProjection, the web map's decayed projection),
    // drawn at 0.8 opacity as on the web and labelled in the callout.
    // The live map re-ages pins every 5 s, so estimated markers creep
    // forward between polls and the kit glides each step.
    let late = (bus.delayMin ?? 0) >= 5
    let speed = bus.speed ?? 0
    let color: UInt32 = speed >= 40 ? 0xE76624 : speed >= 3 ? 0x4CCB7A : 0x8A8A8A
    let estimated = BusProjection.estimatedPosition(bus, now: now)
    let heading = RouteDirection.busHeading(bus)
    let going = heading.flatMap { RouteDirection.compass($0) }
        .map { tr("heading \($0)", "נוסע ל\($0)") }
    let subtitle = [bus.to.map { tr("to \($0)", "אל \($0)") }, going,
                    estimated.map { _ in tr("estimated position", "מיקום משוער") },
                    VehicleRules.detailLine(bus, detailsOn: vehicleDetails),
                    filteredOut ? tr("hidden by the vehicle filter — shown because it is selected",
                                     "מוסתר על ידי מסנן הרכב — מוצג כי הוא נבחר") : nil]
        .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · ")
    // No public line number: a plain dot, not a long internal reference.
    return MapItem(id: bus.id, lat: estimated?.lat ?? bus.lat, lon: estimated?.lon ?? bus.lon,
                   title: bus.lineName.map { tr("Line \($0)", "קו \($0)") } ?? tr("Bus", "אוטובוס"),
                   subtitle: subtitle, color: color, heading: heading, label: label ? bus.lineName : nil, clusters: clusters, ring: late,
                   estimatedRing: estimated != nil,
                   opacity: LiveMapRules.opacity(ageSeconds: LiveMapRules.pingAge(bus, now: now))
                       * (estimated == nil ? 1 : 0.8))
}

struct LiveMapScreen: View {
    @Environment(Buses.self) private var buses
    /// Tab switching for the first-screen Plan a trip / Busy
    /// corridors entries: the planner and corridors must not hide
    /// behind a tab a first-time rider has not found yet.
    @Binding var screen: Screen
    @Environment(\.scenePhase) private var phase
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @State private var area = LiveMapScreen.initialArea

    /// Tel Aviv by default; DEBUG launch args (-lat/-lon/-span) let
    /// screenshots and tests open on the country view or a zoomed street.
    static var initialArea: MapArea {
        let lat = Launch.value("lat").flatMap(Double.init) ?? 32.075
        let lon = Launch.value("lon").flatMap(Double.init) ?? 34.79
        let span = Launch.value("span").flatMap(Double.init) ?? 0.05
        return MapArea(lat: lat, lon: lon, latSpan: span, lonSpan: span)
    }
    @State private var found: [Bus] = []
    @State private var asOf: Date?
    @State private var cached = false
    @State private var error: String?
    @State private var selected: Bus?
    @State private var selectedDisc: TrafficDisc?
    @State private var filter = Launch.value("line") ?? ""
    @AppStorage("coolMap") private var cool = CoolMapToggle.initial
    /// Vehicle details + accessible/electric filters, as on the
    /// website's Layers sheet; same keys as More → Map options.
    @AppStorage(VehiclePrefs.detailsKey) private var vehicleDetails = true
    @AppStorage(VehiclePrefs.accessibleKey) private var accessibleOnly = false
    @AppStorage(VehiclePrefs.electricKey) private var electricOnly = false
    @State private var clustersOn = false
    @State private var location = LocationProvider()
    @State private var focus: MapArea?
    /// Alternates a hair of span so asking for the same focus twice
    /// (reset, then reset again after a pan) still moves the map: the
    /// kit only applies a focus that differs from the last one.
    @State private var focusFlip = false
    @State private var wantNearMe = false
    /// Load generation: a slow answer for an old view must never overwrite
    /// a newer one (pan, zoom, foreground all start fresh loads).
    @State private var generation = 0
    @State private var quietDropped = 0
    @State private var traces: [Traces.Trace] = []
    @State private var tracesKey = ""
    @State private var tracesLoadedAt: Date?
    /// Traffic-speed discs, off by default as on the OG buses site.
    @State private var traffic = Launch.value("traffic") == "1"
    /// Ticks so pins fade and drop as their reports age, between polls too.
    @State private var now = Date()

    private var tooWide: Bool { area.latSpan > LiveMapRules.countrySpan }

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

    private var vehicleFilterOn: Bool { accessibleOnly || electricOnly }

    private func matchesVehicleFilters(_ bus: Bus) -> Bool {
        VehicleRules.matches(bus, accessibleOnly: accessibleOnly, electricOnly: electricOnly)
    }

    private var inside: [Bus] {
        let wanted = filter.trimmingCharacters(in: .whitespaces)
        // Sorted by id so the capped subset is stable between refreshes,
        // not whichever buses the dictionary happened to yield first.
        // Counts, KPIs and clusters rest on this filtered set.
        return found.filter {
            area.contains(lat: $0.lat, lon: $0.lon) && (wanted.isEmpty || $0.lineName == wanted)
                && matchesVehicleFilters($0)
                && !LiveMapRules.isDropped(ageSeconds: LiveMapRules.pingAge($0, now: now))
        }
        .sorted { $0.id < $1.id }
    }

    /// The selected bus, kept on the map even when a vehicle filter
    /// would hide it (marked as filtered out, not counted), so turning
    /// a filter on never silently loses the bus being looked at.
    private var selectedKept: Bus? {
        guard vehicleFilterOn, let selected,
              let fresh = found.first(where: { $0.id == selected.id }),
              !matchesVehicleFilters(fresh),
              area.contains(lat: fresh.lat, lon: fresh.lon),
              !LiveMapRules.isDropped(ageSeconds: LiveMapRules.pingAge(fresh, now: now))
        else { return nil }
        return fresh
    }

    private var shown: [Bus] {
        let capped = Array(inside.prefix(LiveMapRules.cap(span: area.latSpan, filterEmpty: filterEmpty)))
        guard let kept = selectedKept, !capped.contains(where: { $0.id == kept.id }) else {
            return capped
        }
        return [kept] + capped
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

    /// The tiles covering the view; the poll restarts when this changes.
    private var squares: [Tiles.Square] {
        Tiles.covering(south: area.lat - area.latSpan / 2, north: area.lat + area.latSpan / 2,
                       west: area.lon - area.lonSpan / 2, east: area.lon + area.lonSpan / 2)
    }

    private var tileKey: String {
        squares.map { "\($0.y)-\($0.x)" }.sorted().joined(separator: ",")
    }

    private var countryCells: [CountryCell] {
        tooWide ? CountryClusters.cells(from: found.filter(matchesVehicleFilters)) : []
    }

    private var countryItems: [MapItem] {
        countryCells.map { cell in
            MapItem(id: cell.id, lat: cell.lat, lon: cell.lon,
                    title: tr("\(cell.count) buses", "\(cell.count) אוטובוסים"),
                    subtitle: cell.sampleLines.map { tr("Line \($0)", "קו \($0)") }.joined(separator: " · "),
                    color: 0x9C9C9C, label: "\(cell.count)")
        }
    }

    /// Traces in view (a filtered line shows only its own).
    private var visibleTraces: [Traces.Trace] {
        guard !tooWide, area.latSpan <= LiveMapRules.tracesSpan else { return [] }
        let wanted = filter.trimmingCharacters(in: .whitespaces)
        return traces.filter { wanted.isEmpty || $0.line == wanted }
    }

    /// Route paths under the buses, zoomed in only. GTFS street shapes
    /// only: a trace not declared gtfs_shape is geometry missing and is
    /// not drawn as a straight stop-to-stop line.
    private var traceLines: [MapLine] {
        visibleTraces
            .filter { !$0.mapPath.isEmpty }
            .map { MapLine(id: "trace-\($0.id)", path: $0.mapPath, color: 0x6E6E6E) }
    }

    private var missingTraceCount: Int {
        visibleTraces.filter { $0.mapPath.isEmpty }.count
    }

    /// Honest position age: the typical report behind these pins is
    /// minutes old (vehicle reporting plus feed ingestion), however fresh
    /// the fetch was. Ticks so it cannot quietly go stale on screen.
    private var ageLabel: some View {
        TimelineView(.periodic(from: .now, by: 10)) { context in
            let pool = tooWide ? found : inside
            if let median = LiveMapRules.medianReportAgeSeconds(pool, now: context.date) {
                let minutes = max(1, Int((median / 60).rounded()))
                Text(tr("Positions typically ~\(minutes) min old · updates every \(Int(tooWide ? LiveMapRules.countryPollSeconds : LiveMapRules.pollSeconds)) s",
                        "המיקומים בני כ־\(minutes) דק׳ בדרך כלל · מתעדכן כל \(Int(tooWide ? LiveMapRules.countryPollSeconds : LiveMapRules.pollSeconds)) שנ׳")
                     + (quietDropped > 0
                        ? tr(" · \(quietDropped) not reporting hidden", " · \(quietDropped) שלא מדווחים מוסתרים")
                        : "")
                     + (!traceLines.isEmpty
                        ? tr(" · grey lines: GTFS street shapes", " · קווים אפורים: צורות רחובות של GTFS")
                        : missingTraceCount > 0
                            ? tr(" · route geometry missing — straight schematic lines not drawn",
                                 " · גאומטריית המסלול חסרה — קווים סכמטיים ישרים לא מצוירים")
                            : ""))
                    .font(.caption2).foregroundStyle(Theme.ink2)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            }
        }
    }

    /// Say when the cap hides buses: "350 buses shown" alone reads as all of them.
    private var shownNote: String {
        if tooWide {
            let count = found.filter(matchesVehicleFilters).count
            return tr("All of Israel: \(count) buses — tap a cluster to zoom in",
                      "כל ישראל: \(count) אוטובוסים — הקישו על קבוצה כדי להתקרב")
        }
        if shown.count < inside.count {
            return tr("\(shown.count) of \(inside.count) buses shown — zoom in or filter a line",
                      "\(shown.count) מתוך \(inside.count) אוטובוסים מוצגים — התקרבו או סננו קו")
        }
        return tr("\(shown.count) buses shown", "\(shown.count) אוטובוסים מוצגים")
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: tooWide ? countryItems : shown.map { busItem($0, clusters: clusters, label: LiveMapRules.showsLabels(span: area.latSpan, filterEmpty: filterEmpty), now: now, vehicleDetails: vehicleDetails, filteredOut: $0.id == selectedKept?.id) },
                        lines: traceLines,
                        circles: discs.map { disc in
                            MapCircle(id: disc.id, lat: disc.lat, lon: disc.lon,
                                      radiusMetres: TrafficSpeed.radiusMetres,
                                      // Solid, like every heat shading: no
                                      // half-transparent discs. (Pin fade by
                                      // ping age is separate, on pins only.)
                                      style: MapShapeStyle(fill: disc.colour, fillAlpha: HeatRamp.solidAlpha,
                                                           stroke: disc.colour, strokeAlpha: 1, lineWidth: 1),
                                      selected: disc.id == selectedDisc?.id)
                        },
                        initial: LiveMapScreen.initialArea,
                        focus: focus, showsUser: location.isAllowed,
                        cool: cool, onSelect: { id in
                            if let cell = countryCells.first(where: { $0.id == id }) {
                                focus = MapArea(lat: cell.lat, lon: cell.lon, latSpan: 0.12, lonSpan: 0.12)
                            } else {
                                selected = found.first { $0.id == id }
                            }
                        },
                        onSelectCircle: { id in selectedDisc = discs.first { $0.id == id } },
                        onRegion: { newArea in
                            area = newArea
                            clustersOn = LiveMapRules.clusters(span: newArea.latSpan, filterEmpty: filterEmpty, current: clustersOn)
                        })
                .ignoresSafeArea(edges: .top)
            topOverlay
            bottomControls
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
        .sheet(item: $selected) { bus in
            BusDetail(bus: bus, filteredOut: vehicleFilterOn && !matchesVehicleFilters(bus))
                .presentationDetents([.medium, .large])
        }
        .sheet(item: $selectedDisc) { TrafficDiscDetail(disc: $0, asOf: asOf).presentationDetents([.medium]) }
        .onChange(of: traffic) { _, on in if !on { selectedDisc = nil } }
        .task(id: "\(tileKey)|\(tooWide)|\(phase == .active)") {
            guard phase == .active else { return }
            // A pan across a tile boundary, a zoom into/out of the country
            // view, or returning to the foreground restarts this task:
            // settle briefly, load at once, then poll. Small pans inside
            // the same tiles do not restart it, so the poll is not starved.
            try? await Task.sleep(for: .milliseconds(300))
            var cycle = 0
            while !Task.isCancelled {
                let started = ContinuousClock.now
                await load()
                if cycle % 4 == 0 { await buses.loadStatus() }
                cycle += 1
                // A period, not a gap after the load: a slow answer must
                // not push every later refresh further behind the buses.
                let wait = tooWide ? LiveMapRules.countryPollSeconds : LiveMapRules.pollSeconds
                let rest = Duration.seconds(wait) - started.duration(to: .now)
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

    /// At accessibility text sizes the overlay pieces stack (legend,
    /// KPIs) and together outgrow the screen; let that stack scroll in
    /// the top part instead of fragmenting or covering the whole map.
    @ViewBuilder private var topOverlay: some View {
        if dynamicTypeSize.isAccessibilitySize {
            ScrollView { overlayStack }
                .frame(maxHeight: 500)
        } else {
            overlayStack
        }
    }

    private var overlayStack: some View {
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
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { planTripChip; corridorsChip }
                VStack(spacing: 8) { planTripChip; corridorsChip }
            }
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
            if let error {
                notice(error)
            } else if let warning = buses.feedWarning {
                notice(warning)
            }
            if asOf == nil && error == nil {
                HStack { ProgressView(); Text(tr("Loading buses…", "טוען אוטובוסים…")).font(.footnote) }
                    .padding(8).background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            }
            // Zoomed out the map draws country clusters, so the note
            // counts all of Israel; the KPI strip stays zoomed-in,
            // where it describes the buses in view.
            AsOfBar(asOf: asOf, cached: cached, note: shownNote, live: true)
            if asOf != nil { ageLabel }
            if !tooWide, asOf != nil, !inside.isEmpty { kpiStrip }
            // Legend/toggle report their true width (fixedSize
            // below): without it their labels truncate, the row
            // "fits", and the toggle clips at the right edge
            // instead of stacking under the legend.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { legend; trafficToggle }
                VStack(alignment: .leading, spacing: 8) { legend; trafficToggle }
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            vehicleToggles
            if vehicleFilterOn, asOf != nil, inside.isEmpty, !found.isEmpty {
                notice(tr("No buses here match the vehicle filter. Turn it off to see every bus.",
                          "אין כאן אוטובוסים שמתאימים למסנן הרכב. כבו אותו כדי לראות את כל האוטובוסים."))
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
    }

    /// Side by side, Near me / Reset view squeeze each other into
    /// letter-by-letter fragments at accessibility sizes; stack them.
    @ViewBuilder private var bottomControls: some View {
        VStack { Spacer()
            if dynamicTypeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 8) {
                    nearMeButton
                    resetButton
                    HStack { Spacer(); CoolMapToggle(cool: $cool) }
                }
            } else {
                HStack {
                    nearMeButton
                    resetButton
                    Spacer(); CoolMapToggle(cool: $cool)
                }
            }
        }
        .padding()
    }

    private var planTripChip: some View {
        Button { screen = .trip } label: {
            Label(tr("Plan a trip", "תכנון נסיעה"), systemImage: "arrow.triangle.swap")
                .font(.footnote.bold()).padding(.horizontal, 12).padding(.vertical, 10)
                .background(Theme.green, in: Capsule())
                .foregroundStyle(.black)
        }
        .accessibilityHint(tr("Opens the trip planner", "פותח את מתכנן הנסיעות"))
    }

    private var corridorsChip: some View {
        Button {
            buses.pendingCorridors = true
            screen = .trip
        } label: {
            Label(tr("Busy corridors", "מסדרונות עמוסים"), systemImage: "chart.bar.fill")
                .font(.footnote.bold()).padding(.horizontal, 12).padding(.vertical, 10)
                .background(.ultraThinMaterial, in: Capsule())
        }
        .accessibilityHint(tr("Opens the busy corridors map and ranking",
                              "פותח את מפת המסדרונות העמוסים והדירוג"))
    }

    private var nearMeButton: some View {
        Button {
            wantNearMe = true
            if let here = location.location { goNearMe(here) } else { location.request() }
        } label: {
            Label(tr("Near me", "לידי"), systemImage: "location.fill")
                .font(.footnote.bold()).padding(.horizontal, 12).padding(.vertical, 10)
                .background(.ultraThinMaterial, in: Capsule())
        }
        .accessibilityHint(tr("Centre the map on your location", "מרכוז המפה על המיקום שלכם"))
    }

    private var resetButton: some View {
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
    }

    private var legend: some View {
        // One row of four labels fragments letter by letter at
        // accessibility sizes; stack the same labels instead.
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 6))
            : AnyLayout(HStackLayout(spacing: 10))
        return layout {
            dot(Theme.grey, tr("stopped", "עומד"))
            dot(Theme.green, tr("moving", "נוסע"))
            dot(Theme.orange, tr("fast", "מהיר"))
            HStack(spacing: 4) {
                Circle().stroke(Theme.red, lineWidth: 2).frame(width: 10, height: 10)
                Text(tr("late 5+", "איחור 5+")).font(.caption2)
            }
            HStack(spacing: 4) {
                Circle().stroke(Color.primary, lineWidth: 1).frame(width: 10, height: 10)
                    .overlay(Circle().stroke(Color.white, lineWidth: 2).frame(width: 7, height: 7))
                Text(tr("estimated", "משוער")).font(.caption2)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
        .fixedSize(horizontal: true, vertical: false)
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
            .fixedSize(horizontal: true, vertical: false)
        }
        .accessibilityLabel(tr("Traffic speed from buses", "מהירות תנועה מאוטובוסים"))
        .accessibilityValue(traffic ? tr("On", "פעיל") : tr("Off", "כבוי"))
        .accessibilityHint(tr("Colour the map by how fast buses are moving, from their own GPS reports",
                              "צביעת המפה לפי מהירות האוטובוסים, מדיווחי ה־GPS שלהם"))
    }

    /// The website Layers sheet's three vehicle toggles, as chips:
    /// details on by default, accessible/electric filters off,
    /// persisted and shared with More → Map options.
    private var vehicleToggles: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                vehicleChip(tr("Vehicle details", "פרטי רכב"), on: vehicleDetails) {
                    vehicleDetails.toggle()
                }
                vehicleChip(tr("♿ Accessible only", "♿ נגיש בלבד"), on: accessibleOnly) {
                    accessibleOnly.toggle()
                }
                vehicleChip(tr("⚡ Electric only", "⚡ חשמלי בלבד"), on: electricOnly) {
                    electricOnly.toggle()
                }
            }
        }
    }

    private func vehicleChip(_ title: String, on: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Circle().fill(on ? Theme.green : Theme.grey).frame(width: 10, height: 10)
                Text(title).font(.caption2)
                    .foregroundStyle(on ? Theme.green : Theme.ink2)
            }
            .padding(.horizontal, 10).padding(.vertical, 6)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay(Capsule().stroke(on ? Theme.green : Color.clear, lineWidth: 1))
            .fixedSize(horizontal: true, vertical: false)
        }
        .accessibilityLabel(title)
        .accessibilityValue(on ? tr("On", "פעיל") : tr("Off", "כבוי"))
    }

    private var trafficLegend: some View {
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 6))
            : AnyLayout(HStackLayout(spacing: 10))
        return VStack(spacing: 2) {
            layout {
                dot(Color(hex: TrafficSpeed.colour(kmh: 30)), tr("30+ km/h", "30+ קמ״ש"))
                dot(Color(hex: TrafficSpeed.colour(kmh: 15)), tr("15–30", "15–30"))
                dot(Color(hex: TrafficSpeed.colour(kmh: 0)), tr("under 15", "מתחת ל־15"))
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
        // Four numbers side by side fragment at accessibility sizes.
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 6))
            : AnyLayout(HStackLayout(spacing: 12))
        return layout {
            kpi("\(kpis.lines)", tr("lines", "קווים"))
            kpi("\(kpis.movingShare)%", tr("moving", "נוסעים"))
            if let speed = kpis.medianMovingKmh {
                kpi(tr("\(speed) km/h", "\(speed) קמ״ש"), tr("typical", "טיפוסי"))
            }
            kpi("\(kpis.operators)", tr("operators", "מפעילים"))
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
        .accessibilityElement(children: .combine)
    }

    private func kpi(_ value: String, _ label: String) -> some View {
        HStack(spacing: 4) {
            Text(value).font(.caption.bold()).monospacedDigit()
            Text(label).font(.caption2).foregroundStyle(Theme.ink2)
        }
    }

    private func load() async {
        generation += 1
        let mine = generation
        let snapshot = area
        let wide = tooWide
        let viewSquares = squares
        let api = buses.api
        // One country answer beats many tiles when zoomed out, and the
        // tile cap would silently drop the view's edges past 9 squares.
        if wide || viewSquares.count >= 9 {
            do {
                let loaded: Loaded<BusFeed> = try await api.get("api/buses", timeout: 25)
                guard mine == generation, !Task.isCancelled else { return }
                apply(loaded, replacing: true)
            } catch {
                guard mine == generation, !Task.isCancelled else { return }
                if !(error is CancellationError) { self.error = error.localizedDescription }
            }
            return
        }
        // Keep what is already drawn while the new squares arrive, two at
        // a time: the server serialises cache-miss fetches, and firing
        // every square at once queues them past the request timeout.
        var byID = Dictionary(found.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        var fresh: Set<String> = []
        var freshOldest: Date?
        var cachedOldest: Date?
        var freshTiles = 0
        var failure: String?
        await withTaskGroup(of: Result<Loaded<BusFeed>, Error>.self) { group in
            var waiting = viewSquares[...]
            func next() {
                guard let square = waiting.popFirst() else { return }
                group.addTask {
                    do { return .success(try await api.get("api/area", query: ["y": "\(square.y)", "x": "\(square.x)"], timeout: 20)) }
                    catch { return .failure(error) }
                }
            }
            for _ in 0..<2 { next() }
            for await result in group {
                if Task.isCancelled || mine != generation { return }
                switch result {
                case .success(let loaded):
                    for bus in loaded.value.buses where !fresh.contains(bus.id) || (byID[bus.id]?.at ?? "") <= (bus.at ?? "") {
                        byID[bus.id] = bus
                        fresh.insert(bus.id)
                    }
                    // As-of is the median bus report, not the fetch: a fast
                    // fetch of a lagging feed must not read as fresh
                    // positions. The server ages the median to serving
                    // time, so it converts back to a moment without
                    // trusting the phone clock against the server's.
                    // Older answers fall back to fetched_at.
                    let tileTime = loaded.value.medianPingAgeS.map {
                        loaded.asOf.addingTimeInterval(-$0)
                    } ?? LiveMapRules.tileAsOf(fetchedAt: loaded.value.fetchedAt, receivedAt: loaded.asOf)
                    // One failing square falls back to its saved copy; it
                    // must not pin the whole map's as-of to that old copy
                    // while the other squares refresh around it.
                    if loaded.fromCache {
                        cachedOldest = min(cachedOldest ?? tileTime, tileTime)
                    } else {
                        freshTiles += 1
                        freshOldest = min(freshOldest ?? tileTime, tileTime)
                    }
                    found = LiveMapRules.freshEnough(Array(byID.values), now: Date()).kept
                    asOf = freshOldest ?? cachedOldest
                    cached = freshTiles == 0
                case .failure(let problem):
                    if !(problem is CancellationError) { failure = problem.localizedDescription }
                }
                next()
            }
        }
        if Task.isCancelled || mine != generation { return }
        // Drop buses no square reported this time.
        if failure == nil {
            let kept = byID.values.filter { fresh.contains($0.id) }
            let freshEnough = LiveMapRules.freshEnough(Array(kept), now: Date())
            found = freshEnough.kept
            quietDropped = freshEnough.dropped
        }
        error = failure
        await loadTraces(snapshot: snapshot, squares: viewSquares, generation: mine)
    }

    private func apply(_ loaded: Loaded<BusFeed>, replacing: Bool) {
        let freshEnough = LiveMapRules.freshEnough(loaded.value.buses, now: Date())
        found = freshEnough.kept
        // Plus the buses the server already hid: the label counts all of them.
        quietDropped = freshEnough.dropped + (loaded.value.quietDropped ?? 0)
        asOf = loaded.value.medianPingAgeS.map {
            loaded.asOf.addingTimeInterval(-$0)
        } ?? LiveMapRules.tileAsOf(fetchedAt: loaded.value.fetchedAt, receivedAt: loaded.asOf)
        cached = loaded.fromCache
        error = loaded.error
    }

    /// Route paths for the visible squares, at most once a minute per
    /// square set. An older server without /api/traces just draws none.
    private func loadTraces(snapshot: MapArea, squares: [Tiles.Square], generation mine: Int) async {
        guard snapshot.latSpan <= LiveMapRules.tracesSpan else {
            traces = []
            return
        }
        let key = squares.map { "\($0.y)-\($0.x)" }.sorted().joined(separator: ",")
        if key == tracesKey, let at = tracesLoadedAt, Date().timeIntervalSince(at) < 60 {
            return
        }
        tracesKey = key
        tracesLoadedAt = Date()
        let api = buses.api
        var collected: [Traces.Trace] = []
        await withTaskGroup(of: [Traces.Trace].self) { group in
            for square in squares.prefix(4) {
                group.addTask {
                    let loaded: Loaded<Traces>? = try? await api.get(
                        "api/traces", query: ["y": "\(square.y)", "x": "\(square.x)"], timeout: 20)
                    return loaded?.value.effectiveTraces ?? []
                }
            }
            for await part in group { collected += part }
        }
        guard mine == generation, !Task.isCancelled else { return }
        var seen = Set<String>()
        traces = collected.filter { seen.insert($0.id).inserted }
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
    /// True when a vehicle filter would hide this bus; it stays
    /// visible because it is selected, and says so.
    var filteredOut = false
    @AppStorage(VehiclePrefs.detailsKey) private var vehicleDetails = true
    /// Ticks so the real report age (and whether the pin is still an
    /// estimate) stays true while the sheet is open.
    @State private var now = Date()

    var body: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent(tr("Operator", "מפעיל"), value: bus.operatorName ?? "–")
                    LabeledContent(tr("From", "מ־"), value: bus.from ?? "–")
                    LabeledContent(tr("To", "אל"), value: bus.to ?? "–")
                    LabeledContent(tr("Speed", "מהירות"), value: tr("\(Int(bus.speed ?? 0)) km/h", "\(Int(bus.speed ?? 0)) קמ״ש"))
                    if let heading = RouteDirection.busHeading(bus),
                       let compass = RouteDirection.compass(heading) {
                        LabeledContent(tr("Direction", "כיוון"),
                                       value: tr("heading \(compass) (\(Int(heading.rounded()))°)",
                                                 "נוסע ל\(compass) (\(Int(heading.rounded()))°)"))
                    } else {
                        LabeledContent(tr("Direction", "כיוון"),
                                       value: tr("not moving, or heading unknown", "לא נוסע, או שהכיוון לא ידוע"))
                            .foregroundStyle(Theme.ink2)
                    }
                    LabeledContent(tr("Position reported", "דיווח מיקום"),
                                   value: Format.clock(bus.at)
                                       + (LiveMapRules.pingAge(bus, now: now).map {
                                           " · " + AsOfBar.ageText(ageSeconds: $0)
                                       } ?? ""))
                    if BusProjection.estimatedPosition(bus, now: now) != nil {
                        Text(tr("Estimated position, projected forward from its last report. "
                                + "The white ring means estimate, not a live report.",
                                "מיקום משוער, מוקרן קדימה מהדיווח האחרון. "
                                + "הטבעת הלבנה פירושה הערכה, לא דיווח חי."))
                            .font(.footnote).foregroundStyle(Theme.amber)
                    }
                    if case .late(let late) = BusProjection.delayState(bus) {
                        LabeledContent(tr("Running late", "מאחר"), value: tr("\(late) min", "\(late) דק׳"))
                            .foregroundStyle(Theme.red)
                    } else if BusProjection.delayState(bus) == .unknown {
                        // Never present an unmeasured delay as on time.
                        LabeledContent(tr("Delay", "איחור"),
                                       value: tr("unknown — not measured for this bus",
                                                 "לא ידוע — לא נמדד לאוטובוס הזה"))
                            .foregroundStyle(Theme.ink2)
                    }
                }
                if let vehicle = VehicleRules.detailLine(bus, detailsOn: vehicleDetails) {
                    Section(tr("Vehicle", "רכב")) {
                        Text(vehicle)
                        if filteredOut {
                            Text(tr("Hidden by the vehicle filter — shown because it is selected.",
                                    "מוסתר על ידי מסנן הרכב — מוצג כי הוא נבחר."))
                                .font(.footnote).foregroundStyle(Theme.amber)
                        }
                        if vehicleDetails {
                            Text(tr("By license plate, from the Ministry of Transport bus-fleet registry. ♿ means wheelchair-accessible; it does not promise the ramp works or the space is free.",
                                    "לפי מספר הרישוי, ממאגר ציי האוטובוסים של משרד התחבורה. ♿ פירושו נגיש לכיסאות גלגלים; אין בכך הבטחה שהרמפה תקינה או שהמקום פנוי."))
                                .font(.footnote).foregroundStyle(Theme.ink2)
                        }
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
        .task {
            while !Task.isCancelled {
                now = Date()
                try? await Task.sleep(for: .seconds(5))
            }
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
