import SwiftUI
import ZiondataKit

/// One direction of a line: its path, stops and the buses on it now.
struct RouteScreen: View {
    @Environment(Buses.self) private var buses
    let line: String
    let lineRef: Int?
    let operatorRef: String?
    @State private var route = Resource<LineRoute>()
    @State private var live = Resource<BusFeed>()
    /// Ticks so estimated bus markers creep forward between polls,
    /// as on the live map.
    @State private var now = Date()

    var body: some View {
        Group {
            if let lineRef, let operatorRef {
                ResourceView(route, retry: { Task { await load(lineRef, operatorRef) } }) { value in
                    if let shape = value.shape, value.found {
                        VStack(spacing: 0) {
                            ZiondataMap(items: shape.stops.enumerated().compactMap { index, stop in
                                guard stop.coordinates.count == 2 else { return nil }
                                return MapItem(id: "h\(index)", lat: stop.coordinates[1], lon: stop.coordinates[0],
                                               title: stop.name ?? "", subtitle: stop.locationText, color: 0xEFEFEF)
                            } + RouteDirection.arrows(path: value.mapPath).enumerated().map { index, arrow in
                                // chevron.right points east; the kit rotates
                                // it to the route's heading at that point.
                                MapItem(id: "dir\(index)", lat: arrow.lat, lon: arrow.lon,
                                        title: tr("Direction of travel", "כיוון הנסיעה"),
                                        subtitle: tr("towards \(value.to ?? "")", "אל \(value.to ?? "")"),
                                        symbol: "chevron.right", color: 0x6EA8FF,
                                        heading: arrow.heading, size: 13)
                            } + liveBuses.map { busItem($0, now: now) },
                            lines: value.mapPath.isEmpty ? [] : [MapLine(id: "route", path: value.mapPath)],
                            initial: MapArea.fitting(
                                (value.mapPath.isEmpty ? shape.path : value.mapPath)
                                    .compactMap { $0.count >= 2 ? MapLine(id: "fit", path: [$0]).coordinates.first : nil }
                            ) ?? .israel)
                            List {
                                Section {
                                    if live.value != nil {
                                        Text(tr("\(liveBuses.count) buses on this line now", "\(liveBuses.count) אוטובוסים בקו עכשיו")
                                             + liveAgeText)
                                            .font(.footnote.bold())
                                        if let newest = liveBuses.compactMap({ LiveMapRules.pingAge($0, now: Date()) }).min() {
                                            Text(tr("Newest position \(AsOfBar.ageText(ageSeconds: newest)). Refreshes every 15 seconds.",
                                                    "המיקום האחרון \(AsOfBar.ageText(ageSeconds: newest)). מתרענן כל 15 שניות."))
                                                .font(.caption).foregroundStyle(Theme.ink2)
                                        }
                                    } else if let error = live.error {
                                        Text(tr("Live buses unavailable: \(error)", "האוטובוסים החיים לא זמינים: \(error)"))
                                            .font(.footnote).foregroundStyle(Theme.amber)
                                    } else {
                                        HStack { ProgressView(); Text(tr("Finding buses on this line…", "מחפש אוטובוסים בקו…")).font(.footnote) }
                                    }
                                }
                                if !liveBuses.isEmpty {
                                    Section(tr("Buses now: direction & next stops", "אוטובוסים עכשיו: כיוון ותחנות הבאות")) {
                                        ForEach(liveBuses) { bus in
                                            busDirectionRow(bus, shape: shape, towards: value.to)
                                        }
                                        Text(tr("Next stops are worked out from the bus position along the straight stop-to-stop line; distances are along that line, not road metres.",
                                                "התחנות הבאות מחושבות ממיקום האוטובוס לאורך הקו הישר בין התחנות; המרחקים לאורך הקו, לא מטרי כביש."))
                                            .font(.caption2).foregroundStyle(Theme.ink2)
                                    }
                                }
                                Section("\(value.operatorName ?? "") · \(shape.stops.count) " + tr("stops", "תחנות")) {
                                    Label(tr("Direction: \(value.from ?? "") → \(value.to ?? "")",
                                             "כיוון: \(value.from ?? "") ← \(value.to ?? "")"),
                                          systemImage: "arrow.right")
                                        .font(.footnote.bold())
                                    Text(value.mapPath.isEmpty
                                         ? tr("Geometry missing: no GTFS street shape (geometry: gtfs_shape) from the server, so no route line is drawn — a straight schematic through the stops would not be the road path. Stops are marked in order.",
                                              "הגאומטריה חסרה: אין צורת רחובות של GTFS (geometry: gtfs_shape) מהשרת, אז לא מצויר קו מסלול — קו סכמטי ישר דרך התחנות לא יהיה מסלול הכביש. התחנות מסומנות לפי הסדר.")
                                         : tr("Arrows show the way buses travel. The line follows the GTFS street shape (geometry: gtfs_shape).",
                                              "החצים מראים לאן האוטובוסים נוסעים. הקו עוקב אחר צורת הרחובות של GTFS (geometry: gtfs_shape)."))
                                        .font(.caption2).foregroundStyle(Theme.ink2)
                                    ForEach(Array(shape.stops.enumerated()), id: \.offset) { index, stop in
                                        LabeledContent("\(index + 1). \(stop.name ?? "")", value: stop.locationText)
                                    }
                                }
                            }
                            .ziondataList()
                        }
                    } else {
                        EmptyState(tr("No route today", "אין מסלול היום"), symbol: "point.topleft.down.to.point.bottomright.curvepath")
                    }
                }
                .task { await load(lineRef, operatorRef) }
                .task {
                    while !Task.isCancelled {
                        now = Date()
                        try? await Task.sleep(for: .seconds(5))
                    }
                }
                .task(id: "live-\(lineRef)-\(operatorRef)") {
                    // The route's own buses only, refreshed like the live
                    // map. An older server ignores the filter and sends
                    // the country; onRoute below still keeps just this
                    // route, so either answer is correct.
                    await live.poll(every: LiveMapRules.pollSeconds) {
                        try await buses.api.get("api/buses", query: [
                            "line_ref": "\(lineRef)", "operator_ref": operatorRef,
                        ], timeout: 20)
                    }
                }
            } else {
                LineShapesScreen(line: line)
            }
        }
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
    }

    /// The delay list has no line number, so take it from the route once loaded.
    private var title: String {
        let number = line.isEmpty ? (route.value?.line ?? "") : line
        return number.isEmpty ? tr("Route", "מסלול") : tr("Line \(number)", "קו \(number)")
    }

    /// Typical report age of this route's buses, so "now" stays honest.
    private var liveAgeText: String {
        guard let median = LiveMapRules.medianReportAgeSeconds(liveBuses, now: Date()) else { return "" }
        let minutes = max(1, Int((median / 60).rounded()))
        return tr(" · positions typically ~\(minutes) min old", " · המיקומים בני כ־\(minutes) דק׳ בדרך כלל")
    }

    /// Buses whose last report is still a position. The count and the
    /// pins use the same set, so "3 buses now" never draws two.
    private var liveBuses: [Bus] {
        guard let lineRef, let operatorRef else { return [] }
        return LiveMapRules.onRoute(live.value?.buses ?? [], lineRef: lineRef, operatorRef: operatorRef)
            .filter { !LiveMapRules.isDropped(ageSeconds: LiveMapRules.pingAge($0, now: Date())) }
    }

    @ViewBuilder
    private func busDirectionRow(_ bus: Bus, shape: LineRoute.Shape, towards: String?) -> some View {
        let stops = shape.stops.compactMap { stop -> (name: String, lat: Double, lon: Double)? in
            guard stop.coordinates.count == 2 else { return nil }
            return (stop.name ?? "", stop.coordinates[1], stop.coordinates[0])
        }
        let progress = RouteDirection.progress(lat: bus.lat, lon: bus.lon, stops: stops)
        VStack(alignment: .leading, spacing: 3) {
            Text([bus.lineName.map { tr("Line \($0)", "קו \($0)") },
                  RouteDirection.busHeading(bus).flatMap { RouteDirection.compass($0) }
                      .map { tr("heading \($0)", "נוסע ל\($0)") },
                  towards.map { tr("towards \($0)", "אל \($0)") }]
                .compactMap { $0 }.joined(separator: " · "))
                .font(.subheadline.bold())
            if let progress, !progress.nextStops.isEmpty {
                Text(tr("Next: ", "הבאה: ")
                     + progress.nextStops.map {
                         "\($0.index + 1). \($0.name) (~\($0.aheadMetres) m)"
                     }.joined(separator: " → "))
                    .font(.caption).foregroundStyle(Theme.ink2)
                ProgressView(value: progress.fraction)
                    .accessibilityLabel(tr("About \(Int((progress.fraction * 100).rounded()))% along the route",
                                           "בערך \(Int((progress.fraction * 100).rounded()))% מהמסלול"))
            } else if let progress {
                Text(tr("Too far from the route line (~\(progress.offRouteMetres) m) to name the next stop.",
                        "רחוק מדי מקו המסלול (~\(progress.offRouteMetres) מטר) כדי לנקוב בתחנה הבאה."))
                    .font(.caption).foregroundStyle(Theme.amber)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private func load(_ lineRef: Int, _ operatorRef: String) async {
        await route.load { try await buses.api.get("api/line", query: ["line_ref": "\(lineRef)", "operator_ref": operatorRef]) }
    }
}

/// Every route that carries this line number today.
struct LineShapesScreen: View {
    @Environment(Buses.self) private var buses
    let line: String
    @State private var shapes = Resource<Shapes>()

    var body: some View {
        ResourceView(shapes, retry: { Task { await load() } }) { value in
            if value.shapes.isEmpty {
                EmptyState(tr("No routes for line \(line) today", "אין היום מסלולים לקו \(line)"), symbol: "bus")
            } else {
                // GTFS street shapes only; geometry missing draws no line.
                let lines = value.shapes.enumerated().compactMap { entry -> MapLine? in
                    let path = value.mapPath(entry.element)
                    guard !path.isEmpty else { return nil }
                    return MapLine(id: "s\(entry.offset)", path: path,
                        color: [0x4CCB7A, 0x6EA8FF, 0xE6C36A, 0xE76624, 0xD48BFF][entry.offset % 5])
                }
                let missingShapes = value.shapes.count - lines.count
                VStack(spacing: 0) {
                    ZiondataMap(items: value.shapes.enumerated().flatMap { shapeIndex, shape in
                        RouteDirection.arrows(path: value.mapPath(shape), spacingMetres: 1500, maxCount: 12)
                            .enumerated().map { index, arrow in
                                MapItem(id: "dir\(shapeIndex)-\(index)", lat: arrow.lat, lon: arrow.lon,
                                        title: tr("Direction of travel", "כיוון הנסיעה"),
                                        symbol: "chevron.right",
                                        color: [0x4CCB7A, 0x6EA8FF, 0xE6C36A, 0xE76624, 0xD48BFF][shapeIndex % 5],
                                        heading: arrow.heading, size: 13)
                            }
                    }, lines: lines, initial: MapArea.fitting(lines.flatMap(\.coordinates)) ?? .israel)
                    let names = Set(value.shapes.compactMap(\.operatorName)).sorted().joined(separator: " · ")
                    Text(value.truncated == true
                         ? tr("First \(value.shapes.count) routes across the country (more exist): \(names)",
                              "\(value.shapes.count) המסלולים הראשונים בארץ (יש עוד): \(names)")
                         : tr("\(value.shapes.count) routes across the country: \(names)", "\(value.shapes.count) מסלולים בארץ: \(names)"))
                        .font(.footnote).foregroundStyle(Theme.ink2).padding(.horizontal).padding(.top)
                    Text(missingShapes > 0
                         ? tr("Geometry missing for \(missingShapes) of \(value.shapes.count) routes: no GTFS street shape (geometry: gtfs_shape) from the server, so those routes are not drawn as straight schematic lines. Solid lines follow GTFS street shapes; arrows show direction.",
                              "הגאומטריה חסרה עבור \(missingShapes) מתוך \(value.shapes.count) מסלולים: אין צורת רחובות של GTFS (geometry: gtfs_shape) מהשרת, אז המסלולים האלה לא מצוירים כקווים סכמטיים ישרים. קווים מלאים עוקבים אחר צורות רחובות של GTFS; החצים מראים כיוון.")
                         : tr("Arrows show each route's direction. Lines follow GTFS street shapes (geometry: gtfs_shape).",
                              "החצים מראים את כיוון כל מסלול. הקווים עוקבים אחר צורות רחובות של GTFS (geometry: gtfs_shape)."))
                        .font(.caption2).foregroundStyle(Theme.ink2).padding(.horizontal).padding(.bottom, 4)
                    AsOfBar(asOf: shapes.asOf, cached: shapes.isCached).padding(.bottom, 8)
                }
            }
        }
        .toolbar {
            Button {
                buses.savedLines.toggle(SavedLine(line: line))
            } label: {
                Image(systemName: buses.savedLines.contains(line) ? "star.fill" : "star")
            }
            .accessibilityLabel(tr("Save line", "שמירת קו"))
        }
        .task { await load() }
    }

    private func load() async {
        await shapes.load { try await buses.api.get("api/shapes", query: ["line": line]) }
    }
}

struct LinesScreen: View {
    @Environment(Buses.self) private var buses
    @State private var entry = ""
    @State private var path: [String] = Launch.value("line").map { [$0] } ?? []

    var body: some View {
        NavigationStack(path: $path) {
            List {
                Section(tr("Find a line", "חיפוש קו")) {
                    HStack {
                        TextField(tr("Line number", "מספר קו"), text: $entry)
                            // Line numbers are digits plus the odd Hebrew
                            // suffix (5א): no autocorrect fighting them,
                            // and not the numbers keyboard, which has no
                            // Hebrew letters to type that suffix with.
                            .autocorrectionDisabled(true)
                            .textInputAutocapitalization(.never)
                            .keyboardType(.default)
                            .submitLabel(.search)
                            .onSubmit(open)
                            .accessibilityLabel(tr("Line number", "מספר קו"))
                            .accessibilityHint(tr("Saved and recent lines appear as you type",
                                                  "קווים שמורים ואחרונים מופיעים תוך כדי הקלדה"))
                        if !entry.isEmpty {
                            Button { entry = "" } label: {
                                Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.ink2)
                            }
                            .accessibilityLabel(tr("Clear line number", "ניקוי מספר הקו"))
                        }
                        Button(tr("Show", "הצגה"), action: open).disabled(entry.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                }
                if !lineSuggestions.isEmpty {
                    Section {
                        ForEach(lineSuggestions) { saved in
                            Button {
                                entry = saved.line
                                open()
                            } label: {
                                Label(tr("Line \(saved.line)", "קו \(saved.line)"), systemImage: "clock.arrow.circlepath")
                            }
                            .accessibilityHint(tr("Show this line", "הצגת הקו הזה"))
                        }
                    } header: {
                        HStack {
                            Text(tr("Suggestions", "הצעות"))
                            Spacer()
                            // Recent lines had no way out, unlike recent
                            // stops. Clearing drops only the recents;
                            // saved lines stay, here and below.
                            if !buses.recentLines.items.isEmpty {
                                Button(tr("Clear recent", "ניקוי אחרונים")) { buses.recentLines.replaceAll([]) }
                                    .font(.caption)
                                    .accessibilityLabel(tr("Clear recent lines", "ניקוי הקווים האחרונים"))
                            }
                        }
                    }
                }
                Section(tr("Saved lines", "קווים שמורים")) {
                    if buses.savedLines.items.isEmpty {
                        Text(tr("Open a line and tap the star to keep it here.", "פתחו קו ולחצו על הכוכב כדי לשמור אותו."))
                            .foregroundStyle(Theme.ink2)
                    }
                    ForEach(buses.savedLines.items) { saved in
                        NavigationLink(tr("Line \(saved.line)", "קו \(saved.line)"), value: saved.line)
                    }
                    .onDelete { offsets in offsets.map { buses.savedLines.items[$0].id }.forEach(buses.savedLines.remove) }
                }
            }
            .ziondataList()
            .navigationTitle(tr("Lines", "קווים"))
            .navigationDestination(for: String.self) { line in
                LineShapesScreen(line: line).navigationTitle(tr("Line \(line)", "קו \(line)"))
            }
        }
    }

    /// Saved and recent lines matching what is typed, recent first.
    private var lineSuggestions: [SavedLine] {
        let wanted = entry.trimmingCharacters(in: .whitespaces)
        var seen = Set<String>()
        return (buses.recentLines.items + buses.savedLines.items).filter {
            seen.insert($0.line).inserted && (wanted.isEmpty || $0.line.hasPrefix(wanted))
        }.prefix(8).map { $0 }
    }

    private func open() {
        let line = entry.trimmingCharacters(in: .whitespaces)
        if !line.isEmpty {
            buses.recordRecentLine(line)
            path.append(line)
        }
    }
}

struct AlertsScreen: View {
    /// Pushed from More: the More stack owns navigation then.
    var embedded = false
    @Environment(Buses.self) private var buses
    @State private var delays = Resource<Delays>()
    @State private var changes = Resource<RouteChanges>()
    @State private var operators = Resource<Operators>()
    @State private var kind = Launch.value("kind") ?? "late"

    var body: some View {
        if embedded { content } else { NavigationStack { content } }
    }

    private var content: some View {
            List {
                Section(tr("Show", "להציג")) {
                    Picker(tr("Show", "להציג"), selection: $kind) {
                        Text(tr("Late", "איחורים")).tag("late")
                        Text(tr("Unusual", "חריגים")).tag("odd")
                        Text(tr("Route changes", "שינויי מסלול")).tag("routes")
                    }
                    .pickerStyle(.segmented)
                    .accessibilityLabel(tr("Show late, unusual, or route changes",
                                           "הצגת איחורים, חריגים או שינויי מסלול"))
                }
                if let warning = buses.feedWarning { Text(warning).font(.footnote).foregroundStyle(Theme.amber) }
                if kind == "routes" { routeSection } else { delaySection }
            }
            .ziondataList()
            .navigationTitle(tr("Delays", "עיכובים"))
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) {
                AsOfBar(asOf: kind == "routes" ? changes.asOf : delays.asOf, cached: kind == "routes" ? changes.isCached : delays.isCached)
            }
            .task { await load() }
    }

    @ViewBuilder private var delaySection: some View {
        if let value = delays.value {
            let rows = (kind == "late" ? value.delays : value.unusual) ?? []
            Section {
                if !value.available { Text(tr("Delay data is unavailable right now.", "נתוני העיכובים לא זמינים כרגע.")) }
                if value.available && rows.isEmpty {
                    Text(tr("Nothing flagged in the last 30 minutes.", "לא סומן דבר ב־30 הדקות האחרונות."))
                        .foregroundStyle(Theme.ink2)
                }
                ForEach(rows.prefix(80)) { delay in
                    NavigationLink {
                        RouteScreen(line: delay.line ?? "", lineRef: delay.lineRef,
                                    operatorRef: delay.operatorRef.map(String.init))
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(title(delay)).font(.headline)
                                Spacer()
                                Text(Format.clock(delay.at)).font(.caption).foregroundStyle(Theme.ink2)
                            }
                            Text(delay.localizedDescription()).font(.subheadline)
                                .foregroundStyle((delay.lateMin ?? 0) >= 20 ? Theme.red : Theme.amber)
                            if let note = delay.sanityNote {
                                Text(note).font(.caption).foregroundStyle(Theme.amber)
                            }
                            if let name = operatorName(delay) { Text(name).font(.caption).foregroundStyle(Theme.ink2) }
                        }
                    }
                }
            } header: {
                Text(tr("\(rows.count) in the last 30 minutes", "\(rows.count) ב־30 הדקות האחרונות"))
            } footer: {
                // The list is capped for scrolling; the header count is
                // the whole scan, so say when rows are being held back.
                if rows.count > 80 {
                    Text(tr("Showing the first 80 of \(rows.count).", "מוצגים 80 הראשונים מתוך \(rows.count)."))
                }
            }
            Section(tr("How a bus gets flagged", "איך אוטובוס מסומן")) {
                Text(tr("Late: it left its first stop well after the timetable, or was first seen long after it should have started. "
                        + "Unusual: two buses on one line running together, a bus standing still a long time, or a bus far from its route. "
                        + "Flags rest on the buses' own position reports, so a bus whose GPS drops out can look worse than it is.",
                        "איחור: יצא מהתחנה הראשונה הרבה אחרי לוח הזמנים, או נראה לראשונה הרבה אחרי שהיה אמור להתחיל. "
                        + "חריג: שני אוטובוסים באותו קו נוסעים צמוד, אוטובוס שעומד זמן רב, או אוטובוס רחוק מהמסלול שלו. "
                        + "הסימונים נשענים על דיווחי המיקום של האוטובוסים עצמם, כך שאוטובוס שה־GPS שלו נקטע עלול להיראות גרוע מכפי שהוא."))
                    .font(.footnote).foregroundStyle(Theme.ink2)
            }
        } else if let error = delays.error {
            Text(error).foregroundStyle(Theme.amber)
        } else {
            HStack { ProgressView(); Text(tr("Checking delays. This can take half a minute.", "בודק עיכובים. זה יכול לקחת חצי דקה.")) }
        }
    }

    private func operatorName(_ delay: Delay) -> String? {
        guard let ref = delay.operatorRef else { return nil }
        return operators.value?.operators.first { $0.ref == String(ref) }?.name
    }

    private func title(_ delay: Delay) -> String {
        let name: String
        switch delay.kind {
        case "bunched": name = tr("Bunched", "צמודים")
        case "long_stop", "terminal_wait": name = tr("Standing still", "עומד במקום")
        case "off_route": name = tr("Off its route", "מחוץ למסלול")
        case "ahead": name = tr("Ahead of schedule", "מקדים את לוח הזמנים")
        default: name = delay.lateMin.map { tr("\($0) min late", "באיחור \($0) דק׳") } ?? tr("Late", "באיחור")
        }
        return delay.line.map { "\(name) · " + tr("Line \($0)", "קו \($0)") } ?? name
    }

    @ViewBuilder private var routeSection: some View {
        if let value = changes.value {
            let rows = value.changes ?? []
            Section(value.unavailable
                    ? tr("Route changes", "שינויי מסלול")
                    : tr("Compared with a week earlier: \(value.linesChecked ?? 0) lines", "בהשוואה לשבוע שעבר: \(value.linesChecked ?? 0) קווים")) {
                if value.status == "computing" {
                    Text(tr("Still checking. Pull to refresh in a few minutes.", "הבדיקה עדיין רצה. משכו לרענון בעוד כמה דקות."))
                } else if value.unavailable {
                    // The comparison could not run: say so, never "nothing changed".
                    Text(tr("Route-change comparison is unavailable right now.", "השוואת שינויי המסלול לא זמינה כרגע."))
                        .foregroundStyle(Theme.amber)
                } else if rows.isEmpty {
                    Text(tr("No line changed its stops.", "אף קו לא שינה תחנות.")).foregroundStyle(Theme.ink2)
                }
                ForEach(rows) { change in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(tr("Line \(change.line ?? "?")", "קו \(change.line ?? "?")") + " · " + (change.operatorName ?? "")).font(.headline)
                        Text("\(change.from ?? "") ← \(change.to ?? "")").font(.caption)
                        ForEach(Array((change.stopsAdded ?? []).enumerated()), id: \.offset) { Text("+ \($0.element.name ?? "")").foregroundStyle(Theme.green) }
                        ForEach(Array((change.stopsRemoved ?? []).enumerated()), id: \.offset) { Text("− \($0.element.name ?? "")").foregroundStyle(Theme.red) }
                    }
                }
            }
        } else if let error = changes.error {
            Text(error).foregroundStyle(Theme.amber)
        } else {
            ProgressView()
        }
    }

    private func load() async {
        async let a: Void = delays.load { try await buses.api.get("api/delays", timeout: 90) }
        async let b: Void = changes.load { try await buses.api.get("api/route-changes") }
        async let c: Void = buses.loadStatus()
        async let d: Void = operators.load { try await buses.api.get("api/operators") }
        _ = await (a, b, c, d)
    }
}
