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
                            } + liveBuses.filter {
                                !LiveMapRules.isDropped(ageSeconds: LiveMapRules.pingAge($0, now: Date()))
                            }.map { busItem($0) }, lines: [MapLine(id: "route", path: shape.path)],
                            initial: MapArea.fitting(MapLine(id: "route", path: shape.path).coordinates) ?? .israel)
                            List {
                                Section {
                                    if live.value != nil {
                                        Text(tr("\(liveBuses.count) buses on this line now", "\(liveBuses.count) אוטובוסים בקו עכשיו")
                                             + liveAgeText)
                                            .font(.footnote.bold())
                                    } else if let error = live.error {
                                        Text(tr("Live buses unavailable: \(error)", "האוטובוסים החיים לא זמינים: \(error)"))
                                            .font(.footnote).foregroundStyle(Theme.amber)
                                    } else {
                                        HStack { ProgressView(); Text(tr("Finding buses on this line…", "מחפש אוטובוסים בקו…")).font(.footnote) }
                                    }
                                }
                                Section("\(value.operatorName ?? "") · \(shape.stops.count) " + tr("stops", "תחנות")) {
                                    Text("\(value.from ?? "") ← \(value.to ?? "")").font(.footnote)
                                    Text(tr("The line on the map joins the stops; it is not street geometry.",
                                            "הקו במפה מחבר את התחנות; זו לא גאומטריית רחובות."))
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

    private var liveBuses: [Bus] {
        guard let lineRef, let operatorRef else { return [] }
        return LiveMapRules.onRoute(live.value?.buses ?? [], lineRef: lineRef, operatorRef: operatorRef)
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
                let lines = value.shapes.enumerated().map { MapLine(id: "s\($0.offset)", path: $0.element.path,
                    color: [0x4CCB7A, 0x6EA8FF, 0xE6C36A, 0xE76624, 0xD48BFF][$0.offset % 5]) }
                VStack(spacing: 0) {
                    ZiondataMap(items: [], lines: lines, initial: MapArea.fitting(lines.flatMap(\.coordinates)) ?? .israel)
                    let names = Set(value.shapes.compactMap(\.operatorName)).sorted().joined(separator: " · ")
                    Text(tr("\(value.shapes.count) routes across the country: \(names)", "\(value.shapes.count) מסלולים בארץ: \(names)"))
                        .font(.footnote).foregroundStyle(Theme.ink2).padding()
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
                Section {
                    HStack {
                        TextField(tr("Line number", "מספר קו"), text: $entry)
                            // Line numbers are digits plus the odd Hebrew
                            // suffix (5א): no autocorrect fighting them.
                            .autocorrectionDisabled(true)
                            .textInputAutocapitalization(.never)
                            .keyboardType(.numbersAndPunctuation)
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
                    Section(tr("Suggestions", "הצעות")) {
                        ForEach(lineSuggestions) { saved in
                            Button {
                                entry = saved.line
                                open()
                            } label: {
                                Label(tr("Line \(saved.line)", "קו \(saved.line)"), systemImage: "clock.arrow.circlepath")
                            }
                            .accessibilityHint(tr("Show this line", "הצגת הקו הזה"))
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
    @Environment(Buses.self) private var buses
    @State private var delays = Resource<Delays>()
    @State private var changes = Resource<RouteChanges>()
    @State private var operators = Resource<Operators>()
    @State private var kind = Launch.value("kind") ?? "late"

    var body: some View {
        NavigationStack {
            List {
                Picker("", selection: $kind) {
                    Text(tr("Late", "איחורים")).tag("late")
                    Text(tr("Unusual", "חריגים")).tag("odd")
                    Text(tr("Route changes", "שינויי מסלול")).tag("routes")
                }
                .pickerStyle(.segmented)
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
    }

    @ViewBuilder private var delaySection: some View {
        if let value = delays.value {
            let rows = (kind == "late" ? value.delays : value.unusual) ?? []
            Section(tr("\(rows.count) in the last 30 minutes", "\(rows.count) ב־30 הדקות האחרונות")) {
                if !value.available { Text(tr("Delay data is unavailable right now.", "נתוני העיכובים לא זמינים כרגע.")) }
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
                            Text(delay.description).font(.subheadline)
                                .foregroundStyle((delay.lateMin ?? 0) >= 20 ? Theme.red : Theme.amber)
                            if let name = operatorName(delay) { Text(name).font(.caption).foregroundStyle(Theme.ink2) }
                        }
                    }
                }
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
