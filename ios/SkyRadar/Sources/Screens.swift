import Charts
import SwiftUI
import ZiondataKit

// MARK: - Ben Gurion: inbound now + the board

enum BoardKind: String, CaseIterable {
    case all, arrivals, departures
}

struct AirportScreen: View {
    @Environment(Radar.self) private var radar
    @State private var kind = BoardKind(rawValue: Launch.value("board") ?? "") ?? .arrivals
    @State private var selected: Plane?

    var body: some View {
        NavigationStack {
            List {
                Section(tr("On approach to Ben Gurion", "בגישה לנתב״ג")) {
                    if let live = radar.live.value {
                        if live.approach.isEmpty {
                            Text(tr("No Israeli aircraft on approach right now. Flights still far away are in Airlines.",
                                    "אין כרגע מטוסים ישראליים בגישה. טיסות שעדיין רחוקות נמצאות בחברות."))
                                .foregroundStyle(Theme.ink2)
                        }
                        ForEach(live.approach) { plane in
                            Button { selected = plane } label: { PlaneRow(plane: plane) }
                                .buttonStyle(.plain)
                        }
                    } else {
                        Text(radar.live.error ?? tr("Loading live planes…", "טוען מטוסים חיים…"))
                            .foregroundStyle(Theme.ink2)
                    }
                }
                if let matched = radar.live.value?.schedule?.matched, !matched.isEmpty {
                    Section(tr("On time — Israeli flights in the air", "בזמן — טיסות ישראליות באוויר")) {
                        ForEach(matched) { LegRow(leg: $0) }
                    }
                }
                Section {
                    Picker(tr("Board", "לוח"), selection: $kind) {
                        Text(tr("All", "הכול")).tag(BoardKind.all)
                        Text(tr("Arrivals", "נחיתות")).tag(BoardKind.arrivals)
                        Text(tr("Departures", "המראות")).tag(BoardKind.departures)
                    }
                    .pickerStyle(.segmented)
                    boardRows
                } header: {
                    Text(tr("On-time board", "לוח זמנים"))
                } footer: {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(tr("From 2 hours ago to 6 hours ahead, Israel time. Source: Israel Airports Authority.",
                                "משעתיים אחורה עד 6 שעות קדימה, שעון ישראל. מקור: רשות שדות התעופה."))
                        if radar.board.value?.available == true {
                            AsOfBar(asOf: radar.board.value?.asOfDate ?? radar.board.asOf,
                                    cached: radar.board.isCached, live: !radar.paused)
                        }
                    }
                }
            }
            .ziondataList()
            .refreshable {
                async let live: Void = radar.loadLive()
                async let board: Void = radar.loadBoard()
                _ = await (live, board)
            }
            .safeAreaInset(edge: .bottom) {
                AsOfBar(asOf: radar.live.value?.asOfDate ?? radar.live.asOf,
                        cached: radar.live.isCached || radar.live.value?.stale == true,
                        live: !radar.paused)
            }
            .navigationTitle(tr("Ben Gurion", "נתב״ג"))
            .sheet(item: $selected) { plane in
                PlaneDetail(plane: plane, onFollow: {
                    selected = nil
                    radar.follow(plane)
                }).presentationDetents([.medium, .large])
            }
            .task { await radar.loadBoard() }
        }
    }

    /// The flights board (city, code, operator) when it answers; otherwise
    /// the schedule already inside the planes live answer. Never blank
    /// just because one service is slow.
    @ViewBuilder private var boardRows: some View {
        if radar.board.value?.available == true {
            let flights = (radar.board.value?.flights ?? []).filter {
                kind == .all || $0.direction == (kind == .arrivals ? "arrival" : "departure")
            }
            if flights.isEmpty {
                Text(tr("No flights listed right now.", "אין טיסות ברשימה כרגע.")).foregroundStyle(Theme.ink2)
            }
            ForEach(flights) { BoardFlightRow(row: $0, showDirection: kind == .all) }
        } else {
            let legs = (radar.live.value?.schedule?.board ?? []).filter {
                kind == .all || $0.isArrival == (kind == .arrivals)
            }
            if legs.isEmpty {
                Text(tr("No flights listed right now.", "אין טיסות ברשימה כרגע.")).foregroundStyle(Theme.ink2)
            }
            ForEach(legs) { LegRow(leg: $0) }
        }
    }
}

struct BoardFlightRow: View {
    let row: BoardFlight
    var showDirection = false

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading) {
                Text(row.scheduled).font(.headline).monospacedDigit()
                if let expected = row.expected, expected != row.scheduled {
                    Text(expected).font(.caption).monospacedDigit()
                        .foregroundStyle((row.delayMin ?? 0) >= 15 ? Theme.red : Theme.green)
                }
            }
            .frame(width: 52, alignment: .leading)
            VStack(alignment: .leading, spacing: 2) {
                Text("\(row.city) (\(row.code))").font(.subheadline).lineLimit(1)
                Text("\(row.flight) · \(row.operatorName) · " + tr("Terminal \(row.terminal)", "טרמינל \(row.terminal)")
                     + (showDirection
                        ? " · " + (row.direction == "arrival" ? tr("Arrival", "נחיתה") : tr("Departure", "המראה"))
                        : ""))
                    .font(.caption).foregroundStyle(Theme.ink2).lineLimit(2)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Text(row.status).font(.caption.weight(.semibold)).multilineTextAlignment(.trailing)
                if let delay = row.delayMin, abs(delay) >= 5 {
                    Text(delay > 0 ? "+\(delay)′" : "\(delay)′").font(.caption)
                        .foregroundStyle(delay >= 30 ? Theme.red : delay >= 10 ? Theme.amber : Theme.green)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }
}

struct LegRow: View {
    let leg: Leg

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading) {
                Text(leg.scheduled ?? "–").font(.headline).monospacedDigit()
                if let expected = leg.expected, expected != leg.scheduled {
                    Text(expected).font(.caption).monospacedDigit().foregroundStyle(tint)
                }
            }
            .frame(width: 52, alignment: .leading)
            VStack(alignment: .leading, spacing: 2) {
                Text(leg.other ?? leg.flight).font(.subheadline).lineLimit(1)
                Text([leg.flight, leg.terminal.map { tr("Terminal \($0)", "טרמינל \($0)") }].compactMap { $0 }.joined(separator: " · "))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Text(leg.status ?? "").font(.caption.weight(.semibold)).multilineTextAlignment(.trailing)
                if let delay = leg.delayMin, abs(delay) >= 5 {
                    Text(delay > 0 ? "+\(delay)′" : "\(delay)′").font(.caption).foregroundStyle(tint)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var tint: Color {
        guard let delay = leg.delayMin else { return Theme.ink2 }
        return delay >= 30 ? Theme.red : delay >= 10 ? Theme.amber : Theme.green
    }
}

// MARK: - Airlines: our flights with progress, Israeli aircraft, fleets

enum FleetSort: String, CaseIterable {
    case size, name, kind
}

struct AirlinesScreen: View {
    @Environment(Radar.self) private var radar
    @State private var selected: Flight?
    @State private var selectedPlane: Plane?
    @State private var selectedFleet: Fleet?
    @State private var fleetKind = "all"
    @State private var fleetSort = FleetSort.size

    var body: some View {
        NavigationStack {
            let live = radar.live.value
            let flying = Set((live?.israeliPlanes ?? []).map(\.hex))
            List {
                airlineSections
                Section(tr("Israeli aircraft in the sky: \(live?.israeliPlanes.count ?? 0)",
                           "מטוסים ישראליים בשמיים: \(live?.israeliPlanes.count ?? 0)")) {
                    if let live {
                        if live.israeliPlanes.isEmpty {
                            Text(tr("None in range right now.", "אין כרגע בטווח.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(live.israeliPlanes.sorted { $0.name < $1.name }) { plane in
                            Button { selectedPlane = plane } label: { PlaneRow(plane: plane) }
                                .buttonStyle(.plain)
                        }
                    } else {
                        Text(radar.live.error ?? tr("Loading live planes…", "טוען מטוסים חיים…"))
                            .foregroundStyle(Theme.ink2)
                    }
                }
                fleetsSection(flying: flying)
            }
            .ziondataList()
            .refreshable {
                async let live: Void = radar.loadLive()
                async let airlines: Void = radar.loadAirlines()
                async let fleets: Void = radar.loadFleets()
                _ = await (live, airlines, fleets)
            }
            .safeAreaInset(edge: .bottom) {
                // Two clocks on this screen, both kept: this bar
                // is the live-planes feed, the section footer is
                // the airline-flights answer. Each now says which
                // feed it dates, so neither looks like the other.
                AsOfBar(asOf: radar.live.value?.asOfDate ?? radar.live.asOf,
                        cached: radar.live.isCached || radar.live.value?.stale == true,
                        note: tr("live planes", "מטוסים חיים"),
                        live: !radar.paused)
            }
            .navigationTitle(tr("Airlines", "חברות"))
            .sheet(item: $selected) { FlightDetail(flight: $0).presentationDetents([.medium, .large]) }
            .sheet(item: $selectedPlane) { plane in
                PlaneDetail(plane: plane, onFollow: {
                    selectedPlane = nil
                    radar.follow(plane)
                }).presentationDetents([.medium, .large])
            }
            .sheet(item: $selectedFleet) { fleet in
                FleetDetail(fleet: fleet, live: radar.live.value)
                    .presentationDetents([.medium, .large])
            }
            .task {
                async let airlines: Void = radar.loadAirlines()
                async let fleets: Void = radar.loadFleets()
                _ = await (airlines, fleets)
            }
        }
    }

    /// Israeli airline flights grouped like the flights website:
    /// inbound, outbound, other routes, route not known, on the ground.
    @ViewBuilder private var airlineSections: some View {
        if let answer = radar.airlines.value {
            Section {
                if !answer.liveAvailable {
                    Text(tr("Live feed paused. Showing the worldwide snapshot, up to 15 minutes old.",
                            "השידור החי מושהה. מוצגת התמונה העולמית, מלפני עד 15 דקות."))
                        .font(.footnote).foregroundStyle(Theme.amber)
                }
                if answer.airlines.isEmpty {
                    Text(tr("No Israeli airline flights seen right now.",
                            "לא נראות כרגע טיסות של חברות ישראליות.")).foregroundStyle(Theme.ink2)
                }
            } header: {
                Text(tr("Israeli airline flights", "טיסות של חברות ישראליות"))
            } footer: {
                AsOfBar(asOf: answer.asOfDate ?? radar.airlines.asOf,
                        cached: radar.airlines.isCached || !answer.liveAvailable,
                        note: answer.liveAvailable
                            ? tr("airline flights", "טיסות חברות")
                            : tr("airline flights · snapshot, not live", "טיסות חברות · תמונה, לא חי"),
                        live: !radar.paused && answer.liveAvailable)
            }
            flightGroup(tr("Inbound to Ben Gurion", "בדרך לנתב״ג"), answer.toTlv)
            flightGroup(tr("Outbound from Ben Gurion", "יוצאות מנתב״ג"), answer.fromTlv)
            flightGroup(tr("Other routes", "מסלולים אחרים"), answer.otherRoutes)
            flightGroup(tr("Route not known", "המסלול לא ידוע"), answer.routeUnknown)
            flightGroup(tr("On the ground", "על הקרקע"), answer.onGroundAirlines)
        } else if radar.airlines.error != nil {
            Section(tr("Israeli airline flights", "טיסות של חברות ישראליות")) {
                Text(tr("Airline flight progress is unavailable right now.",
                        "התקדמות טיסות החברות לא זמינה כרגע.")).foregroundStyle(Theme.ink2)
            }
        } else {
            Section(tr("Israeli airline flights", "טיסות של חברות ישראליות")) {
                HStack { ProgressView(); Text(tr("Loading airline flights…", "טוען טיסות חברות…")).foregroundStyle(Theme.ink2) }
            }
        }
    }

    @ViewBuilder private func flightGroup(_ title: String, _ flights: [Flight]) -> some View {
        if !flights.isEmpty {
            Section("\(title) · \(flights.count)") {
                ForEach(flights) { flight in
                    Button { selected = flight } label: { FlightRow(flight: flight) }
                        .buttonStyle(.plain)
                }
            }
        }
    }

    @ViewBuilder private func fleetsSection(flying: Set<String>) -> some View {
        Section(tr("Fleets", "ציים")) {
            let value = radar.fleets.value
            let fleets = value?.fleets ?? []
            if let value, value.unknownShare >= 0.5, !fleets.isEmpty {
                Text(tr("Owners are mostly missing: \(value.unknownCount) of \(value.totalRegistrations) registrations have no owner loaded, so this is a register of tail numbers, not a ranking of fleets yet.",
                        "רוב הבעלים חסרים: ל־\(value.unknownCount) מתוך \(value.totalRegistrations) רישומים אין בעלים טעון, אז זה מרשם מספרי זנב, לא דירוג ציים עדיין."))
                    .font(.footnote).foregroundStyle(Theme.amber)
            }
            if fleets.isEmpty {
                Text(radar.fleets.error ?? tr("The fleet register is not loaded on the server right now.",
                                              "מרשם הציים לא טעון כרגע בשרת."))
                    .foregroundStyle(Theme.ink2)
            } else {
                Picker(tr("Owner kind", "סוג בעלים"), selection: $fleetKind) {
                    Text(tr("All kinds", "כל הסוגים")).tag("all")
                    ForEach(["airline", "cargo", "company", "private", "government", "unknown"], id: \.self) { kind in
                        Text(fleetKindName(kind)).tag(kind)
                    }
                }
                Picker(tr("Sort by", "מיון"), selection: $fleetSort) {
                    Text(tr("Fleet size", "גודל צי")).tag(FleetSort.size)
                    Text(tr("Name", "שם")).tag(FleetSort.name)
                    Text(tr("Kind", "סוג")).tag(FleetSort.kind)
                }
                let rows = fleets
                    .filter { fleetKind == "all" || $0.kind == fleetKind }
                    .sorted {
                        switch fleetSort {
                        case .size: return ($0.count, $1.label) > ($1.count, $0.label)
                        case .name: return $0.label.localizedStandardCompare($1.label) == .orderedAscending
                        case .kind: return ($0.kind, -$0.count, $0.label) < ($1.kind, -$1.count, $1.label)
                        }
                    }
                if rows.isEmpty {
                    Text(tr("No fleet matches that filter.", "אין צי שמתאים למסנן.")).foregroundStyle(Theme.ink2)
                }
                ForEach(rows) { fleet in
                    Button { selectedFleet = fleet } label: {
                        LabeledContent {
                            VStack(alignment: .trailing) {
                                Text("\(fleet.count)").monospacedDigit()
                                let up = fleet.hexes.filter(flying.contains).count
                                if up > 0 { Text(tr("\(up) flying", "\(up) באוויר")).font(.caption).foregroundStyle(Theme.green) }
                            }
                        } label: {
                            Text(fleet.label)
                            Text("\(fleetKindName(fleet.kind)) · \(fleet.types.prefix(3).joined(separator: ", "))")
                                .font(.caption)
                        }
                    }
                    .buttonStyle(.plain)
                }
                if let value {
                    Text(tr("\(fleets.count) fleets · \(value.totalRegistrations) registrations"
                            + (Format.date(value.updated).map { " · updated \(Format.clock($0))" } ?? ""),
                            "\(fleets.count) ציים · \(value.totalRegistrations) רישומים"
                            + (Format.date(value.updated).map { " · עודכן \(Format.clock($0))" } ?? "")))
                        .font(.caption).foregroundStyle(Theme.ink2)
                }
            }
        }
    }
}

func fleetKindName(_ kind: String) -> String {
    switch kind {
    case "airline": return tr("Airline", "חברת תעופה")
    case "cargo": return tr("Cargo", "מטען")
    case "company": return tr("Company", "חברה")
    case "private": return tr("Private owner", "בעלים פרטי")
    case "government": return tr("Government", "ממשלתי")
    case "unknown": return tr("Unknown owner", "בעלים לא ידוע")
    default: return kind
    }
}

struct FleetDetail: View {
    let fleet: Fleet
    let live: Live?

    var body: some View {
        NavigationStack {
            List {
                Section(tr("\(fleet.count) aircraft · \(fleetKindName(fleet.kind))",
                           "\(fleet.count) מטוסים · \(fleetKindName(fleet.kind))")) {
                    ForEach(fleet.aircraft) { aircraft in
                        let plane = live?.planes.first { $0.hex == aircraft.hex }
                        LabeledContent {
                            Text(plane.map { altitudeText($0) } ?? "–")
                                .foregroundStyle(plane == nil ? Theme.ink2 : Theme.green)
                        } label: {
                            Text(aircraft.reg ?? aircraft.hex.uppercased()).monospaced()
                            Text([aircraft.type, aircraft.model, aircraft.year.map(String.init),
                                  aircraft.military == true ? tr("military", "צבאי") : nil]
                                .compactMap { $0 }.joined(separator: " · "))
                                .font(.caption)
                        }
                    }
                }
            }
            .ziondataList()
            .navigationTitle(fleet.label)
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

struct FlightRow: View {
    let flight: Flight

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(flight.name).font(.headline).monospaced().foregroundStyle(Theme.gold)
                Text(flight.airline ?? "").font(.caption).foregroundStyle(Theme.ink2)
                Spacer()
                Text(flight.world ? tr("SNAPSHOT", "תמונה") : tr("LIVE", "חי"))
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(flight.world ? Theme.amber : Theme.green)
                Text(flight.onGround ? tr("On ground", "על הקרקע") : tr("\(Int(flight.alt ?? 0).formatted()) ft", "\(Int(flight.alt ?? 0).formatted()) רגל"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            if let from = flight.from, let to = flight.to {
                HStack(spacing: 8) {
                    Text(from).font(.subheadline.weight(.semibold)).monospaced()
                    ProgressView(value: Double(flight.progress ?? 0), total: 100).tint(Theme.gold)
                    Text(to).font(.subheadline.weight(.semibold)).monospaced()
                    if let progress = flight.progress {
                        Text("\(progress)%").font(.caption).monospacedDigit().foregroundStyle(Theme.ink2)
                    }
                }
                .environment(\.layoutDirection, .leftToRight)
                Text("\(flight.fromCity ?? "") – \(flight.toCity ?? "")").font(.caption).foregroundStyle(Theme.ink2)
            } else {
                Text(tr("Route not known", "המסלול לא ידוע")).font(.caption).foregroundStyle(Theme.ink2)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

struct FlightDetail: View {
    let flight: Flight

    var body: some View {
        NavigationStack {
            List {
                FlightRow(flight: flight)
                if let airline = flight.airline { LabeledContent(tr("Airline", "חברה"), value: airline) }
                if let reg = flight.reg { LabeledContent(tr("Registration", "רישום"), value: reg) }
                if let type = flight.type { LabeledContent(tr("Aircraft", "מטוס"), value: type) }
                if let alt = flight.alt, !flight.onGround {
                    LabeledContent(tr("Altitude", "גובה"),
                                   value: tr("\(Int(alt).formatted()) ft", "\(Int(alt).formatted()) רגל"))
                }
                if let gs = flight.gs { LabeledContent(tr("Ground speed", "מהירות"), value: tr("\(Int(gs)) kt", "\(Int(gs)) קשר")) }
                if let track = flight.track { LabeledContent(tr("Heading", "כיוון"), value: "\(Int(track))°") }
                if let progress = flight.progress {
                    LabeledContent(tr("Route progress", "התקדמות במסלול"), value: "\(progress)%")
                }
                LabeledContent(tr("Position", "מיקום"), value: flight.world ? tr("Snapshot, up to 15 min old", "תמונה מלפני עד 15 דקות") : tr("Live", "חי"))
            }
            .ziondataList()
            .navigationTitle(flight.name)
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

// MARK: - Numbers

struct ChartsScreen: View {
    /// Pushed from More: the More stack owns navigation then.
    var embedded = false
    @Environment(Radar.self) private var radar

    var body: some View {
        if embedded { content } else { NavigationStack { content } }
    }

    private var content: some View {
            ResourceView(radar.live, retry: { Task { await radar.loadLive() } }) { live in
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        numbersGrid(live)
                        card(tr("Altitude now", "גובה טיסה כעת")) {
                            Chart(live.altitudeBands) { band in
                                BarMark(x: .value(tr("Aircraft", "מטוסים"), band.count), y: .value(tr("Altitude", "גובה"), bandName(band.label)))
                                    .foregroundStyle(Theme.sky)
                                    .annotation(position: .trailing) { Text("\(band.count)").font(.caption).foregroundStyle(Theme.ink2) }
                            }
                            .frame(height: 220)
                        }
                        card(tr("Altitude by distance from Ben Gurion", "גובה לפי מרחק מנתב״ג")) {
                            Chart(live.planes.filter { $0.alt != nil && $0.distTlv != nil }) { plane in
                                PointMark(x: .value("km", (plane.distTlv ?? 0) * 1.852), y: .value("ft", plane.alt ?? 0))
                                    .foregroundStyle(plane.israeli ? Theme.sky : Theme.grey)
                            }
                            .chartXAxisLabel(tr("km from TLV", "ק״מ מנתב״ג"))
                            .chartYAxisLabel(tr("feet", "רגל"))
                            .frame(height: 220)
                        }
                        if !live.summary.operators.isEmpty {
                            card(tr("Israeli operators flying", "חברות ישראליות באוויר")) {
                                Chart(live.summary.operators) { op in
                                    BarMark(x: .value(tr("Aircraft", "מטוסים"), op.count), y: .value(tr("Operator", "חברה"), op.label))
                                        .foregroundStyle(Theme.gold)
                                }
                                .frame(height: CGFloat(live.summary.operators.count) * 34 + 30)
                            }
                        }
                        if let recent = live.landings?.recent, !recent.isEmpty {
                            card(tr("Low descents at Ben Gurion today", "הנמכות נמוכות בנתב״ג היום")) {
                                VStack(alignment: .leading, spacing: 6) {
                                    ForEach(recent) { landing in
                                        HStack {
                                            Text(Format.clock(Date(timeIntervalSince1970: landing.seenAt)))
                                                .font(.caption).monospacedDigit().foregroundStyle(Theme.ink2)
                                            Text([landing.reg, landing.flight].compactMap { $0 }.joined(separator: " · "))
                                                .font(.subheadline).monospaced()
                                            Spacer()
                                            Text(landing.israeli ? tr("Israeli", "ישראלי") : tr("other airline", "חברה אחרת"))
                                                .font(.caption).foregroundStyle(Theme.ink2)
                                        }
                                    }
                                    Text(tr("Rough count of planes seen low near Ben Gurion, not official landings.",
                                            "ספירה גסה של מטוסים שנצפו נמוך ליד נתב״ג, לא נחיתות רשמיות."))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                        }
                        attribution
                        AsOfBar(asOf: live.asOfDate ?? radar.live.asOf,
                                cached: radar.live.isCached || live.stale == true,
                                live: !radar.paused)
                    }
                    .padding()
                }
                .background(Theme.background)
                .refreshable {
                    async let liveLoad: Void = radar.loadLive()
                    async let world: Void = radar.loadWorld()
                    async let airlines: Void = radar.loadAirlines()
                    _ = await (liveLoad, world, airlines)
                }
            }
            .navigationTitle(tr("Numbers", "נתונים"))
            .task {
                async let world: Void = radar.loadWorld()
                async let airlines: Void = radar.loadAirlines()
                _ = await (world, airlines)
            }
    }

    /// Worldwide vs Israel, with the same definitions as the websites:
    /// worldwide is the OpenSky snapshot; Israeli airlines airborne is
    /// worldwide; in-view counts are within 250 nm of central Israel.
    @ViewBuilder private func numbersGrid(_ live: Live) -> some View {
        let down = live.feed?.isDown == true
        let answer = radar.airlines.value
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                StatTile(radar.worldPlanes.isEmpty ? "–" : Format.number(radar.worldPlanes.count),
                         tr("aircraft worldwide (snapshot)", "מטוסים בעולם (תמונה)"), tint: Theme.gold)
                StatTile(answer.map { Format.number($0.airborneAirlines.count) } ?? "–",
                         tr("Israeli airlines airborne, worldwide", "חברות ישראליות באוויר, בעולם"), tint: Theme.gold)
            }
            HStack {
                StatTile(answer.map { Format.number($0.toTlv.count) } ?? "–",
                         tr("Israeli flights to Ben Gurion", "טיסות ישראליות לנתב״ג"))
                StatTile(answer.map { Format.number($0.fromTlv.count) } ?? "–",
                         tr("Israeli flights from Ben Gurion", "טיסות ישראליות מנתב״ג"))
            }
            HStack {
                StatTile(down ? "–" : Format.number(live.summary.total),
                         tr("aircraft in view (250 nm)", "מטוסים בטווח (250 מייל ימי)"))
                StatTile(down ? "–" : Format.number(live.summary.israeli),
                         tr("Israeli in view", "ישראליים בטווח"), tint: Theme.sky)
            }
            HStack {
                StatTile(down ? "–" : Format.number(live.summary.elAl),
                         tr("El Al in view", "אל על בטווח"), tint: Theme.sky)
                StatTile(down ? "–" : Format.number(live.summary.otherIsraeli),
                         tr("other Israeli in view", "ישראליים אחרים בטווח"))
            }
            HStack {
                StatTile(down ? "–" : Format.number(live.summary.inboundTlv),
                         tr("on approach to Ben Gurion", "בגישה לנתב״ג"), tint: Theme.gold)
                StatTile(down ? "–" : Format.number(live.summary.onGround),
                         tr("on the ground in view", "על הקרקע בטווח"))
            }
            HStack {
                StatTile(Format.number(live.landings?.today.all), tr("low descents seen today", "הנמכות נמוכות היום"))
                StatTile(Format.number(live.landings?.today.israeli), tr("of them Israeli", "מהן ישראליות"), tint: Theme.sky)
            }
            Text(tr("In view = within 250 nm of central Israel, live. Worldwide = OpenSky snapshot, refreshed every 15 minutes, so it is older than the live numbers. Israeli counts a 4X- tail, an Israeli radio address, or an Israeli airline flight code.",
                    "בטווח = בתוך 250 מייל ימי ממרכז ישראל, חי. בעולם = תמונת OpenSky, מתעדכנת כל 15 דקות, אז היא ישנה מהמספרים החיים. ישראלי נספר לפי זנב 4X-, כתובת רדיו ישראלית, או קוד טיסה של חברה ישראלית."))
                .font(.caption).foregroundStyle(Theme.ink2)
            if let answer, !answer.liveAvailable {
                Text(tr("Israeli airline counts are from the snapshot right now, not the live feed.",
                        "ספירות החברות הישראליות הן מהתמונה כרגע, לא מהשידור החי."))
                    .font(.caption).foregroundStyle(Theme.amber)
            }
        }
    }

    private var attribution: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(tr("Sources", "מקורות")).font(.headline)
            Text(tr("Live positions: adsb.lol. Worldwide snapshot (not live, every 15 minutes): OpenSky Network. Aircraft: ADS-B Exchange, airport-data.com. Routes: adsbdb. Times: Israel Airports Authority. Map © OpenStreetMap contributors.",
                    "מיקומים חיים: adsb.lol. תמונה עולמית (לא חי, כל 15 דקות): OpenSky Network. מטוסים: ADS-B Exchange, airport-data.com. מסלולים: adsbdb. זמנים: רשות שדות התעופה. מפה © תורמי OpenStreetMap."))
                .font(.caption).foregroundStyle(Theme.ink2)
            HStack(spacing: 16) {
                Link("adsb.lol", destination: URL(string: "https://adsb.lol")!)
                Link("OpenSky Network", destination: URL(string: "https://opensky-network.org")!)
                Link(tr("All projects", "כל הפרויקטים"), destination: URL(string: "https://ziondata.link/")!)
            }
            .font(.caption.weight(.semibold))
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 14))
    }

    private func card<C: View>(_ title: String, @ViewBuilder _ content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title).font(.headline)
            content()
        }
        .padding()
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 14))
    }

    private func bandName(_ label: String) -> String {
        guard AppLanguage.isHebrew else { return label }
        return ["Ground": "על הקרקע", "Under 5k ft": "עד 5,000 רגל", "5–15k ft": "5–15 אלף", "15–25k ft": "15–25 אלף",
                "25–35k ft": "25–35 אלף", "35k ft+": "מעל 35 אלף"][label] ?? label
    }
}
