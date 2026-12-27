import Charts
import SwiftUI
import ZiondataKit

// MARK: - Ben Gurion: inbound now + the board

enum BoardKind: String, CaseIterable {
    case arrivals, departures
}

struct AirportScreen: View {
    @Environment(Radar.self) private var radar
    @State private var kind = BoardKind(rawValue: Launch.value("board") ?? "") ?? .arrivals

    var body: some View {
        NavigationStack {
            List {
                Section(tr("Inbound now", "בדרך עכשיו")) {
                    if let live = radar.live.value {
                        if live.inbound.isEmpty {
                            Text(tr("Nothing inbound in range.", "אין כרגע מטוסים בדרך בטווח.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(live.inbound) { PlaneRow(plane: $0) }
                    } else {
                        Text(radar.live.error ?? tr("Loading live planes…", "טוען מטוסים חיים…"))
                            .foregroundStyle(Theme.ink2)
                    }
                }
                Section {
                    Picker("", selection: $kind) {
                        Text(tr("Arrivals", "נחיתות")).tag(BoardKind.arrivals)
                        Text(tr("Departures", "המראות")).tag(BoardKind.departures)
                    }
                    .pickerStyle(.segmented)
                    boardRows
                } header: {
                    Text(tr("On-time board", "לוח זמנים"))
                } footer: {
                    if radar.board.value?.available == true {
                        AsOfBar(asOf: radar.board.asOf, cached: radar.board.isCached)
                    }
                }
            }
            .ziondataList()
            .refreshable {
                async let live: Void = radar.loadLive()
                async let board: Void = radar.loadBoard()
                _ = await (live, board)
            }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: radar.live.asOf, cached: radar.live.isCached) }
            .navigationTitle(tr("Ben Gurion", "נתב״ג"))
            .task { await radar.loadBoard() }
        }
    }

    /// The flights board (city, code, operator) when it answers; otherwise
    /// the schedule already inside the planes live answer. Never blank
    /// just because one service is slow.
    @ViewBuilder private var boardRows: some View {
        let direction = kind == .arrivals ? "arrival" : "departure"
        if radar.board.value?.available == true {
            let flights = (radar.board.value?.flights ?? []).filter { $0.direction == direction }
            if flights.isEmpty {
                Text(tr("No flights listed right now.", "אין טיסות ברשימה כרגע.")).foregroundStyle(Theme.ink2)
            }
            ForEach(flights) { BoardFlightRow(row: $0) }
        } else {
            let legs = (radar.live.value?.schedule?.board ?? []).filter { $0.isArrival == (kind == .arrivals) }
            if legs.isEmpty {
                Text(tr("No flights listed right now.", "אין טיסות ברשימה כרגע.")).foregroundStyle(Theme.ink2)
            }
            ForEach(legs) { LegRow(leg: $0) }
        }
    }
}

struct BoardFlightRow: View {
    let row: BoardFlight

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
                Text("\(row.flight) · \(row.operatorName) · " + tr("Terminal \(row.terminal)", "טרמינל \(row.terminal)"))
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
                Text(leg.other ?? "").font(.subheadline).lineLimit(1)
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

struct AirlinesScreen: View {
    @Environment(Radar.self) private var radar
    @State private var selected: Flight?

    var body: some View {
        NavigationStack {
            let live = radar.live.value
            let flying = Set((live?.israeliPlanes ?? []).map(\.hex))
            List {
                Section {
                    airlineRows
                } header: {
                    Text(tr("Israeli airline flights", "טיסות של חברות ישראליות"))
                } footer: {
                    if radar.airlines.value != nil {
                        AsOfBar(asOf: radar.airlines.asOf, cached: radar.airlines.isCached)
                    }
                }
                Section(tr("Israeli aircraft in the sky: \(live?.israeliPlanes.count ?? 0)",
                           "מטוסים ישראליים בשמיים: \(live?.israeliPlanes.count ?? 0)")) {
                    if let live {
                        if live.israeliPlanes.isEmpty {
                            Text(tr("None in range right now.", "אין כרגע בטווח.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(live.israeliPlanes.sorted { $0.name < $1.name }) { PlaneRow(plane: $0) }
                    } else {
                        Text(radar.live.error ?? tr("Loading live planes…", "טוען מטוסים חיים…"))
                            .foregroundStyle(Theme.ink2)
                    }
                }
                Section(tr("Fleets", "ציים")) {
                    let fleets = radar.fleets.value?.fleets ?? []
                    if let value = radar.fleets.value, value.unknownShare >= 0.5, !fleets.isEmpty {
                        Text(tr("Owners are mostly missing on the server, so this is a register of tail numbers, not a ranking of fleets yet.",
                                "רוב הבעלים חסרים בשרת, אז זה מרשם מספרי זנב, לא דירוג ציים עדיין."))
                            .font(.footnote).foregroundStyle(Theme.amber)
                    }
                    if fleets.isEmpty {
                        Text(radar.fleets.error ?? tr("The fleet register is not loaded on the server right now.",
                                                      "מרשם הציים לא טעון כרגע בשרת."))
                            .foregroundStyle(Theme.ink2)
                    }
                    ForEach(fleets) { fleet in
                        LabeledContent {
                            VStack(alignment: .trailing) {
                                Text("\(fleet.count)").monospacedDigit()
                                let up = fleet.hexes.filter(flying.contains).count
                                if up > 0 { Text(tr("\(up) flying", "\(up) באוויר")).font(.caption).foregroundStyle(Theme.green) }
                            }
                        } label: {
                            Text(fleet.label)
                            Text(fleet.types.prefix(3).joined(separator: ", ")).font(.caption)
                        }
                    }
                }
            }
            .ziondataList()
            .refreshable {
                async let live: Void = radar.loadLive()
                async let airlines: Void = radar.loadAirlines()
                async let fleets: Void = radar.loadFleets()
                _ = await (live, airlines, fleets)
            }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: radar.live.asOf, cached: radar.live.isCached) }
            .navigationTitle(tr("Airlines", "חברות"))
            .sheet(item: $selected) { FlightDetail(flight: $0).presentationDetents([.medium, .large]) }
            .task {
                async let airlines: Void = radar.loadAirlines()
                async let fleets: Void = radar.loadFleets()
                _ = await (airlines, fleets)
            }
        }
    }

    @ViewBuilder private var airlineRows: some View {
        if let answer = radar.airlines.value {
            if !answer.liveAvailable {
                Text(tr("Live feed paused. Showing the worldwide snapshot.",
                        "השידור החי מושהה. מוצגת התמונה העולמית."))
                    .font(.footnote).foregroundStyle(Theme.amber)
            }
            if answer.airlines.isEmpty {
                Text(tr("No Israeli airline flights seen right now.",
                        "לא נראות כרגע טיסות של חברות ישראליות.")).foregroundStyle(Theme.ink2)
            }
            ForEach(answer.airlines) { flight in
                Button { selected = flight } label: { FlightRow(flight: flight) }
                    .buttonStyle(.plain)
            }
        } else if radar.airlines.error != nil {
            Text(tr("Airline flight progress is unavailable right now.",
                    "התקדמות טיסות החברות לא זמינה כרגע.")).foregroundStyle(Theme.ink2)
        } else {
            HStack { ProgressView(); Text(tr("Loading airline flights…", "טוען טיסות חברות…")).foregroundStyle(Theme.ink2) }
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
                Text(flight.onGround ? tr("On ground", "על הקרקע") : tr("\(Int(flight.alt ?? 0).formatted()) ft", "\(Int(flight.alt ?? 0).formatted()) רגל"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            if let from = flight.from, let to = flight.to {
                HStack(spacing: 8) {
                    Text(from).font(.subheadline.weight(.semibold)).monospaced()
                    ProgressView(value: Double(flight.progress ?? 0), total: 100).tint(Theme.gold)
                    Text(to).font(.subheadline.weight(.semibold)).monospaced()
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
        List {
            FlightRow(flight: flight)
            if let reg = flight.reg { LabeledContent(tr("Registration", "רישום"), value: reg) }
            if let type = flight.type { LabeledContent(tr("Aircraft", "מטוס"), value: type) }
            if let gs = flight.gs { LabeledContent(tr("Ground speed", "מהירות"), value: tr("\(Int(gs)) kt", "\(Int(gs)) קשר")) }
            LabeledContent(tr("Position", "מיקום"), value: flight.world ? tr("Snapshot, up to 15 min old", "תמונה מלפני עד 15 דקות") : tr("Live", "חי"))
        }
        .ziondataList()
    }
}

// MARK: - Numbers

struct ChartsScreen: View {
    @Environment(Radar.self) private var radar

    var body: some View {
        NavigationStack {
            ResourceView(radar.live, retry: { Task { await radar.loadLive() } }) { live in
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        HStack {
                            StatTile(Format.number(live.landings?.today.all), tr("landings seen today", "נחיתות שנצפו היום"))
                            StatTile(Format.number(live.landings?.today.israeli), tr("of them Israeli", "מהן ישראליות"), tint: Theme.sky)
                        }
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
                        AsOfBar(asOf: radar.live.asOf, cached: radar.live.isCached || live.stale == true)
                    }
                    .padding()
                }
                .background(Theme.background)
            }
            .navigationTitle(tr("Numbers", "נתונים"))
        }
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
