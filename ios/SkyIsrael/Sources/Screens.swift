import Charts
import SwiftUI
import ZiondataKit

enum BoardKind: String, CaseIterable {
    case arrivals, departures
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

struct AirportScreen: View {
    @Environment(Sky.self) private var sky
    @State private var kind = BoardKind(rawValue: Launch.value("board") ?? "") ?? .arrivals

    var body: some View {
        NavigationStack {
            ResourceView(sky.live, retry: { Task { await sky.loadLive() } }) { live in
                List {
                    Section(tr("Inbound now", "בדרך עכשיו")) {
                        if live.inbound.isEmpty {
                            Text(tr("Nothing inbound in range.", "אין כרגע מטוסים בדרך בטווח.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(live.inbound) { PlaneRow(plane: $0) }
                    }
                    let legs = (live.schedule?.board ?? []).filter { $0.isArrival == (kind == .arrivals) }
                    Section(tr("On-time board", "לוח זמנים")) {
                        Picker("", selection: $kind) {
                            Text(tr("Arrivals", "נחיתות")).tag(BoardKind.arrivals)
                            Text(tr("Departures", "המראות")).tag(BoardKind.departures)
                        }
                        .pickerStyle(.segmented)
                        if legs.isEmpty {
                            Text(tr("No flights listed right now.", "אין טיסות ברשימה כרגע.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(legs) { LegRow(leg: $0) }
                    }
                }
                .ziondataList()
                .refreshable { await sky.loadLive() }
                .safeAreaInset(edge: .bottom) { AsOfBar(asOf: sky.live.asOf, cached: sky.live.isCached) }
            }
            .navigationTitle(tr("Ben Gurion", "נתב״ג"))
        }
    }
}

struct FleetScreen: View {
    @Environment(Sky.self) private var sky

    var body: some View {
        NavigationStack {
            ResourceView(sky.live, retry: { Task { await sky.loadLive() } }) { live in
                let flying = Set(live.israeliPlanes.map(\.hex))
                List {
                    Section(tr("Israeli aircraft in the sky: \(live.israeliPlanes.count)", "מטוסים ישראליים בשמיים: \(live.israeliPlanes.count)")) {
                        if live.israeliPlanes.isEmpty {
                            Text(tr("None in range right now.", "אין כרגע בטווח.")).foregroundStyle(Theme.ink2)
                        }
                        ForEach(live.israeliPlanes.sorted { $0.name < $1.name }) { PlaneRow(plane: $0) }
                    }
                    Section(tr("Fleets", "ציים")) {
                        let fleets = sky.fleets.value?.fleets ?? []
                        if fleets.isEmpty {
                            Text(sky.fleets.error ?? tr("The fleet register is not loaded on the server right now.",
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
            }
            .navigationTitle(tr("Our fleet", "הצי שלנו"))
            .task { await sky.loadFleets() }
        }
    }
}

struct ChartsScreen: View {
    @Environment(Sky.self) private var sky

    var body: some View {
        NavigationStack {
            ResourceView(sky.live, retry: { Task { await sky.loadLive() } }) { live in
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        HStack {
                            StatTile(Format.number(live.landings?.today.all), tr("landings seen today", "נחיתות שנצפו היום"))
                            StatTile(Format.number(live.landings?.today.israeli), tr("of them Israeli", "מהן ישראליות"), tint: Theme.sky)
                        }
                        card(tr("Altitude now", "גובה טיסה כעת")) {
                            Chart(live.summary.bands) { band in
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
                        AsOfBar(asOf: sky.live.asOf, cached: sky.live.isCached)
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
