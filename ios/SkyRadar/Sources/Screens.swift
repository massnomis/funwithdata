import SwiftUI
import ZiondataKit

func flightItem(_ flight: Flight) -> MapItem {
    MapItem(id: flight.hex, lat: flight.lat, lon: flight.lon, title: flight.name, subtitle: flight.route ?? "",
            symbol: "airplane", color: flight.israeliAirline ? 0xE6C36A : flight.israeli ? 0xEFEFEF : 0x8A8A8A,
            heading: flight.track ?? 0)
}

struct AirlinesMapScreen: View {
    @Environment(Radar.self) private var radar
    @State private var selected: Flight?
    @State private var all = Launch.value("all") == "1"
    @State private var cool = CoolMapToggle.initial

    var body: some View {
        RadarContent(resource: radar.live, retry: radar.loadLive) { live in
            ZStack(alignment: .top) {
                ZiondataMap(items: live.planes.filter { all || $0.israeliAirline }.map(flightItem),
                            // Open on Israel and the east Mediterranean, not all of Europe.
                            initial: .eastMed, cool: cool,
                            onSelect: { id in selected = live.planes.first { $0.hex == id } })
                    .ignoresSafeArea(edges: .top)
                VStack(spacing: 8) {
                    HStack(spacing: 8) {
                        StatTile("\(live.airlines.count)", tr("Israeli airline flights", "טיסות של חברות ישראליות"), tint: Theme.gold)
                        StatTile("\(live.planes.count)", tr("aircraft tracked", "מטוסים במעקב"))
                    }
                    Toggle(tr("All aircraft", "כל המטוסים"), isOn: $all)
                        .toggleStyle(.button).font(.footnote.weight(.semibold))
                        .background(.ultraThinMaterial, in: Capsule())
                    if !live.liveAvailable {
                        Text(tr("Live feed paused. Showing the worldwide snapshot.", "השידור החי מושהה. מוצגת התמונה העולמית."))
                            .font(.footnote).foregroundStyle(Theme.amber)
                    }
                    AsOfBar(asOf: radar.live.asOf, cached: radar.live.isCached)
                }
                .padding(.horizontal)
                VStack { Spacer(); HStack { Spacer(); CoolMapToggle(cool: $cool) } }.padding()
            }
        }
        .sheet(item: $selected) { FlightDetail(flight: $0).presentationDetents([.medium, .large]) }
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

struct FlightsScreen: View {
    @Environment(Radar.self) private var radar

    var body: some View {
        NavigationStack {
            RadarContent(resource: radar.live, retry: radar.loadLive) { live in
                List {
                    if live.airlines.isEmpty {
                        Text(tr("No Israeli airline flights seen right now.", "לא נראות כרגע טיסות של חברות ישראליות.")).foregroundStyle(Theme.ink2)
                    }
                    ForEach(live.airlines) { FlightRow(flight: $0) }
                }
                .ziondataList()
                .refreshable { await radar.loadLive() }
                .safeAreaInset(edge: .bottom) { AsOfBar(asOf: radar.live.asOf, cached: radar.live.isCached) }
            }
            .navigationTitle(tr("Israeli airlines", "חברות ישראליות"))
        }
    }
}

struct WorldScreen: View {
    @Environment(Radar.self) private var radar
    @State private var area = MapArea(lat: 40, lon: 20, latSpan: 50, lonSpan: 60)

    var body: some View {
        RadarContent(resource: radar.world, retry: radar.loadWorld) { snapshot in
            let ours = Set((radar.live.value?.airlines ?? []).map(\.hex))
            ZStack(alignment: .top) {
                ZiondataMap(items: WorldSnapshot.thin(radar.worldPlanes, to: area, limit: 500).map {
                    MapItem(id: $0.id, lat: $0.lat, lon: $0.lon, title: $0.flight.isEmpty ? $0.id.uppercased() : $0.flight,
                            subtitle: $0.country, symbol: "airplane", color: ours.contains($0.id) ? 0xE6C36A : 0x9A9A9A,
                            heading: $0.track ?? 0)
                }, initial: MapArea(lat: 40, lon: 20, latSpan: 50, lonSpan: 60), onRegion: { area = $0 })
                .ignoresSafeArea(edges: .top)
                AsOfBar(asOf: Format.date(snapshot.fetchedAt) ?? radar.world.asOf, cached: radar.world.isCached,
                        note: tr("\(radar.worldPlanes.count) aircraft worldwide", "\(radar.worldPlanes.count) מטוסים בעולם"))
            }
        }
        .task { await radar.loadWorld() }
    }
}

struct BoardScreen: View {
    @Environment(Radar.self) private var radar
    @State private var direction = Launch.value("board") ?? "arrival"

    var body: some View {
        NavigationStack {
            RadarContent(resource: radar.board, retry: radar.loadBoard) { board in
                List {
                    Picker("", selection: $direction) {
                        Text(tr("Arrivals", "נחיתות")).tag("arrival")
                        Text(tr("Departures", "המראות")).tag("departure")
                    }
                    .pickerStyle(.segmented)
                    if !board.available {
                        Text(tr("The airport table is unavailable right now.", "טבלת הטיסות לא זמינה כרגע.")).foregroundStyle(Theme.amber)
                    }
                    ForEach(board.flights.filter { $0.direction == direction }) { row in
                        HStack(spacing: 12) {
                            VStack(alignment: .leading) {
                                Text(row.scheduled).font(.headline).monospacedDigit()
                                if let expected = row.expected, expected != row.scheduled {
                                    Text(expected).font(.caption).monospacedDigit().foregroundStyle((row.delayMin ?? 0) >= 15 ? Theme.red : Theme.green)
                                }
                            }
                            .frame(width: 52, alignment: .leading)
                            VStack(alignment: .leading) {
                                Text("\(row.city) (\(row.code))").font(.subheadline).lineLimit(1)
                                Text("\(row.flight) · " + tr("Terminal \(row.terminal)", "טרמינל \(row.terminal)")).font(.caption).foregroundStyle(Theme.ink2)
                            }
                            Spacer()
                            Text(row.status).font(.caption.weight(.semibold)).multilineTextAlignment(.trailing)
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
                .ziondataList()
                .refreshable { await radar.loadBoard() }
                .safeAreaInset(edge: .bottom) { AsOfBar(asOf: radar.board.asOf, cached: radar.board.isCached) }
            }
            .navigationTitle(tr("Ben Gurion", "נתב״ג"))
        }
        .task { await radar.loadBoard() }
    }
}
