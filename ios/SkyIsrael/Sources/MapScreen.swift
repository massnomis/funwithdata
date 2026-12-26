import SwiftUI
import ZiondataKit

struct MapScreen: View {
    @Environment(Sky.self) private var sky
    @State private var selected: Plane?
    @State private var showWorld = Launch.value("world") == "1"
    @State private var onlyIsraeli = false
    @State private var area = MapArea.eastMed
    @State private var cool = CoolMapToggle.initial

    private var items: [MapItem] {
        let live = sky.live.value?.planes ?? []
        var items = live.filter { !onlyIsraeli || $0.israeli }.map { plane in
            MapItem(id: plane.hex, lat: plane.lat, lon: plane.lon, title: plane.name,
                    subtitle: plane.route?.short ?? (plane.type ?? ""), symbol: "airplane",
                    color: plane.emergency == true ? 0xFF6469 : plane.israeli ? 0x6EA8FF : 0xB8B8B8,
                    heading: plane.track ?? 0)
        }
        if showWorld && !onlyIsraeli {
            let known = Set(live.map(\.hex))
            items += WorldSnapshot.thin(sky.worldPlanes.filter { !known.contains($0.id) }, to: area, limit: 350).map {
                MapItem(id: "w" + $0.id, lat: $0.lat, lon: $0.lon, title: $0.flight.isEmpty ? $0.id.uppercased() : $0.flight,
                        subtitle: $0.country, symbol: "airplane", color: 0x5A5A5A, heading: $0.track ?? 0)
            }
        }
        return items
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: items, initial: showWorld ? MapArea(lat: 38, lon: 25, latSpan: 40, lonSpan: 40) : .eastMed,
                        cool: cool, onSelect: { id in selected = sky.live.value?.planes.first { $0.hex == id } },
                        onRegion: { area = $0 })
                .ignoresSafeArea(edges: .top)
            VStack(spacing: 8) {
                header
                HStack {
                    Toggle(tr("Israeli only", "ישראלים בלבד"), isOn: $onlyIsraeli)
                    Toggle(tr("World", "עולם"), isOn: $showWorld)
                }
                .toggleStyle(.button)
                .font(.footnote.weight(.semibold))
                .background(.ultraThinMaterial, in: Capsule())
            }
            .padding(.horizontal)
            VStack { Spacer(); HStack { Spacer(); CoolMapToggle(cool: $cool) } }.padding()
        }
        .sheet(item: $selected) { PlaneDetail(plane: $0).presentationDetents([.medium, .large]) }
        .task(id: showWorld) { if showWorld { await sky.loadWorld() } }
        .onChange(of: sky.live.asOf) {
            if selected == nil, let hex = Launch.value("plane") {
                selected = sky.live.value?.planes.first { $0.hex == hex || hex == "any" && $0.israeli }
            }
        }
    }

    @ViewBuilder private var header: some View {
        if let live = sky.live.value {
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    StatTile(Format.number(live.summary.total), tr("in the air", "באוויר"))
                    StatTile(Format.number(live.summary.israeli), tr("Israeli", "ישראלים"), tint: Theme.sky)
                    StatTile(Format.number(live.inbound.count), tr("heading to TLV", "בדרך לנתב״ג"), tint: Theme.gold)
                }
                AsOfBar(asOf: sky.live.asOf, cached: sky.live.isCached || live.stale == true)
            }
        } else if let error = sky.live.error {
            EmptyState(tr("No live picture", "אין תמונה חיה"), symbol: "airplane.circle", message: error) {
                Task { await sky.loadLive() }
            }
            .background(Theme.surface, in: RoundedRectangle(cornerRadius: 16))
            .frame(maxHeight: 280)
        } else {
            ProgressView().padding().background(.ultraThinMaterial, in: Circle())
        }
    }
}

struct PlaneRow: View {
    let plane: Plane

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: "airplane")
                .rotationEffect(.degrees((plane.track ?? 90) - 90))
                .environment(\.layoutDirection, .leftToRight)
                .foregroundStyle(plane.israeli ? Theme.sky : Theme.ink2)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(plane.name).font(.headline).monospaced()
                Text([plane.route?.short, plane.operatorName ?? plane.route?.airline].compactMap { $0 }.joined(separator: " · "))
                    .font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                if let eta = plane.etaMin { Text(tr("\(eta) min", "\(eta) דק׳")).font(.headline).foregroundStyle(Theme.gold) }
                Text(altitudeText(plane)).font(.caption).foregroundStyle(Theme.ink2)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

func altitudeText(_ plane: Plane) -> String {
    if plane.onGround == true { return tr("On ground", "על הקרקע") }
    guard let alt = plane.alt else { return "–" }
    return tr("\(Int(alt).formatted()) ft", "\(Int(alt).formatted()) רגל")
}

struct PlaneDetail: View {
    let plane: Plane

    var body: some View {
        NavigationStack {
            List {
                if let route = plane.route {
                    Section {
                        HStack {
                            airport(route.from, route.fromCity)
                            Spacer()
                            Image(systemName: "arrow.forward").foregroundStyle(Theme.sky)
                            Spacer()
                            airport(route.to, route.toCity)
                        }
                    }
                }
                Section {
                    row(tr("Airline", "חברה"), plane.operatorName ?? plane.route?.airline)
                    row(tr("Owner", "בעלים"), plane.owner)
                    row(tr("Aircraft", "מטוס"), plane.model ?? plane.type)
                    row(tr("Registration", "רישום"), plane.reg)
                    row(tr("Altitude", "גובה"), altitudeText(plane))
                    row(tr("Ground speed", "מהירות"), plane.gs.map { tr("\(Int($0)) kt", "\(Int($0)) קשר") })
                    row(tr("From Ben Gurion", "מנתב״ג"), plane.distTlv.map { tr("\(Int($0 * 1.852)) km", "\(Int($0 * 1.852)) ק״מ") })
                    row(tr("Squawk", "קוד משדר"), plane.squawk)
                    row(tr("Why Israeli", "למה ישראלי"), plane.israeliWhy)
                }
            }
            .ziondataList()
            .navigationTitle(plane.name)
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    private func airport(_ code: String?, _ city: String?) -> some View {
        VStack {
            Text(code ?? "???").font(.largeTitle.weight(.bold)).monospaced()
            Text(city ?? "").font(.caption).foregroundStyle(Theme.ink2).multilineTextAlignment(.center)
        }
    }

    @ViewBuilder private func row(_ name: String, _ value: String?) -> some View {
        if let value, !value.isEmpty { LabeledContent(name, value: value) }
    }
}
