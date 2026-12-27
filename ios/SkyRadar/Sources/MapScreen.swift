import SwiftUI
import ZiondataKit

/// The one sky map: live planes over Israel and the east Mediterranean.
/// Israeli aircraft are blue, everyone else grey, emergencies red.
/// World adds the worldwide snapshot, thinned to stay readable.
struct MapScreen: View {
    @Environment(Radar.self) private var radar
    @State private var selected: Plane?
    @State private var showWorld = Launch.value("world") == "1"
    @State private var onlyIsraeli = Launch.value("israeli") == "1"
    @State private var area = MapArea.eastMed
    @State private var cool = CoolMapToggle.initial
    @State private var trails: [String: [[Double]]] = [:]
    @State private var followHex: String?
    @State private var focus: MapArea?

    private var items: [MapItem] {
        let live = radar.live.value?.planes ?? []
        var items = live.filter { !onlyIsraeli || $0.israeli }.map { plane in
            MapItem(id: plane.hex, lat: plane.lat, lon: plane.lon, title: plane.name,
                    subtitle: plane.route?.short ?? (plane.type ?? ""), symbol: "airplane",
                    color: plane.emergency == true ? 0xFF6469 : plane.israeli ? 0x6EA8FF : 0xB8B8B8,
                    heading: plane.track ?? 0)
        }
        if showWorld && !onlyIsraeli {
            let known = Set(live.map(\.hex))
            let ours = Set((radar.airlines.value?.airlines ?? []).map(\.hex))
            items += WorldSnapshot.thin(radar.worldPlanes.filter { !known.contains($0.id) }, to: area, limit: 350).map {
                MapItem(id: "w" + $0.id, lat: $0.lat, lon: $0.lon, title: $0.flight.isEmpty ? $0.id.uppercased() : $0.flight,
                        subtitle: $0.country, symbol: "airplane",
                        color: ours.contains($0.id) ? 0xE6C36A : 0x5A5A5A, heading: $0.track ?? 0)
            }
        }
        return items
    }

    /// Short trails for Israeli planes (and the followed one), the 40 nm
    /// Ben Gurion counting zone as a gold ring, and a dashed line to
    /// Ben Gurion for a followed plane coming in or climbing out.
    /// Zones are this site's counting radii, not official airspace.
    private var lines: [MapLine] {
        var out: [MapLine] = [MapLine(id: "tlv-zone-40", path: Self.ring(nm: 40), color: 0xE6C36A),
                              MapLine(id: "tlv-zone-6", path: Self.ring(nm: 6), color: 0xE6C36A)]
        let live = radar.live.value?.planes ?? []
        for plane in live where (plane.israeli || plane.hex == followHex) && plane.onGround != true {
            if let trail = trails[plane.hex], trail.count > 1 {
                out.append(MapLine(id: "trail-" + plane.hex, path: trail,
                                   color: plane.hex == followHex ? 0xE6C36A : 0x6EA8FF))
            }
        }
        if let hex = followHex, let plane = live.first(where: { $0.hex == hex }),
           plane.phase == "Inbound TLV" || plane.phase == "Leaving TLV" {
            out.append(MapLine(id: "approach", path: [[plane.lon, plane.lat], [34.8867, 32.0114]], color: 0xE6C36A))
        }
        return out
    }

    private static func ring(nm: Double) -> [[Double]] {
        let lat0 = 32.0114, lon0 = 34.8867
        let dLat = nm / 60, dLon = nm / (60 * cos(lat0 * .pi / 180))
        return (0...48).map { i in
            let a = Double(i) / 48 * 2 * .pi
            return [lon0 + dLon * sin(a), lat0 + dLat * cos(a)]
        }
    }

    private var followed: Plane? {
        guard let followHex else { return nil }
        return radar.live.value?.planes.first { $0.hex == followHex }
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: items, lines: lines,
                        initial: showWorld ? MapArea(lat: 38, lon: 25, latSpan: 40, lonSpan: 40) : .eastMed,
                        focus: focus,
                        cool: cool, onSelect: { id in selected = radar.live.value?.planes.first { $0.hex == id } },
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
                Text(tr("Blue: Israeli · Gold ring: 40 nm Ben Gurion zone · Grey: everyone else · Red: emergency",
                        "כחול: ישראלי · טבעת זהב: אזור 40 מייל ימי מנתב״ג · אפור: כל השאר · אדום: חירום"))
                    .font(.caption2).foregroundStyle(Theme.ink2)
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.ultraThinMaterial, in: Capsule())
            }
            .padding(.horizontal)
            VStack {
                Spacer()
                if let plane = followed {
                    HStack(spacing: 10) {
                        Text(tr("Following \(plane.name)", "עוקב אחרי \(plane.name)")
                             + (plane.etaMin.map { tr(" · about \($0) min to land", " · כ־\($0) דק׳ לנחיתה") } ?? ""))
                            .font(.footnote.weight(.semibold))
                        Button(tr("Stop", "עצור")) { followHex = nil }
                            .font(.footnote.weight(.bold))
                    }
                    .padding(.horizontal, 14).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                }
                HStack { Spacer(); CoolMapToggle(cool: $cool) }
            }.padding()
        }
        .sheet(item: $selected) { plane in
            PlaneDetail(plane: plane, onFollow: {
                followHex = plane.hex
                selected = nil
                focus = MapArea(lat: plane.lat, lon: plane.lon,
                                latSpan: min(area.latSpan, 1.2), lonSpan: min(area.lonSpan, 1.2))
            }).presentationDetents([.medium, .large])
        }
        .task(id: showWorld) {
            if showWorld {
                async let world: Void = radar.loadWorld()
                async let airlines: Void = radar.loadAirlines()
                _ = await (world, airlines)
            }
        }
        .onChange(of: radar.live.asOf) {
            if selected == nil, let hex = Launch.value("plane") {
                selected = radar.live.value?.planes.first { $0.hex == hex || hex == "any" && $0.israeli }
            }
            updateTrailsAndFollow()
        }
    }

    private var worldAge: String {
        guard let at = radar.world.value?.fetchedAt,
              let date = ISO8601DateFormatter().date(from: at) else { return "" }
        let minutes = max(0, Int(Date().timeIntervalSince(date) / 60))
        return tr(" · \(minutes) min old", " · לפני \(minutes) דק׳")
    }

    private func updateTrailsAndFollow() {
        let live = radar.live.value?.planes ?? []
        var next: [String: [[Double]]] = [:]
        for plane in live where plane.onGround != true {
            var trail = trails[plane.hex] ?? []
            let point = [plane.lon, plane.lat]
            if let last = trail.last, abs(last[0] - point[0]) < 0.0005, abs(last[1] - point[1]) < 0.0005 {
                next[plane.hex] = trail
            } else {
                trail.append(point)
                next[plane.hex] = Array(trail.suffix(12))
            }
        }
        trails = next
        if let hex = followHex {
            if let plane = live.first(where: { $0.hex == hex }) {
                focus = MapArea(lat: plane.lat, lon: plane.lon,
                                latSpan: min(area.latSpan, 1.2), lonSpan: min(area.lonSpan, 1.2))
            } else {
                followHex = nil  // left the live area; stop rather than chase a stale point
            }
        }
    }

    @ViewBuilder private var header: some View {
        if let live = radar.live.value {
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    StatTile(Format.number(live.summary.total), tr("in the air", "באוויר"))
                    StatTile(Format.number(live.summary.israeli), tr("Israeli", "ישראלים"), tint: Theme.sky)
                    StatTile(Format.number(live.inbound.count), tr("heading to TLV", "בדרך לנתב״ג"), tint: Theme.gold)
                }
                AsOfBar(asOf: radar.live.asOf, cached: radar.live.isCached || live.stale == true,
                        note: showWorld && !onlyIsraeli
                            ? (radar.world.error.map { _ in tr("World snapshot unavailable", "התמונה העולמית לא זמינה") }
                               ?? tr("\(radar.worldPlanes.count) aircraft worldwide · snapshot, not live\(worldAge)",
                                     "\(radar.worldPlanes.count) מטוסים בעולם · תמונה, לא חי\(worldAge)"))
                            : nil)
            }
        } else if let error = radar.live.error {
            EmptyState(tr("No live picture", "אין תמונה חיה"), symbol: "airplane.circle", message: error) {
                Task { await radar.loadLive() }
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
    var onFollow: (() -> Void)?

    var body: some View {
        NavigationStack {
            List {
                if let onFollow {
                    Section {
                        Button {
                            onFollow()
                        } label: {
                            Label(tr("Follow this plane", "עקוב אחרי המטוס"), systemImage: "location.viewfinder")
                        }
                    }
                }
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
