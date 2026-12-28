import SwiftUI
import ZiondataKit

/// The one sky map: live planes over Israel and the east Mediterranean.
/// Colours match the websites: El Al blue, other Israeli white, foreign
/// grey, emergency red, Israeli airlines in the world snapshot gold.
/// World adds the worldwide snapshot, thinned to stay readable.
struct MapScreen: View {
    @Environment(Radar.self) private var radar
    @State private var selected: Plane?
    @State private var selectedWorld: WorldPlane?
    @State private var showSearch = false
    @State private var showWorld = Launch.value("world") == "1"
    @State private var onlyIsraeli = Launch.value("israeli") == "1"
    @State private var area = MapArea.eastMed
    @AppStorage("coolMap") private var cool = CoolMapToggle.initial
    @State private var trails: [String: [[Double]]] = [:]
    @State private var focus: MapArea?

    private var items: [MapItem] {
        let live = radar.live.value?.planes ?? []
        var items = live.filter { !onlyIsraeli || $0.israeli }.map { plane in
            MapItem(id: plane.hex, lat: plane.lat, lon: plane.lon, title: plane.name,
                    subtitle: plane.route?.short ?? (plane.type ?? ""), symbol: "airplane",
                    color: plane.emergency == true ? 0xFF6469
                        : plane.isElAl ? 0x3D7DFF : plane.israeli ? 0xF4F6FB : 0x8A94A6,
                    heading: plane.track ?? 0)
        }
        // The airports the websites pin, so the rings have a centre you
        // can see and tap.
        items += [
            MapItem(id: "airport:TLV", lat: 32.0114, lon: 34.8867, title: "Ben Gurion Airport",
                    subtitle: "TLV / LLBG", symbol: "airplane.arrival", color: 0xE6C36A, label: "TLV"),
            MapItem(id: "airport:ETM", lat: 29.7237, lon: 35.0114, title: "Ramon Airport",
                    subtitle: "ETM / LLER", symbol: "airplane.arrival", color: 0xE6C36A, label: "ETM"),
            MapItem(id: "airport:HFA", lat: 32.8094, lon: 35.0431, title: "Haifa Airport",
                    subtitle: "HFA / LLHA", symbol: "airplane.arrival", color: 0xE6C36A, label: "HFA"),
        ]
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
    /// and 6 nm Ben Gurion counting zones as gold rings, the 250 nm edge
    /// of the live area, and a line to Ben Gurion for a followed plane
    /// coming in or climbing out. Zones are this site's counting radii,
    /// not official airspace.
    private var lines: [MapLine] {
        var out: [MapLine] = [
            MapLine(id: "tlv-zone-40", path: Self.ring(nm: 40, lat: 32.0114, lon: 34.8867), color: 0xE6C36A),
            MapLine(id: "tlv-zone-6", path: Self.ring(nm: 6, lat: 32.0114, lon: 34.8867), color: 0xE6C36A),
            MapLine(id: "live-edge-250", path: Self.ring(nm: 250, lat: 31.6, lon: 34.9), color: 0x8A94A6),
        ]
        let live = radar.live.value?.planes ?? []
        for plane in live where (plane.israeli || plane.hex == radar.followHex) && plane.onGround != true {
            if let trail = trails[plane.hex], trail.count > 1 {
                out.append(MapLine(id: "trail-" + plane.hex, path: trail,
                                   color: plane.hex == radar.followHex ? 0xE6C36A : 0x6EA8FF))
            }
        }
        if let hex = radar.followHex, let plane = live.first(where: { $0.hex == hex }),
           plane.phase == "Inbound TLV" || plane.phase == "Leaving TLV" {
            out.append(MapLine(id: "approach", path: [[plane.lon, plane.lat], [34.8867, 32.0114]], color: 0xE6C36A))
        }
        return out
    }

    private static func ring(nm: Double, lat lat0: Double, lon lon0: Double) -> [[Double]] {
        let dLat = nm / 60, dLon = nm / (60 * cos(lat0 * .pi / 180))
        return (0...64).map { i in
            let a = Double(i) / 64 * 2 * .pi
            return [lon0 + dLon * sin(a), lat0 + dLat * cos(a)]
        }
    }

    private var followed: Plane? {
        guard let hex = radar.followHex else { return nil }
        return radar.live.value?.planes.first { $0.hex == hex }
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: items, lines: lines,
                        initial: showWorld ? MapArea(lat: 38, lon: 25, latSpan: 40, lonSpan: 40) : .eastMed,
                        focus: focus,
                        cool: cool, onSelect: { id in
                            if id.hasPrefix("w") {
                                selectedWorld = radar.worldPlanes.first { $0.id == String(id.dropFirst()) }
                            } else if !id.hasPrefix("airport:") {
                                selected = radar.live.value?.planes.first { $0.hex == id }
                            }
                        },
                        onRegion: { area = $0 })
                .ignoresSafeArea(edges: .top)
            VStack(spacing: 8) {
                header
                HStack(spacing: 8) {
                    Toggle(tr("Israeli only", "ישראלים בלבד"), isOn: $onlyIsraeli)
                    Toggle(tr("World", "עולם"), isOn: $showWorld)
                    Button {
                        showSearch = true
                    } label: {
                        Label(tr("Find", "חיפוש"), systemImage: "magnifyingglass")
                    }
                    .accessibilityLabel(tr("Find a plane", "מצא מטוס"))
                    Button {
                        radar.paused.toggle()
                        if !radar.paused { Task { await radar.loadLive() } }
                    } label: {
                        Label(radar.paused ? tr("Resume", "המשך") : tr("Pause", "השהה"),
                              systemImage: radar.paused ? "play.fill" : "pause.fill")
                    }
                    .accessibilityLabel(radar.paused ? tr("Resume updates", "חדש עדכונים")
                                                     : tr("Pause updates", "השהה עדכונים"))
                }
                .toggleStyle(.button)
                .buttonStyle(.bordered)
                .font(.footnote.weight(.semibold))
                .background(.ultraThinMaterial, in: Capsule())
                if radar.paused {
                    Text(tr("Paused — showing the last update", "מושהה — מוצג העדכון האחרון"))
                        .font(.caption.weight(.semibold)).foregroundStyle(Theme.amber)
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                Text(tr("Blue: El Al (אל על) · White: Israeli (ישראלי) · Grey: foreign (זר) · Gold: Israeli airline in world snapshot / Ben Gurion rings (40 + 6 nm) · Red: emergency (חירום)",
                        "כחול: אל על (El Al) · לבן: ישראלי (Israeli) · אפור: זר (foreign) · זהב: חברה ישראלית בתמונה העולמית / טבעות נתב״ג (40 + 6 מייל ימי) · אדום: חירום (emergency)"))
                    .font(.caption2).foregroundStyle(Theme.ink2)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.ultraThinMaterial, in: Capsule())
            }
            .padding(.horizontal)
            VStack {
                Spacer()
                if let plane = followed {
                    HStack(spacing: 10) {
                        Text(tr("Following \(plane.name)", "עוקב אחרי \(plane.name)")
                             + (plane.etaMin.map { tr(" · about \($0) min to land", " · כ־\($0) דק׳ לנחיתה") } ?? "")
                             + " · " + altitudeText(plane))
                            .font(.footnote.weight(.semibold))
                        Button(tr("Stop", "עצור")) { radar.followHex = nil }
                            .font(.footnote.weight(.bold))
                    }
                    .padding(.horizontal, 14).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                } else if let message = radar.followMessage {
                    Text(message)
                        .font(.footnote.weight(.semibold))
                        .padding(.horizontal, 14).padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                HStack { Spacer(); CoolMapToggle(cool: $cool) }
            }.padding()
        }
        .sheet(item: $selected) { plane in
            PlaneDetail(plane: plane, onFollow: {
                radar.followHex = plane.hex
                radar.followMessage = nil
                selected = nil
                focus = MapArea(lat: plane.lat, lon: plane.lon,
                                latSpan: min(area.latSpan, 1.2), lonSpan: min(area.lonSpan, 1.2))
            }).presentationDetents([.medium, .large])
        }
        .sheet(item: $selectedWorld) { plane in
            WorldPlaneDetail(plane: plane,
                             snapshotAt: radar.world.value?.fetchedAt,
                             israeliAirline: (radar.airlines.value?.airlines ?? []).contains { $0.hex == plane.id })
                .presentationDetents([.medium, .large])
        }
        .sheet(isPresented: $showSearch) {
            PlaneSearch { plane in
                showSearch = false
                selected = plane
            }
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
        .onChange(of: radar.followHex) {
            if let plane = followed {
                focus = MapArea(lat: plane.lat, lon: plane.lon,
                                latSpan: min(area.latSpan, 1.2), lonSpan: min(area.lonSpan, 1.2))
            }
        }
    }

    private var worldAge: String {
        guard let at = radar.world.value?.fetchedAt,
              let date = Format.date(at) else { return "" }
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
        if let hex = radar.followHex {
            if let plane = live.first(where: { $0.hex == hex }) {
                focus = MapArea(lat: plane.lat, lon: plane.lon,
                                latSpan: min(area.latSpan, 1.2), lonSpan: min(area.lonSpan, 1.2))
            } else if radar.live.value != nil {
                // Left the live area; say so instead of silently stopping.
                radar.followHex = nil
                radar.followMessage = tr("That plane has left the live area, so following stopped.",
                                         "המטוס יצא מהאזור החי, אז המעקב הופסק.")
                Task {
                    try? await Task.sleep(for: .seconds(6))
                    if radar.followHex == nil { radar.followMessage = nil }
                }
            }
        }
    }

    @ViewBuilder private var header: some View {
        if let live = radar.live.value {
            let down = live.feed?.isDown == true
            VStack(spacing: 8) {
                // Israel first: El Al, then Israeli aircraft, then TLV
                // approaches, and only then the total in view.
                HStack(spacing: 8) {
                    if let elAl = live.summary.elAl {
                        StatTile(down ? "–" : Format.number(elAl),
                                 tr("El Al", "אל על"), tint: Theme.sky)
                    }
                    StatTile(down ? "–" : Format.number(live.summary.israeli),
                             tr("Israeli", "ישראלים"), tint: Theme.sky)
                    StatTile(down ? "–" : Format.number(live.summary.inboundTlv),
                             tr("on approach to TLV", "בגישה לנתב״ג"), tint: Theme.gold)
                    StatTile(down ? "–" : Format.number(live.summary.total),
                             tr("in view", "בטווח"))
                }
                if let note = feedNote(live) {
                    Text(note)
                        .font(.footnote).foregroundStyle(Theme.amber)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 12).padding(.vertical, 8)
                        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
                }
                if !live.emergencies.isEmpty {
                    Text(tr("Emergency: ", "חירום: ")
                         + live.emergencies.map { "\($0.name)\($0.squawk.map { " (\($0))" } ?? "")" }
                            .joined(separator: ", "))
                        .font(.footnote.weight(.bold)).foregroundStyle(Theme.red)
                        .padding(.horizontal, 12).padding(.vertical, 8)
                        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
                }
                AsOfBar(asOf: live.asOfDate ?? radar.live.asOf,
                        cached: radar.live.isCached || live.stale == true,
                        status: liveStatus,
                        note: showWorld && !onlyIsraeli
                            ? (radar.world.error.map { _ in tr("World snapshot unavailable", "התמונה העולמית לא זמינה") }
                               ?? tr("\(radar.worldPlanes.count) aircraft worldwide · snapshot, not live\(worldAge)",
                                     "\(radar.worldPlanes.count) מטוסים בעולם · תמונה, לא חי\(worldAge)"))
                            : nil,
                        live: !radar.paused)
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

    /// Plain-text freshness word for the home chip beside the time.
    /// "Live" only when the last answer is the current one; paused, a
    /// saved copy and an unavailable feed each say so in words, never
    /// by colour alone.
    private var liveStatus: String? {
        guard let live = radar.live.value else { return nil }
        if radar.paused { return tr("Paused", "מושהה") }
        if radar.live.isCached || live.stale == true { return tr("Saved copy", "עותק שמור") }
        if live.feed?.isDown == true { return tr("Feed unavailable — last good", "השידור לא זמין — אחרון תקין") }
        return tr("Live", "חי")
    }

    /// The websites' feed-state sentences, shortened for a phone.
    private func feedNote(_ live: Live) -> String? {
        guard let feed = live.feed else { return nil }
        let at = live.asOfDate.map { tr(" Last good update \(Format.clock($0)).",
                                        " עדכון תקין אחרון \(Format.clock($0)).") } ?? ""
        switch feed.state {
        case "waiting":
            return tr("Waiting for the shared aircraft feed. The first update will appear shortly.",
                      "ממתין לשידור המטוסים המשותף. העדכון הראשון יופיע בקרוב.")
        case "down":
            return (feed.rateLimited == true
                    ? tr("Feed temporarily unavailable — the tracking service asked us to slow down. Numbers show a dash, not zero.",
                         "השידור לא זמין זמנית — שירות המעקב ביקש להאט. המספרים מראים מקף, לא אפס.")
                    : tr("Feed temporarily unavailable, retrying. Numbers show a dash, not zero.",
                         "השידור לא זמין זמנית, מנסה שוב. המספרים מראים מקף, לא אפס.")) + at
        case "delayed":
            return tr("Feed temporarily unavailable, retrying. Showing the last good data.",
                      "השידור לא זמין זמנית, מנסה שוב. מוצגים הנתונים התקינים האחרונים.") + at
        case "no_israeli":
            return tr("No Israeli aircraft on the feed right now (quiet hours, or a coverage gap).",
                      "אין כרגע מטוסים ישראליים בשידור (שעות שקטות, או פער כיסוי).") + at
        default:
            return nil
        }
    }
}

/// Find a plane in the live area, like the websites' search box. Also
/// the all-aircraft list: every plane in view, Israeli first, with
/// Israeli-only and military-only filters.
struct PlaneSearch: View {
    @Environment(Radar.self) private var radar
    @State private var query = ""
    @State private var onlyIsraeli = false
    @State private var onlyMilitary = false
    let onPick: (Plane) -> Void

    private var results: [Plane] {
        (radar.live.value?.planes ?? [])
            .filter { (!onlyIsraeli || $0.israeli) && (!onlyMilitary || $0.military == true) && $0.matches(query) }
            .sorted { ($0.isElAl ? 0 : $0.israeli ? 1 : 2, $0.name)
                    < ($1.isElAl ? 0 : $1.israeli ? 1 : 2, $1.name) }
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Toggle(tr("Israeli only", "ישראלים בלבד"), isOn: $onlyIsraeli)
                    Toggle(tr("Military only", "צבאי בלבד"), isOn: $onlyMilitary)
                }
                Section(tr("\(results.count) aircraft in view", "\(results.count) מטוסים בטווח")) {
                    if results.isEmpty {
                        Text(query.isEmpty
                             ? tr("No aircraft match those filters.", "אין מטוסים שמתאימים למסננים.")
                             : tr("No plane in the Israel area matches. Flights further away are in Airlines.",
                                  "אין מטוס באזור ישראל שמתאים. טיסות רחוקות יותר נמצאות בחברות."))
                            .foregroundStyle(Theme.ink2)
                    }
                    ForEach(results) { plane in
                        Button { onPick(plane) } label: { PlaneRow(plane: plane) }
                            .buttonStyle(.plain)
                    }
                }
            }
            .ziondataList()
            .searchable(text: $query,
                        prompt: tr("Flight or tail, e.g. ELY or 4X", "טיסה או זנב, למשל ELY או 4X"))
            .navigationTitle(tr("Find a plane", "מצא מטוס"))
            .navigationBarTitleDisplayMode(.inline)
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
                .foregroundStyle(plane.emergency == true ? Theme.red
                                 : plane.isElAl ? Theme.sky : plane.israeli ? Theme.ink : Theme.ink2)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(plane.name).font(.headline).monospaced()
                Text([plane.route?.short, plane.operatorName ?? plane.route?.airline, plane.whereText]
                    .compactMap { $0 }.joined(separator: " · "))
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
                        if let fromName = route.fromName, let toName = route.toName {
                            Text("\(fromName) → \(toName)").font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                } else {
                    Section {
                        Text(tr("Route not known", "המסלול לא ידוע")).foregroundStyle(Theme.ink2)
                    }
                }
                Section {
                    row(tr("Airline", "חברה"), plane.operatorName ?? plane.route?.airline)
                    row(tr("Owner", "בעלים"), plane.owner)
                    row(tr("Aircraft", "מטוס"),
                        [plane.model, plane.type.map { "(\($0))" }].compactMap { $0 }.joined(separator: " "))
                    row(tr("Registration", "רישום"), plane.reg)
                    row(tr("Phase", "שלב"), phaseText(plane.phase))
                    row(tr("Where", "איפה"), plane.whereText)
                    row(tr("Altitude", "גובה"), altitudeText(plane))
                    row(tr("Ground speed", "מהירות"), plane.gs.map { tr("\(Int($0)) kt", "\(Int($0)) קשר") })
                    row(tr("Heading", "כיוון"), plane.track.map { "\(Int($0))°" })
                    row(tr("Climb / descent", "טיפוס / הנמכה"),
                        plane.baro.flatMap { $0 == 0 ? nil : tr("\(Int($0)) ft/min", "\(Int($0)) רגל/דק׳") })
                    row(tr("From Ben Gurion", "מנתב״ג"), plane.distTlv.map { tr("\(Int($0 * 1.852)) km", "\(Int($0 * 1.852)) ק״מ") })
                    row(tr("ETA to land", "זמן משוער לנחיתה"),
                        plane.etaMin.map { tr("about \($0) min", "כ־\($0) דק׳") })
                    row(tr("Squawk", "קוד משדר"), plane.squawk)
                    row(tr("Military", "צבאי"), plane.military == true ? tr("Yes", "כן") : nil)
                    row(tr("Why Israeli", "למה ישראלי"), plane.israeliWhy)
                    row(tr("Last seen", "נראה לאחרונה"),
                        plane.seenS.map { tr("\(Int($0.rounded()))s ago", "לפני \(Int($0.rounded())) שנ׳") })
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

func phaseText(_ phase: String?) -> String? {
    switch phase {
    case "Inbound TLV": return tr("Inbound to Ben Gurion", "בדרך לנתב״ג")
    case "Leaving TLV": return tr("Leaving Ben Gurion", "יוצא מנתב״ג")
    case "On ground": return tr("On ground", "על הקרקע")
    case "Enroute": return tr("En route", "בדרך")
    default: return phase
    }
}

/// A worldwide-snapshot plane. It is not in the live area, so there is
/// no follow — just what the snapshot knows, labelled with its age.
struct WorldPlaneDetail: View {
    let plane: WorldPlane
    let snapshotAt: String?
    let israeliAirline: Bool

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text(israeliAirline
                         ? tr("Israeli airline flight, from the worldwide snapshot — not live.",
                              "טיסת חברה ישראלית, מהתמונה העולמית — לא חי.")
                         : tr("From the worldwide snapshot — not live.",
                              "מהתמונה העולמית — לא חי."))
                        .font(.footnote).foregroundStyle(Theme.amber)
                }
                Section {
                    if !plane.country.isEmpty { LabeledContent(tr("Country", "מדינה"), value: plane.country) }
                    if let alt = plane.altitude {
                        LabeledContent(tr("Altitude", "גובה"),
                                       value: tr("\(Int(alt).formatted()) ft", "\(Int(alt).formatted()) רגל"))
                    }
                    if let speed = plane.speed {
                        LabeledContent(tr("Ground speed", "מהירות"),
                                       value: tr("\(Int(speed)) kt", "\(Int(speed)) קשר"))
                    }
                    if let track = plane.track {
                        LabeledContent(tr("Heading", "כיוון"), value: "\(Int(track))°")
                    }
                    if let date = Format.date(snapshotAt) {
                        LabeledContent(tr("Snapshot taken", "התמונה צולמה"),
                                       value: Format.clock(date)
                                           + tr(" · \(max(0, Int(Date().timeIntervalSince(date) / 60))) min ago",
                                                " · לפני \(max(0, Int(Date().timeIntervalSince(date) / 60))) דק׳"))
                    }
                }
            }
            .ziondataList()
            .navigationTitle(plane.flight.isEmpty ? plane.id.uppercased() : plane.flight)
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}
