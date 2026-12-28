import Foundation
import MapKit
import SwiftUI
import ZiondataKit

// MARK: - Hot streets data (fetched, lazily, per town)
//
// `https://nadlan2.ziondata.link/data/streets/<town code>.json`,
// fetched only when the Hot tab opens (or the town changes) via
// the kit `APIClient`, so the last good answer is kept on disk
// and served again, labelled as a saved copy, when the server
// cannot be reached. The decoder is deliberately tolerant of
// field spellings (snake_case arrives camelCased through the
// kit decoder; both are normalised here) and of segment shapes
// (plain coordinate arrays or GeoJSON geometry), because the
// file is produced by the website pipeline, not by this app.
// What it never does is invent a figure: a street without a
// median is not ranked, and a town with no file yet gets an
// honest empty state.

/// One recent sale behind a street median, as the file lists it.
struct RecentSale: Sendable, Equatable {
    let date: String?
    let address: String?
    let rooms: Double?
    let areaM2: Double?
    let amount: Double?
    let ppm: Double?
}

/// One street's gated median and its fitted segments. The
/// pipeline (`build_streets.py`) ranks streets with at least 8
/// sales in a 24-month window; segments are fitted through the
/// centres of the sale parcels (the dots), not a surveyed
/// centreline, and break across gaps with no sales.
struct HotStreet: Identifiable, Sendable, Equatable {
    let id: String
    let name: String
    let nameEn: String?
    let rank: Int?
    let hood: String?
    /// Sales behind the median, when the file states it.
    let sales: Int?
    let medianPpm: Double?
    let q25Ppm: Double?
    let q75Ppm: Double?
    /// Premium over the town median, in percent, when stated.
    let premiumPct: Double?
    /// The sales window, in the file's own words, when stated.
    let period: String?
    /// Street segments, each a list of [longitude, latitude].
    let segments: [[[Double]]]
    /// Individual sale-parcel dots, [longitude, latitude]
    /// (the file's third element, sales per parcel, is dropped).
    let dots: [[Double]]
    /// Rank-badge point for the top streets, [longitude, latitude].
    let badge: [Double]?
    /// False when the street could not be placed on the map.
    let placed: Bool?
    let townMedianPpm: Double?
    let premiumHoodPct: Double?
    let recent: [RecentSale]

    var displayName: String {
        AppLanguage.isHebrew ? name : (nameEn ?? name)
    }

    /// The street ranking gate: at least 8 sales behind the
    /// median, matching the pipeline (`build_streets.py`) and
    /// the label on the tab. Not the 5-sale hood gate.
    static let minSales = 8

    /// Ranked only with a median resting on at least
    /// `minSales` sales. An unstated count is not ranked
    /// either: without the count the gate cannot be shown to
    /// hold, and a thin median must never headline.
    var isRankable: Bool {
        medianPpm != nil && (sales ?? 0) >= Self.minSales
    }

    var allPoints: [[Double]] { segments.flatMap { $0 } + dots }
}

/// The per-town streets file.
struct StreetsFile: Decodable, Sendable, Equatable {
    let streets: [HotStreet]
    /// When the file was generated, in its own words.
    let asOf: String?
    /// Last day covered by the deal records, when stated.
    let dealsThrough: String?
    /// The sales window for the whole file, in words.
    let period: String?
    /// The file's own fitted-line caption, when sent.
    let captionLine: String?

    /// Dearest first — "hot" is the expensive end — each with
    /// its heat colour on the within-town percentile scale
    /// (cheapest ranked street green, dearest red).
    var ranked: [(street: HotStreet, heat: UInt32)] {
        let sorted = streets.filter(\.isRankable)
            .sorted { ($0.medianPpm ?? 0) > ($1.medianPpm ?? 0) }
        let scale = Ramp.scale(of: sorted.compactMap(\.medianPpm))
        return sorted.map { street in
            (street: street,
             heat: scale.flatMap { s in street.medianPpm.map { HeatRamp.color(value: $0, scale: s) } }
                 ?? HeatRamp.color(t: 0.5))
        }
    }

    init(streets: [HotStreet], asOf: String?, dealsThrough: String?, period: String?,
         captionLine: String? = nil) {
        self.streets = streets
        self.asOf = asOf
        self.dealsThrough = dealsThrough
        self.period = period
        self.captionLine = captionLine
    }

    init(from decoder: Decoder) throws {
        let root = try JSONValue(from: decoder)
        // A bare array of streets, with no file-level metadata.
        if case let .array(rows) = root {
            self.init(streets: rows.compactMap(HotStreet.init(json:)),
                      asOf: nil, dealsThrough: nil, period: nil)
            return
        }
        guard case let .object(fields) = root else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath,
                      debugDescription: "streets file is not an object or array"))
        }
        let lookup = FieldLookup(fields)
        // GeoJSON FeatureCollection: properties carry the figures,
        // geometry carries the segments.
        if let features = lookup.array(["features"]) {
            self.init(streets: features.compactMap(HotStreet.init(feature:)),
                      asOf: lookup.string(["asof", "generatedat", "updatedat"]),
                      dealsThrough: lookup.string(["dealsthrough", "recordsto", "datathrough"]),
                      period: lookup.string(["period", "sampleperiod", "window"]))
            return
        }
        let rows = lookup.array(["streets", "hotstreets", "items", "results", "data"]) ?? []
        let caption = lookup.value(["caption"]).flatMap { value -> FieldLookup? in
            if case let .object(fields) = value { return FieldLookup(fields) }
            return nil
        }
        // The pipeline states the window as months + a sales
        // minimum; say both, they are the sample behind every
        // figure on the tab.
        var period = lookup.string(["period", "sampleperiod", "years"])
        if period == nil, let months = lookup.number(["windowmonths"]) {
            period = tr("last \(Int(months)) months of sales",
                        "\(Int(months)) החודשים האחרונים של מכירות")
            if let minimum = lookup.number(["minsales"]) {
                period! += tr(", at least \(Int(minimum)) sales per street",
                              ", \(Int(minimum)) מכירות לפחות לרחוב")
            }
        }
        self.init(streets: rows.compactMap(HotStreet.init(json:)),
                  asOf: lookup.string(["asof", "generatedat", "updatedat"]),
                  dealsThrough: lookup.string(["dealsthrough", "recordsto", "datathrough"]),
                  period: period,
                  captionLine: caption?.string(["line"]))
    }
}

extension HotStreet {
    /// From one street object, whatever spelling the pipeline used.
    init?(json value: JSONValue) {
        guard case let .object(fields) = value else { return nil }
        let lookup = FieldLookup(fields)
        guard let name = lookup.string(["name", "namehe", "street", "streetname", "he"])
        else { return nil }
        // `code` in the file is the town code, shared by every
        // street — never an id. Rank + name is unique per town.
        let rank = lookup.number(["rank"]).map { Int($0.rounded()) }
        self.init(
            id: lookup.string(["id", "streetid"])
                ?? rank.map { "\($0)|\(name)" } ?? name,
            name: name,
            nameEn: lookup.string(["nameen", "streeten", "en"]),
            rank: rank,
            hood: lookup.string(["hood", "neighbourhood", "neighborhood"]),
            sales: lookup.number(["sales", "deals", "nsales", "ndeals",
                                  "count", "samplesize", "n"]).map { Int($0.rounded()) },
            medianPpm: lookup.number(["medianppm", "median", "ppm",
                                      "medianpriceperm2", "priceperm2"]),
            q25Ppm: lookup.number(["q25ppm", "q25", "p25ppm", "p25", "percentile25"]),
            q75Ppm: lookup.number(["q75ppm", "q75", "p75ppm", "p75", "percentile75"]),
            premiumPct: lookup.premium(),
            period: lookup.string(["period", "sampleperiod", "window", "years"]),
            segments: lookup.segments(),
            dots: lookup.points(["dots", "salepoints", "dealpoints"]),
            badge: lookup.value(["badge"]).flatMap(FieldLookup.point(from:)),
            placed: lookup.bool(["placed"]),
            townMedianPpm: lookup.number(["townmedianppm"]),
            premiumHoodPct: lookup.number(["premiumhoodpct"]),
            recent: (lookup.array(["recent"]) ?? []).compactMap(RecentSale.init(json:)))
    }

    /// From one GeoJSON feature: figures in `properties`,
    /// segments in `geometry`.
    init?(feature value: JSONValue) {
        guard case let .object(fields) = value else { return nil }
        let lookup = FieldLookup(fields)
        guard let properties = lookup.value(["properties"]),
              var street = HotStreet(json: properties) else { return nil }
        if street.segments.isEmpty, let geometry = lookup.value(["geometry"]) {
            street = HotStreet(id: street.id, name: street.name, nameEn: street.nameEn,
                               rank: street.rank, hood: street.hood,
                               sales: street.sales, medianPpm: street.medianPpm,
                               q25Ppm: street.q25Ppm, q75Ppm: street.q75Ppm,
                               premiumPct: street.premiumPct, period: street.period,
                               segments: FieldLookup.segments(from: geometry),
                               dots: street.dots, badge: street.badge,
                               placed: street.placed,
                               townMedianPpm: street.townMedianPpm,
                               premiumHoodPct: street.premiumHoodPct,
                               recent: street.recent)
        }
        self = street
    }
}

/// A JSON tree, so the streets decoder can accept the spellings
/// and shapes the website pipeline may send without a schema
/// change here breaking the tab.
enum JSONValue: Decodable, Sendable, Equatable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    init(from decoder: Decoder) throws {
        let box = try decoder.singleValueContainer()
        if box.decodeNil() { self = .null }
        else if let value = try? box.decode(Bool.self) { self = .bool(value) }
        else if let value = try? box.decode(Double.self) { self = .number(value) }
        else if let value = try? box.decode(String.self) { self = .string(value) }
        else if let value = try? box.decode([JSONValue].self) { self = .array(value) }
        else if let value = try? box.decode([String: JSONValue].self) { self = .object(value) }
        else {
            throw DecodingError.dataCorruptedError(in: box, debugDescription: "unreadable JSON value")
        }
    }
}

/// Field access by normalised name: lowercased, punctuation
/// stripped, so `deals_through`, `dealsThrough` and
/// `deals-through` are one field.
struct FieldLookup {
    private let fields: [String: JSONValue]

    init(_ fields: [String: JSONValue]) {
        self.fields = Dictionary(fields.map { (Self.normalised($0.key), $0.value) },
                                 uniquingKeysWith: { first, _ in first })
    }

    static func normalised(_ key: String) -> String {
        key.lowercased().filter { $0.isLetter || $0.isNumber }
    }

    func value(_ names: [String]) -> JSONValue? {
        for name in names {
            if let found = fields[name], found != .null { return found }
        }
        return nil
    }

    func string(_ names: [String]) -> String? {
        switch value(names) {
        case let .string(text) where !text.isEmpty: return text
        case let .number(number): return number == number.rounded()
            ? String(Int(number)) : String(number)
        default: return nil
        }
    }

    func number(_ names: [String]) -> Double? {
        switch value(names) {
        case let .number(number) where number.isFinite: return number
        case let .string(text): return Double(text.filter { $0.isNumber || $0 == "." || $0 == "-" })
        default: return nil
        }
    }

    func bool(_ names: [String]) -> Bool? {
        if case let .bool(flag)? = value(names) { return flag }
        return nil
    }

    func array(_ names: [String]) -> [JSONValue]? {
        if case let .array(rows)? = value(names) { return rows }
        return nil
    }

    /// Premium in percent. A `*_pct` field is already percent;
    /// a bare fraction (0.23) is scaled, a bare 23 is not.
    func premium() -> Double? {
        if let pct = number(["premiumtownpct", "premiumpct", "premiumpercent", "vstownpct"]) {
            return pct
        }
        guard let raw = number(["premium", "vstown", "premiumratio"]) else { return nil }
        return abs(raw) <= 2 ? raw * 100 : raw
    }

    /// Segments from `segments` / `lines` / `paths` / `geometry`
    /// / `coordinates`, in whichever shape they arrived.
    func segments() -> [[[Double]]] {
        for name in ["segments", "lines", "paths", "geometry", "coordinates", "segment"] {
            if let found = value([name]) {
                let parsed = Self.segments(from: found)
                if !parsed.isEmpty { return parsed }
            }
        }
        return []
    }

    static func segments(from value: JSONValue) -> [[[Double]]] {
        switch value {
        case let .object(fields):
            let lookup = FieldLookup(fields)
            // GeoJSON geometry, or a segment object wrapping a path.
            if let coordinates = lookup.value(["coordinates", "path", "points"]) {
                return segments(from: coordinates)
            }
            return []
        case let .array(rows):
            // One segment: [[lon, lat], …]
            if let segment = segment(from: rows) { return [segment] }
            // Many segments, or segment objects.
            return rows.flatMap { segments(from: $0) }
        default:
            return []
        }
    }

    /// A single segment when every row is a [lon, lat] pair
    /// (or a {lat, lon} object); nil when rows are deeper.
    private static func segment(from rows: [JSONValue]) -> [[Double]]? {
        guard rows.count >= 2 else { return nil }
        var points: [[Double]] = []
        for row in rows {
            guard let point = point(from: row) else { return nil }
            points.append(point)
        }
        return points
    }

    static func point(from value: JSONValue) -> [Double]? {
        switch value {
        case let .array(pair) where pair.count >= 2:
            guard case let .number(lon) = pair[0], case let .number(lat) = pair[1],
                  lon.isFinite, lat.isFinite,
                  (-180...180).contains(lon), (-90...90).contains(lat)
            else { return nil }
            return [lon, lat]
        case let .object(fields):
            let lookup = FieldLookup(fields)
            guard let lat = lookup.number(["lat", "latitude"]),
                  let lon = lookup.number(["lon", "lng", "longitude"]),
                  (-180...180).contains(lon), (-90...90).contains(lat)
            else { return nil }
            return [lon, lat]
        default:
            return nil
        }
    }

    func points(_ names: [String]) -> [[Double]] {
        guard let rows = array(names) else { return [] }
        return rows.compactMap(Self.point(from:))
    }
}

extension RecentSale {
    init?(json value: JSONValue) {
        guard case let .object(fields) = value else { return nil }
        let lookup = FieldLookup(fields)
        self.init(date: lookup.string(["date"]),
                  address: lookup.string(["address"]),
                  rooms: lookup.number(["rooms"]),
                  areaM2: lookup.number(["aream2", "areasqm", "area"]),
                  amount: lookup.number(["amount", "price"]),
                  ppm: lookup.number(["ppm", "medianppm"]))
    }
}

// MARK: - Hot tab

/// Hot streets + Sexy Neighbourhoods, prominent as its own tab
/// (Samuel, 2026-12-28): the dearest streets and neighbourhoods
/// of one town, shaded solid green→red, every colour paired
/// with its figure and sales count in words.
struct HotScreen: View {
    let snapshot: Snapshot

    private enum Pane: String, CaseIterable {
        case streets, sexy
        var label: String {
            switch self {
            case .streets: return tr("Hot streets", "רחובות חמים")
            case .sexy: return tr("Sexy neighbourhoods", "שכונות לוהטות")
            }
        }
    }

    @State private var pane: Pane =
        Pane(rawValue: Launch.value("hotPane") ?? "") ?? .streets
    /// Tel Aviv by default; `-hotTown <code>` for screenshots.
    @State private var townCode: Int = Launch.value("hotTown").flatMap(Int.init) ?? 5000
    @State private var picking = false
    @State private var selectedStreetID: String?
    @State private var selectedHoodID: String?
    @State private var streetFocus: MapArea?
    @State private var hoodFocus: MapArea?
    @State private var focusCount = 0
    @State private var showAllHoods = false
    @State private var showAllStreets = false
    @State private var reloadCount = 0
    @State private var streets = Resource<StreetsFile>()

    private static let api = APIClient(
        baseURL: URL(string: "https://nadlan2.ziondata.link")!)

    private var town: Town {
        snapshot.byCode[townCode]
            ?? snapshot.byCode[5000]
            ?? snapshot.ranked.first { !snapshot.hoods(of: $0).isEmpty }
            ?? snapshot.towns[0]
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    townRow
                    Picker(tr("Hot in this town", "חם ביישוב הזה"), selection: $pane) {
                        ForEach(Pane.allCases, id: \.self) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    switch pane {
                    case .streets: streetsPane
                    case .sexy: sexyPane
                    }
                    DealsThroughBar(snapshot: snapshot)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
            }
            .background(Theme.background)
            .navigationTitle(tr("Hot streets", "רחובות חמים"))
            .navigationBarTitleDisplayMode(.inline)
            .sheet(isPresented: $picking) {
                TownPicker(snapshot: snapshot) { picked in
                    picking = false
                    townCode = picked.code
                }
            }
            .task(id: "\(town.code)|\(reloadCount)") {
                selectedStreetID = nil
                selectedHoodID = nil
                streetFocus = nil
                hoodFocus = nil
                // Never show the previous town's streets under
                // this town's name while the new file loads.
                streets.clear()
                // Lazy: the streets file is fetched only when this
                // tab is open, and the disk copy answers offline.
                await streets.load {
                    try await Self.api.get("data/streets/\(town.code).json")
                }
            }
        }
    }

    private var townRow: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text(tr("Hot in \(town.name)", "חם ב\(town.name)"))
                    .font(.title3.bold())
                Text(tr("Dearest streets and neighbourhoods, solid green (cheaper) to red (dearest). Colour always comes with its figure.",
                        "הרחובות והשכונות היקרים ביותר, ירוק מלא (זול) עד אדום (יקר). הצבע תמיד עם הנתון שלו."))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            Spacer()
            Button { picking = true } label: {
                Label(tr("Town", "יישוב"), systemImage: "magnifyingglass")
            }
            .buttonStyle(.borderedProminent)
            .accessibilityHint(tr("Choose the town for hot streets and neighbourhoods",
                                  "בחירת היישוב לרחובות ושכונות חמים"))
        }
    }

    // MARK: Sexy neighbourhoods (bundled hoods)

    @ViewBuilder
    private var sexyPane: some View {
        let ranked = snapshot.sexyHoods(of: town)
        if ranked.isEmpty {
            EmptyState(tr("No neighbourhood ranking for \(town.name) yet",
                          "אין עדיין דירוג שכונות ל\(town.name)"),
                       symbol: "flame",
                       message: tr("Neighbourhood medians need at least \(Gate.hoodSales) sales each, and none here clears that in the bundled snapshot (records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough))). Try Tel Aviv or another large town.",
                                   "חציוני שכונות דורשים \(Gate.hoodSales) מכירות לפחות, ואף שכונה כאן לא עוברת זאת בנתונים בחבילה (עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough))). נסו את תל אביב או יישוב גדול אחר."))
        } else {
            hoodMap()
            HeatLegend(lowLabel: tr("Cheaper", "זול יותר"),
                       highLabel: tr("Dearest", "יקר יותר"),
                       noDataLabel: tr("no data — under \(Gate.hoodSales) sales",
                                       "אין נתונים — פחות מ־\(Gate.hoodSales) מכירות"))
            Text(tr("Sexy = dearest first. Median ₪/m² over the last 12 months in the snapshot, at least \(Gate.hoodSales) sales per neighbourhood; the count is beside every figure, and under \(Gate.townSales) sales a median swings on a handful of deals.",
                    "לוהט = היקר תחילה. חציון ₪/מ\"ר ב־12 החודשים האחרונים בנתונים, \(Gate.hoodSales) מכירות לפחות לשכונה; המספר ליד כל נתון, ומתחת ל־\(Gate.townSales) מכירות חציון מתנדנד על קומץ עסקאות."))
                .font(.caption).foregroundStyle(Theme.ink2)
            if let selected = ranked.first(where: { $0.hood.id == selectedHoodID }) {
                hoodDetail(selected.hood, ppm: selected.ppm, heat: selected.heat)
            }
            ForEach(Array((showAllHoods ? ranked : Array(ranked.prefix(15))).enumerated()),
                    id: \.element.hood.id) { index, entry in
                Button { selectHood(entry.hood) } label: {
                    heatRow(rank: index + 1, name: entry.hood.name,
                            heat: entry.heat, value: Fmt.ppm(entry.ppm),
                            detail: tr("\(entry.hood.deals) sales", "\(entry.hood.deals) מכירות")
                                + (entry.hood.deals < Gate.townSales
                                   ? tr(" · few sales, care", " · מעט מכירות, בזהירות") : ""))
                }
                .foregroundStyle(Theme.ink)
                .accessibilityHint(tr("Zooms the map to this neighbourhood",
                                      "ממקד את המפה בשכונה זו"))
            }
            if ranked.count > 15 {
                Button(showAllHoods
                       ? tr("Show top 15", "הצגת 15 הראשונות")
                       : tr("Show all \(ranked.count) neighbourhoods",
                            "הצגת כל \(ranked.count) השכונות")) {
                    showAllHoods.toggle()
                }
                .font(.subheadline)
            }
        }
    }

    private func hoodMap() -> some View {
        ZiondataMap(
            items: [],
            polygons: snapshot.hoodPolygons(
                of: town,
                selectedHood: snapshot.hoods(of: town).first { $0.id == selectedHoodID }),
            initial: townArea(span: 0.16),
            focus: hoodFocus,
            onSelectPolygon: { id in
                if id.hasPrefix("hood:"),
                   let hood = snapshot.hoods(of: town).first(where: { $0.id == String(id.dropFirst(5)) }) {
                    selectedHoodID = hood.id
                }
            })
            .frame(height: 320)
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .accessibilityLabel(tr("Neighbourhood heat map of \(town.name): cheaper green, dearest red, grey no data. The ranked list below carries the same figures in words.",
                                   "מפת חום שכונות של \(town.name): זול ירוק, יקר אדום, אפור אין נתונים. הרשימה המדורגת למטה נושאת את אותם נתונים במילים."))
    }

    private func hoodDetail(_ hood: Hood, ppm: Double, heat: UInt32) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                heatChip(heat)
                Text(hood.name).font(.headline)
                Spacer()
                Text(Fmt.ppm(ppm)).font(.headline).monospacedDigit()
            }
            Text(tr("\(hood.deals) sales, last 12 months in the snapshot (records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)))",
                    "\(hood.deals) מכירות, 12 החודשים האחרונים בנתונים (עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)))"))
                .font(.caption).foregroundStyle(Theme.ink2)
            if snapshot.passesGate(town), let townPpm = town.ppm, townPpm > 0 {
                Text(tr("\(Fmt.pct((ppm / townPpm - 1) * 100)) vs the town median \(Fmt.ppm(townPpm)) (\(snapshot.meta.latestFullYear))",
                        "\(Fmt.pct((ppm / townPpm - 1) * 100)) מול חציון היישוב \(Fmt.ppm(townPpm)) (\(snapshot.meta.latestFullYear))"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
        }
        .padding(12)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .accessibilityElement(children: .combine)
    }

    private func selectHood(_ hood: Hood) {
        selectedHoodID = hood.id
        hoodFocus = focusArea(points: hood.parts.flatMap { $0.outer })
    }

    // MARK: Hot streets (fetched file)

    @ViewBuilder
    private var streetsPane: some View {
        if let file = streets.value {
            let ranked = file.ranked
            if ranked.isEmpty {
                streetsEmpty(message: tr("The streets file for \(town.name) has no street with a gated median yet. Nothing is invented to fill the gap.",
                                         "בקובץ הרחובות של \(town.name) אין עדיין רחוב עם חציון שעובר את הסף. לא ממציאים נתון כדי למלא את החסר."))
            } else {
                streetsMap(ranked: ranked)
                HeatLegend(lowLabel: tr("Cheaper street", "רחוב זול יותר"),
                           highLabel: tr("Dearest street", "רחוב יקר יותר"),
                           noDataLabel: tr("grey neighbourhoods = backdrop only, no figure on this map",
                                           "שכונות אפורות = רקע בלבד, בלי נתון במפה זו"))
                Text(tr("Ranked only with at least \(HotStreet.minSales) sales behind the median; the count is beside every figure. Neighbourhood figures are on the Sexy tab.",
                        "מדורג רק עם \(HotStreet.minSales) מכירות לפחות מאחורי החציון; המספר ליד כל נתון. נתוני שכונות בלשונית הלוהטות."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                streetsFreshness(file)
                if let selected = ranked.first(where: { $0.street.id == selectedStreetID }) {
                    streetDetail(selected.street, heat: selected.heat, file: file)
                }
                ForEach(Array((showAllStreets ? ranked : Array(ranked.prefix(50))).enumerated()),
                        id: \.element.street.id) { index, entry in
                    Button { selectStreet(entry.street) } label: {
                        heatRow(rank: index + 1, name: entry.street.displayName,
                                heat: entry.heat,
                                value: Fmt.ppm(entry.street.medianPpm),
                                detail: streetRowDetail(entry.street))
                    }
                    .foregroundStyle(Theme.ink)
                    .accessibilityHint(tr("Zooms the map to this street and shows its figures",
                                          "ממקד את המפה ברחוב זה ומציג את נתוניו"))
                }
                if ranked.count > 50 {
                    Button(showAllStreets
                           ? tr("Show top 50", "הצגת 50 הראשונים")
                           : tr("Show all \(ranked.count) ranked streets",
                                "הצגת כל \(ranked.count) הרחובות המדורגים")) {
                        showAllStreets.toggle()
                    }
                    .font(.subheadline)
                }
            }
        } else if streets.isLoading {
            HStack(spacing: 8) {
                ProgressView()
                Text(tr("Loading hot streets for \(town.name)…",
                        "טוען רחובות חמים ל\(town.name)…"))
                    .font(.subheadline).foregroundStyle(Theme.ink2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.vertical, 24)
        } else {
            streetsEmpty(message: tr("No hot-streets data for \(town.name) yet — the file may not be published for this town, or the server cannot be reached and no saved copy exists on this phone. Sexy neighbourhoods below still work from the bundled snapshot.",
                                     "אין עדיין נתוני רחובות חמים ל\(town.name) — אולי הקובץ לא פורסם ליישוב זה, או שאין חיבור לשרת ואין עותק שמור בטלפון. שכונות לוהטות עדיין עובדות מהנתונים בחבילה."))
        }
    }

    private func streetsEmpty(message: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            EmptyState(tr("No hot streets for \(town.name) yet",
                          "אין עדיין רחובות חמים ל\(town.name)"),
                       symbol: "flame", message: message,
                       retry: { reloadCount += 1 })
            if let error = streets.error {
                Text(error).font(.caption).foregroundStyle(Theme.amber)
            }
            Button(tr("See sexy neighbourhoods instead", "לראות שכונות לוהטות במקום")) {
                pane = .sexy
            }
            .font(.subheadline)
        }
    }

    private func streetsFreshness(_ file: StreetsFile) -> some View {
        var parts: [String] = []
        if let through = file.dealsThrough {
            parts.append(tr("Street deal records to \(Fmt.dealsThrough(through))",
                            "עסקאות רחוב עד \(Fmt.dealsThrough(through))"))
        }
        if let asOf = file.asOf {
            parts.append(tr("file as of \(asOf)", "קובץ נכון ל־\(asOf)"))
        }
        if let period = file.period {
            parts.append(tr("sales window: \(period)", "חלון מכירות: \(period)"))
        }
        if streets.isCached {
            parts.append(tr("saved copy on this phone — the server could not be reached",
                            "עותק שמור בטלפון — לא ניתן להגיע לשרת"))
        } else if let fetched = streets.asOf {
            parts.append(tr("fetched \(Format.clock(fetched))", "נשלף ב־\(Format.clock(fetched))"))
        }
        return Text(parts.isEmpty
                    ? tr("Street medians from nadlan2.ziondata.link; the file states no date.",
                         "חציוני רחובות מ־nadlan2.ziondata.link; הקובץ לא מציין תאריך.")
                    : parts.joined(separator: " · "))
            .font(.caption).foregroundStyle(Theme.ink2)
    }

    private func streetsMap(ranked: [(street: HotStreet, heat: UInt32)]) -> some View {
        ZiondataMap(
            items: streetDots(ranked: ranked),
            lines: streetLines(ranked: ranked),
            polygons: snapshot.hoodPolygons(of: town).map { hood in
                // Grey backdrop only: the streets carry the heat
                // here, hood colours would fight them.
                var grey = hood
                grey.style = .noData(lineWidth: 0.4, selectedStroke: 0xECE8DF)
                return grey
            },
            initial: townArea(span: 0.16),
            focus: streetFocus,
            onSelect: { id in
                // Rank badge or sale dot: "badge:<street id>".
                if id.hasPrefix("badge:"),
                   let street = ranked.first(where: { $0.street.id == String(id.dropFirst(6)) })?.street {
                    selectStreet(street)
                }
            },
            onSelectLine: { id in
                // "street:<id>:<segment index>"
                let parts = id.split(separator: ":")
                if parts.count >= 3,
                   let street = ranked.first(where: { $0.street.id == String(parts[1]) })?.street {
                    selectStreet(street)
                }
            })
            .frame(height: 340)
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .accessibilityLabel(tr("Hot streets map of \(town.name): cheaper streets green, dearest red, over grey neighbourhoods that are backdrop only, with no figure on this map. Tap a street, or use the ranked list below — it carries the same figures in words.",
                                   "מפת רחובות חמים של \(town.name): רחובות זולים ירוקים, היקרים אדומים, על שכונות אפורות שהן רקע בלבד, בלי נתון במפה זו. הקישו על רחוב, או השתמשו ברשימה המדורגת למטה — אותם נתונים במילים."))
    }

    private func streetLines(ranked: [(street: HotStreet, heat: UInt32)]) -> [MapLine] {
        ranked.flatMap { entry in
            entry.street.segments.enumerated().map { index, segment in
                MapLine(id: "street:\(entry.street.id):\(index)",
                        path: segment, color: entry.heat, width: 5,
                        selected: entry.street.id == selectedStreetID)
            }
        }
    }

    /// Rank badges for the top streets (the file's badge point,
    /// a real sale parcel near the street's middle), plus sale
    /// dots for the selected street only: every street's dots at
    /// once would bury the lines they explain.
    private func streetDots(ranked: [(street: HotStreet, heat: UInt32)]) -> [MapItem] {
        var items: [MapItem] = ranked.enumerated().compactMap { index, entry in
            guard let badge = entry.street.badge, badge.count >= 2 else { return nil }
            return MapItem(id: "badge:\(entry.street.id)",
                           lat: badge[1], lon: badge[0],
                           title: "\(index + 1). \(entry.street.displayName)",
                           subtitle: Fmt.ppm(entry.street.medianPpm),
                           color: entry.heat, label: "\(index + 1)", size: 17)
        }
        guard let selected = ranked.first(where: { $0.street.id == selectedStreetID })
        else { return items }
        items += selected.street.dots.enumerated().compactMap { index, dot in
            guard dot.count >= 2 else { return nil }
            return MapItem(id: "dot:\(selected.street.id):\(index)",
                           lat: dot[1], lon: dot[0],
                           title: selected.street.displayName,
                           subtitle: tr("One sale behind the median",
                                        "מכירה אחת מאחורי החציון"),
                           symbol: "circle.fill", color: selected.heat, size: 8)
        }
        return items
    }

    private func selectStreet(_ street: HotStreet) {
        selectedStreetID = street.id
        streetFocus = focusArea(points: street.allPoints)
    }

    private func streetRowDetail(_ street: HotStreet) -> String {
        var parts: [String] = []
        if let sales = street.sales {
            parts.append(tr("\(sales) sales", "\(sales) מכירות"))
        }
        if let premium = street.premiumPct {
            parts.append(tr("\(Fmt.pct(premium)) vs town", "\(Fmt.pct(premium)) מול היישוב"))
        }
        if let hood = street.hood {
            parts.append(hood)
        }
        if street.placed == false || street.segments.isEmpty {
            parts.append(tr("not placed on the map", "לא ממוקם במפה"))
        }
        return parts.joined(separator: " · ")
    }

    private func streetDetail(_ street: HotStreet, heat: UInt32, file: StreetsFile) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                heatChip(heat)
                Text(street.displayName).font(.headline)
                Spacer()
                Text(Fmt.ppm(street.medianPpm)).font(.headline).monospacedDigit()
            }
            if let q25 = street.q25Ppm, let q75 = street.q75Ppm {
                detailLine(tr("Middle half of sales: \(Fmt.ppm(q25)) – \(Fmt.ppm(q75)) (25th–75th percentile)",
                              "המחצית האמצעית של המכירות: \(Fmt.ppm(q25)) – \(Fmt.ppm(q75)) (אחוזון 25–75)"))
            }
            if let sales = street.sales {
                detailLine(tr("Based on \(sales) sales", "מבוסס על \(sales) מכירות")
                           + (sales < Gate.townSales
                              ? tr(" — under \(Gate.townSales), treat with care",
                                   " — מתחת ל־\(Gate.townSales), בזהירות") : ""))
            } else {
                detailLine(tr("The file does not state how many sales this median rests on.",
                              "הקובץ לא מציין על כמה מכירות החציון מבוסס."))
            }
            if let premium = street.premiumPct {
                detailLine(tr("Premium \(Fmt.pct(premium)) over the town median, as published in the file",
                              "פרמיה \(Fmt.pct(premium)) מעל חציון היישוב, כפי שפורסם בקובץ"))
            } else if let median = street.medianPpm, let townPpm = town.ppm, townPpm > 0 {
                detailLine(tr("\(Fmt.pct((median / townPpm - 1) * 100)) vs the town median \(Fmt.ppm(townPpm)) (\(snapshot.meta.latestFullYear)) — computed here, and the periods may differ",
                              "\(Fmt.pct((median / townPpm - 1) * 100)) מול חציון היישוב \(Fmt.ppm(townPpm)) (\(snapshot.meta.latestFullYear)) — חושב כאן, והתקופות עשויות להיות שונות"))
            }
            if let period = street.period ?? file.period {
                detailLine(tr("Sales window: \(period)", "חלון מכירות: \(period)"))
            }
            // The file's own caption when it sent one (English);
            // the Hebrew is the same statement, not a summary.
            detailLine(AppLanguage.isHebrew
                       ? "כל קו מותאם דרך מרכזי חלקות המכירה (הנקודות); זה לא קו מרכז רחוב מדוד, והוא נשבר על פערים ארוכים בלי מכירות. הצבע המלא הוא חציון הרחוב על כל הרחוב, לא מחירים לפי מקטע."
                       : (file.captionLine
                          ?? "Each line is fitted through the centres of the sale parcels (the dots); it is not a surveyed street centreline and it breaks across long gaps with no sales.")
                          + " The solid colour is the street median applied to the whole street, not segment-by-segment prices.")
            if let premiumHood = street.premiumHoodPct, let hood = street.hood {
                detailLine(tr("Premium \(Fmt.pct(premiumHood)) over the \(hood) median, as published in the file",
                              "פרמיה \(Fmt.pct(premiumHood)) מעל חציון \(hood), כפי שפורסם בקובץ"))
            }
            if !street.recent.isEmpty {
                detailLine(tr("Most recent sales behind the median:",
                              "המכירות האחרונות מאחורי החציון:"))
                ForEach(Array(street.recent.prefix(5).enumerated()), id: \.offset) { _, sale in
                    detailLine(recentLine(sale))
                }
            }
            if street.dots.isEmpty {
                detailLine(tr("No individual sale dots in the file for this street.",
                              "אין נקודות מכירה בודדות בקובץ לרחוב זה."))
            }
        }
        .padding(12)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .accessibilityElement(children: .combine)
    }

    private func recentLine(_ sale: RecentSale) -> String {
        var parts: [String] = []
        if let date = sale.date { parts.append(Fmt.dealsThrough(date)) }
        if let address = sale.address { parts.append(address) }
        if let rooms = sale.rooms {
            parts.append(tr("\(rooms.formatted(.number.precision(.fractionLength(0...1)).locale(AppLanguage.locale))) rooms",
                            "\(rooms.formatted(.number.precision(.fractionLength(0...1)).locale(AppLanguage.locale))) חדרים"))
        }
        if let area = sale.areaM2 { parts.append(Fmt.area(area)) }
        if let amount = sale.amount { parts.append(Fmt.ils(amount)) }
        if let ppm = sale.ppm { parts.append(Fmt.ppm(ppm)) }
        return "· " + parts.joined(separator: " · ")
    }

    private func detailLine(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(Theme.ink2)
    }

    // MARK: Shared pieces

    private func heatChip(_ heat: UInt32) -> some View {
        RoundedRectangle(cornerRadius: 4)
            .fill(Color(hex: heat))
            .frame(width: 22, height: 14)
            .accessibilityHidden(true)
    }

    private func heatRow(rank: Int, name: String, heat: UInt32,
                         value: String, detail: String) -> some View {
        HStack(spacing: 10) {
            Text("\(rank)").font(.headline).monospacedDigit()
                .foregroundStyle(Theme.ink2)
                .frame(minWidth: 28, alignment: .trailing)
            heatChip(heat)
            VStack(alignment: .leading, spacing: 2) {
                Text(name).font(.headline).lineLimit(1).minimumScaleFactor(0.8)
                if !detail.isEmpty {
                    Text(detail).font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                }
            }
            Spacer()
            Text(value).font(.headline).monospacedDigit().lineLimit(1)
        }
        .padding(.vertical, 6)
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Rank \(rank), \(name), \(value). \(detail)",
                               "דירוג \(rank), \(name), \(value). \(detail)"))
    }

    private func townArea(span: Double) -> MapArea {
        MapArea(lat: town.lat ?? 32.08, lon: town.lon ?? 34.78,
                latSpan: span, lonSpan: span)
    }

    /// Zoom to a set of [lon, lat] points, nudged so picking the
    /// same street/hood again after panning still recentres
    /// (the kit ignores a focus equal to the last one).
    private func focusArea(points: [[Double]]) -> MapArea? {
        let coordinates = points.compactMap { point -> CLLocationCoordinate2D? in
            guard point.count >= 2 else { return nil }
            return CLLocationCoordinate2D(latitude: point[1], longitude: point[0])
        }
        guard var area = MapArea.fitting(coordinates, padding: 1.4) else { return nil }
        focusCount += 1
        let nudge = Double(focusCount % 2) * 0.0001
        area.latSpan = max(area.latSpan, 0.008) + nudge
        area.lonSpan = max(area.lonSpan, 0.008) + nudge
        return area
    }
}
