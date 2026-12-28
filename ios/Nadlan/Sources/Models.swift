import Foundation
import ZiondataKit

/// Bundled snapshot of the nadlan2 static data (`apps/nadlan2/data/*.json`,
/// copied by `tools/copy-data.sh`). Nothing is fetched: the app shows the
/// snapshot's own `dealsThrough` date wherever a figure appears, so a stale
/// bundle can never look live.
struct Meta: Decodable, Sendable {
    struct Hedonic: Decodable, Sendable {
        struct Coefficients: Decodable, Sendable {
            let areaElasticity: Double
            let extraRoomPct: Double
            let perDecadeOlderPct: Double
            let newOrPlannedPct: Double
        }
        let r2: Double
        let r2From2022: Double
        let nDeals: Int
        let coefficients: Coefficients
        let plainLanguage: [String]
        let note: String
    }
    let latestFullYear: Int
    let ytdYear: Int
    /// Last day covered by the deal records, e.g. "2026-09-17".
    let dealsThrough: String
    let townsWithPrices: Int
    let townsReliableFullYear: Int
    let hedonic: Hedonic
}

struct Town: Decodable, Sendable, Identifiable, Hashable {
    let code: Int
    let he: String
    let en: String?
    let district: String?
    let districtEn: String?
    let lat: Double?
    let lon: Double?
    let latestYear: Int
    /// Year the headline figures below are for. Only `latestFullYear` counts
    /// as current; older years are shown labelled with their year.
    let ppmYear: Int
    let ppm: Double?
    let price: Double?
    let area: Double?
    let p25Ppm: Double?
    let p75Ppm: Double?
    let cleanSales: Double?
    /// At least 5 clean sales in `ppmYear` (the nadlan2 rule).
    let reliable: Bool
    let chg1Y: Double?
    let chg5Y: Double?
    let baseCleanSales: Double?
    let baseArea: Double?
    let baseReliable: Bool
    /// Five-year change is like-for-like: both years reliable with 20+ sales,
    /// neither typical home plot-sized, typical size not shifting much.
    let chg5YComparable: Bool
    /// Typical sale over 250 m²: ₪/m² is not comparable with apartment towns.
    let largeHomes: Bool
    let ytdPpm: Double?

    var id: Int { code }
    var name: String { AppLanguage.isHebrew ? he : (en ?? he) }
    var otherName: String? {
        let other = AppLanguage.isHebrew ? en : he
        return other == name ? nil : other
    }
    var districtName: String? { AppLanguage.isHebrew ? district : (districtEn ?? district) }

    /// Forgiving name search: Hebrew final letters, doubled letters
    /// (הרצליה for הרצלייה), hyphens, spaces and apostrophes all match.
    func matches(searchQuery query: String) -> Bool {
        let needle = SearchText.normalized(query)
        if needle.isEmpty { return true }
        return SearchText.normalized(he).contains(needle)
            || SearchText.normalized(en ?? "").contains(needle)
    }
}

enum SearchText {
    static func normalized(_ text: String) -> String {
        let finals: [Character: Character] = ["ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ", "ך": "כ"]
        var result = ""
        for character in text.lowercased() {
            let mapped = finals[character] ?? character
            if mapped.isWhitespace || "-'׳״".contains(mapped) { continue }
            if result.last == mapped { continue }
            result.append(mapped)
        }
        return result
    }
}

/// One year of a town's history: `[year, median ₪/m², median price,
/// clean sales, reliable, median area]`, as nadlan2's `series.json` packs it.
struct YearRow: Decodable, Sendable, Identifiable, Equatable {
    let year: Int
    let ppm: Double?
    let price: Double?
    let cleanSales: Double?
    let reliable: Bool
    let area: Double?
    var id: Int { year }

    init(year: Int, ppm: Double?, price: Double?, cleanSales: Double?, reliable: Bool, area: Double?) {
        self.year = year
        self.ppm = ppm
        self.price = price
        self.cleanSales = cleanSales
        self.reliable = reliable
        self.area = area
    }

    init(from decoder: Decoder) throws {
        var row = try decoder.unkeyedContainer()
        year = try row.decode(Int.self)
        ppm = try row.decodeIfPresent(Double.self)
        price = try row.decodeIfPresent(Double.self)
        cleanSales = try row.decodeIfPresent(Double.self)
        reliable = try row.decode(Bool.self)
        area = try row.decodeIfPresent(Double.self)
    }
}

struct National: Decodable, Sendable {
    struct Row: Decodable, Sendable, Identifiable {
        let year: Int
        let cleanSales: Double?
        let medianPrice: Double?
        let medianPpm: Double?
        let medianArea: Double?
        let reliable: Bool
        var id: Int { year }
    }
    let series: [Row]
}

/// Reliability gates, matching the OG site (nadlan_prices/deals.py
/// MIN_DEALS): a town figure is ranked, coloured or estimated from
/// only with at least 30 clean sales in the year; a per-room-size
/// figure needs at least 10. Below-gate towns are not hidden: they
/// stay findable, grey on the map, labelled with their sales count.
/// Two OG exceptions are kept as OG has them: history lines plot
/// years with at least 5 sales (longrun.py), and a neighbourhood
/// median is shown from 5 sales with its count always beside it
/// (OG ranks neighbourhoods by their town's gate, and its own hood
/// table sorts by sales, not price).
enum Gate {
    static let townSales = 30
    static let roomSales = 10
    static let hoodSales = 5
    static let historySales = 5
}

/// Average rent for a town, from nadlan2's `rent.json` (Tax Authority
/// figures as processed by the pipeline): average monthly rent over
/// the last 12 months in the snapshot, its change on the year
/// before, averages by room count where published, and rental yield.
/// No sales count is published with it, so none is invented; the
/// town's own 30-sale gate decides whether it is ranked/coloured.
struct RentInfo: Decodable, Sendable {
    let rent: Double?
    let rentChg: Double?
    let rooms: [String: Double]
    let yield: Double?
}

/// One room-size band for a town in the latest full year, from
/// nadlan2's `rooms.json`: `[band, sales, median price, median
/// ₪/m², median area]`. A band is only written with at least
/// `Gate.roomSales` sales, as OG requires per apartment size.
struct RoomBand: Decodable, Sendable, Identifiable {
    let band: Int
    let sales: Int
    let medianPrice: Double
    let medianPpm: Double
    let medianArea: Double
    var id: Int { band }

    init(from decoder: Decoder) throws {
        var row = try decoder.unkeyedContainer()
        band = try row.decode(Int.self)
        sales = try row.decode(Int.self)
        medianPrice = try row.decode(Double.self)
        medianPpm = try row.decode(Double.self)
        medianArea = try row.decode(Double.self)
    }
}

/// One quarter of a town's recent sales, from nadlan2's
/// `quarters.json`: `[quarter index, sales, median ₪/m²]`, written
/// only with at least 10 sales. The newest quarter is partial: it
/// runs only to `dealsThrough`.
struct QuarterRow: Decodable, Sendable, Identifiable {
    let index: Int
    let sales: Int
    let medianPpm: Double
    var id: Int { index }

    init(from decoder: Decoder) throws {
        var row = try decoder.unkeyedContainer()
        index = try row.decode(Int.self)
        sales = try row.decode(Int.self)
        medianPpm = try row.decode(Double.self)
    }
}

/// Neighbourhood extras from nadlan2's `hood_extra.json`: average
/// monthly rent where the pipeline matched one, and OpenStreetMap
/// amenity counts within 1 km / 3 km of the outline's centre
/// (straight-line, incomplete — labelled as such wherever shown).
struct HoodExtra: Decodable, Sendable {
    let rent: Double?
    let amen: [String: [Int]]
}

/// One neighbourhood outline with its last-12-months median, from
/// nadlan2's `hoods.geojson`. The raw `ppm` exists even for a single
/// sale (the bundled file's wildest is ₪258,844/m² on 1 sale), so it is never
/// shown directly: `headlinePpm` applies the at-least-5-sales rule,
/// and a hood below it is grey with no figure, exactly as the
/// website's method page already promises. The sales count is
/// always shown beside the figure, with a caution under 30.
struct Hood: Sendable, Identifiable, Hashable {
    let id: String
    let townCode: Int
    let townHe: String
    let townEn: String?
    let name: String
    let ppm: Double?
    let deals: Int
    let parts: [MapPolygonPart]
    var rent: Double?
    var amenities: [String: [Int]] = [:]

    static let minSales = Gate.hoodSales
    var reliable: Bool { deals >= Self.minSales && ppm != nil }
    var headlinePpm: Double? { reliable ? ppm : nil }

    static func == (a: Hood, b: Hood) -> Bool { a.id == b.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }
}

/// Minimal GeoJSON FeatureCollection reader for the two bundled shape
/// files. Geometry is Polygon or MultiPolygon; anything else is
/// skipped rather than failing the whole snapshot.
enum GeoJSON {
    struct Feature<Props: Decodable>: Decodable {
        let properties: Props
        let geometry: Geometry?
    }
    struct Collection<Props: Decodable>: Decodable {
        let features: [Feature<Props>]
    }
    struct Geometry: Decodable {
        let type: String
        let polygon: [[[Double]]]?
        let multiPolygon: [[[[Double]]]]?

        enum CodingKeys: String, CodingKey { case type, coordinates }
        init(from decoder: Decoder) throws {
            let box = try decoder.container(keyedBy: CodingKeys.self)
            type = try box.decode(String.self, forKey: .type)
            if type == "Polygon" {
                polygon = try box.decode([[[Double]]].self, forKey: .coordinates)
                multiPolygon = nil
            } else if type == "MultiPolygon" {
                polygon = nil
                multiPolygon = try box.decode([[[[Double]]]].self, forKey: .coordinates)
            } else {
                polygon = nil
                multiPolygon = nil
            }
        }
        var parts: [MapPolygonPart] {
            if let polygon, !polygon.isEmpty {
                return [MapPolygonPart(outer: polygon[0], holes: Array(polygon.dropFirst()))]
            }
            return (multiPolygon ?? []).compactMap { rings in
                rings.isEmpty ? nil
                    : MapPolygonPart(outer: rings[0], holes: Array(rings.dropFirst()))
            }
        }
    }
    struct TownProps: Decodable { let code: Int }
    struct HoodProps: Decodable {
        let id: String
        let code: Int
        let town: String
        let townEn: String?
        let hood: String
        let ppm: Double?
        let deals: Int
    }
}

/// What the map is coloured by, as OG's colour metric picker.
/// Level metrics (price, rent, yield) use OG's sand→navy ramp;
/// change uses OG's diverging blue→rust ramp. A town is coloured
/// only when it passes the 30-sale gate and has a figure for the
/// metric; otherwise it is OG grey, labelled in the legend.
enum MapMetric: String, CaseIterable, Sendable {
    case ppm, change1y, rent, yield

    var label: String {
        switch self {
        case .ppm: return tr("₪/m²", "₪/מ\"ר")
        case .change1y: return tr("1y change", "שינוי שנתי")
        case .rent: return tr("Rent", "שכירות")
        case .yield: return tr("Yield", "תשואה")
        }
    }

    var diverging: Bool { self == .change1y }

    func value(of town: Town, in snapshot: Snapshot) -> Double? {
        guard snapshot.passesGate(town) else { return nil }
        switch self {
        case .ppm: return town.largeHomes ? nil : town.ppm
        case .change1y: return town.largeHomes ? nil : snapshot.change1y(of: town)
        case .rent: return snapshot.rent(of: town)?.rent
        case .yield: return snapshot.rent(of: town)?.yield
        }
    }

    func format(_ value: Double) -> String {
        switch self {
        case .ppm: return Fmt.ppm(value)
        case .change1y: return Fmt.pct(value)
        case .rent: return Fmt.ils(value) + tr("/mo", "/חודש")
        case .yield:
            return value.formatted(.number.precision(.fractionLength(0...1))
                .locale(AppLanguage.locale)) + "%"
        }
    }

    func scale(in snapshot: Snapshot) -> (lo: Double, hi: Double)? {
        Ramp.scale(of: snapshot.ranked.compactMap { value(of: $0, in: snapshot) },
                   diverging: diverging)
    }

    func colouredCount(in snapshot: Snapshot) -> Int {
        snapshot.ranked.filter { value(of: $0, in: snapshot) != nil }.count
    }
}

/// The whole snapshot, decoded once from the bundle.
struct Snapshot: Sendable {
    let meta: Meta
    let towns: [Town]
    let series: [String: [YearRow]]
    let national: [National.Row]
    /// Town outlines by town code (876 of 982 towns), from nadlan2's
    /// `town_shapes.geojson`. Empty if the file is missing: the map
    /// then falls back to dots instead of failing to load.
    var townShapes: [Int: [MapPolygonPart]] = [:]
    /// Neighbourhood outlines (1,352 across 105 towns).
    var hoods: [Hood] = []
    /// Average rent/yield by town code (180 towns), from rent.json.
    var rent: [Int: RentInfo] = [:]
    /// Room-size bands by town code (112 towns), from rooms.json.
    var roomBands: [Int: [RoomBand]] = [:]
    var roomBandYear: Int?
    /// Recent quarters by town code (189 towns), from quarters.json.
    var quarters: [Int: [QuarterRow]] = [:]
    var quarterLabels: [String] = []
    var quartersPartialLast = false

    func rent(of town: Town) -> RentInfo? { rent[town.code] }
    func roomBands(of town: Town) -> [RoomBand] {
        (roomBands[town.code] ?? []).filter { $0.sales >= Gate.roomSales }
            .sorted { $0.band < $1.band }
    }
    func quarters(of town: Town) -> [QuarterRow] {
        (quarters[town.code] ?? []).filter { $0.sales >= Gate.roomSales }
            .sorted { $0.index < $1.index }
    }
    func quarterLabel(_ row: QuarterRow) -> String {
        quarterLabels.indices.contains(row.index) ? quarterLabels[row.index] : ""
    }

    /// Neighbourhoods most-sales first, as OG's hood table sorts:
    /// a dearest-first list would rank medians resting on a handful
    /// of sales. The figure and its count still show per hood.
    func hoods(of town: Town) -> [Hood] {
        hoods.filter { $0.townCode == town.code }
            .sorted {
                $0.deals != $1.deals ? $0.deals > $1.deals
                    : ($0.headlinePpm ?? -1) > ($1.headlinePpm ?? -1)
            }
    }

    /// The one colour scale behind the town polygons, the fallback
    /// dots and the legend, so they can never disagree. Only
    /// gate-passing towns are coloured; large-homes towns are grey
    /// and excluded, as their ₪/m² is not comparable and must not
    /// stretch the scale for apartment towns.
    var mapScale: (lo: Double, hi: Double)? {
        Ramp.scale(of: ranked.filter { !$0.largeHomes }.compactMap(\.ppm))
    }

    var byCode: [Int: Town] { Dictionary(towns.map { ($0.code, $0) }, uniquingKeysWith: { a, _ in a }) }

    /// Towns with at least 5 clean sales in the latest full year
    /// (the snapshot's `reliable` flag). Their figure is shown for
    /// reference, labelled; ranking/colouring needs the 30 gate.
    var current: [Town] {
        towns.filter { $0.reliable && $0.ppmYear == meta.latestFullYear && $0.ppm != nil }
    }

    /// Towns passing the OG 30-sale gate in the latest full year:
    /// the only towns ranked, coloured on the map, or estimated
    /// from their own median.
    var ranked: [Town] { current.filter { passesGate($0) } }

    /// Current towns below the gate (5–29 sales): labelled, grey,
    /// unranked — never silently dropped.
    var belowGate: [Town] { current.filter { !passesGate($0) } }

    func passesGate(_ town: Town) -> Bool {
        town.ppmYear == meta.latestFullYear && town.ppm != nil
            && (town.cleanSales ?? 0) >= Double(Gate.townSales)
    }

    func isBelowGate(_ town: Town) -> Bool {
        town.reliable && town.ppmYear == meta.latestFullYear && town.ppm != nil
            && !passesGate(town)
    }

    var nationalLatest: National.Row? { national.first { $0.year == meta.latestFullYear } }

    /// Position by ₪/m² among comparable ranked towns (gate-passing,
    /// large-homes towns excluded because their ₪/m² is not
    /// comparable), dearest first. Nil when the town is not in that
    /// set — a below-gate town never gets a rank number.
    func ppmRank(of town: Town) -> (rank: Int, of: Int)? {
        let ranked = ranked.filter { !$0.largeHomes }
            .sorted { ($0.ppm ?? 0) > ($1.ppm ?? 0) }
        guard let index = ranked.firstIndex(where: { $0.code == town.code }) else { return nil }
        return (index + 1, ranked.count)
    }

    func years(of town: Town) -> [YearRow] { series[String(town.code)] ?? [] }

    func yearRow(of town: Town, year: Int) -> YearRow? {
        years(of: town).first { $0.year == year }
    }

    /// A change is shown only when both years behind it pass the
    /// 30-sale gate. `chg1Y` alone is not enough: it is computed
    /// whenever both medians exist, so a town can carry a wild
    /// percentage off a handful of sales. The five-year figure must
    /// also be comparable (similar typical home size).
    func change1y(of town: Town) -> Double? {
        guard passesGate(town), let change = town.chg1Y,
              (yearRow(of: town, year: meta.latestFullYear - 1)?.cleanSales ?? 0)
                >= Double(Gate.townSales)
        else { return nil }
        return change
    }

    func change5y(of town: Town) -> Double? {
        guard passesGate(town), town.chg5YComparable,
              (town.baseCleanSales ?? 0) >= Double(Gate.townSales)
        else { return nil }
        return town.chg5Y
    }

    /// Why a change is hidden, in plain words, or nil when it is shown.
    func changeNote(of town: Town) -> String? {
        if change1y(of: town) != nil && change5y(of: town) != nil { return nil }
        if town.ppmYear > meta.latestFullYear {
            return tr("No change is shown: the latest figure here is the partial year \(town.ppmYear) with few sales, not a full year.",
                      "לא מוצג שינוי: הנתון האחרון כאן הוא השנה החלקית \(town.ppmYear) עם מעט מכירות, לא שנה מלאה.")
        }
        if town.ppmYear != meta.latestFullYear {
            return tr("No change is shown: the latest figure here is from \(town.ppmYear), not \(meta.latestFullYear).",
                      "לא מוצג שינוי: הנתון האחרון כאן הוא מ־\(town.ppmYear), לא מ־\(meta.latestFullYear).")
        }
        if !passesGate(town) {
            return tr("No change is shown: fewer than \(Gate.townSales) clean sales in \(meta.latestFullYear) (\(Fmt.count(town.cleanSales))), so a percentage would swing on a handful of sales.",
                      "לא מוצג שינוי: פחות מ־\(Gate.townSales) מכירות נקיות ב־\(meta.latestFullYear) (\(Fmt.count(town.cleanSales))), ואחוז היה מתנדנד על קומץ מכירות.")
        }
        return tr("A change is shown only when both years have at least \(Gate.townSales) clean sales (five years: also a similar typical home size). This town does not meet that for every change.",
                  "שינוי מוצג רק כששתי השנים עם \(Gate.townSales) מכירות נקיות לפחות (חמש שנים: גם גודל דירה טיפוסי דומה). היישוב הזה לא עומד בכך בכל שינוי.")
    }

    /// How to describe the headline figure's age, or nil for a reliable
    /// latest-full-year figure. A partial-year figure is the newest but
    /// thinnest one; it must not be called old.
    func figureAgeNote(of town: Town) -> String? {
        if town.ppmYear > meta.latestFullYear {
            return tr("partial year, few sales — for reference only, not ranked",
                      "שנה חלקית, מעט מכירות — לעיון בלבד, לא מדורג")
        }
        if town.ppmYear != meta.latestFullYear {
            return tr("not the latest full year — treat as old", "לא השנה המלאה האחרונה — נתון ישן")
        }
        if isBelowGate(town) {
            return tr("fewer than \(Gate.townSales) sales — below the ranking gate, for reference only, not ranked or coloured",
                      "פחות מ־\(Gate.townSales) מכירות — מתחת לסף הדירוג, לעיון בלבד, לא מדורג ולא צבוע")
        }
        if !town.reliable {
            return tr("few sales — for reference only, not ranked",
                      "מעט מכירות — לעיון בלבד, לא מדורג")
        }
        return nil
    }

    /// Year-to-date ₪/m², only when the partial year itself passes
    /// the 30-sale gate.
    func ytdPpm(of town: Town) -> Double? {
        guard let ppm = town.ytdPpm,
              (yearRow(of: town, year: meta.ytdYear)?.cleanSales ?? 0)
                >= Double(Gate.townSales)
        else { return nil }
        return ppm
    }

    /// Map polygons, back to front: grey towns with no gate-passing
    /// figure for the metric (drawn, not omitted, so the map is
    /// Israel-shaped and a tap still answers honestly), grey
    /// large-homes towns in the ₪/m² views, coloured gate-passing
    /// towns, then the selected town's neighbourhoods on top in the
    /// ₪/m² view. Colours, alphas and strokes are OG's: sand→navy
    /// (blue→rust for change) at alpha 215/255, grey (196,201,204)
    /// at 120/255, white stroke alpha 200/255. The selected ring
    /// stays pale instead of OG's dark navy: this app's basemap is
    /// dark (the nadlan2 template look), where OG's ring would
    /// vanish. Hood colours scale within the town over hoods with a
    /// figure only. `showHoods` is the city-zoom gate.
    func mapPolygons(selectedTown: Town?, selectedHood: Hood?,
                     showHoods: Bool = true, metric: MapMetric = .ppm) -> [MapPolygon] {
        let scale = metric.scale(in: self)
        var polygons: [MapPolygon] = []
        for town in towns {
            guard let parts = townShapes[town.code], !parts.isEmpty else { continue }
            let style: MapShapeStyle
            if let value = metric.value(of: town, in: self), let scale {
                style = MapShapeStyle(
                    fill: Ramp.color(value: value, scale: scale, diverging: metric.diverging),
                    fillAlpha: 215.0 / 255, stroke: 0xFFFFFF, strokeAlpha: 200.0 / 255,
                    lineWidth: 0.6, selectedStroke: 0xECE8DF)
            } else if town.largeHomes && passesGate(town)
                        && (metric == .ppm || metric == .change1y) {
                // Distinct from no-figure grey: a figure exists, it
                // is just not comparable with apartment towns.
                style = MapShapeStyle(fill: 0x8A8A8A, fillAlpha: 0.75,
                                      stroke: 0xFFFFFF, strokeAlpha: 200.0 / 255,
                                      lineWidth: 0.6, selectedStroke: 0xECE8DF)
            } else {
                style = MapShapeStyle(fill: Ramp.grey, fillAlpha: 120.0 / 255,
                                      stroke: 0xFFFFFF, strokeAlpha: 200.0 / 255,
                                      lineWidth: 0.6, selectedStroke: 0xECE8DF)
            }
            polygons.append(MapPolygon(id: "town:\(town.code)", parts: parts, style: style,
                                       selected: town.code == selectedTown?.code))
        }
        if showHoods, metric == .ppm, let selectedTown {
            let townHoods = hoods(of: selectedTown)
            let hoodScale = Ramp.scale(of: townHoods.compactMap(\.headlinePpm))
            for hood in townHoods where !hood.parts.isEmpty {
                let style: MapShapeStyle
                if let ppm = hood.headlinePpm, let hoodScale {
                    style = MapShapeStyle(fill: Ramp.color(value: ppm, scale: hoodScale),
                                          fillAlpha: 215.0 / 255, stroke: 0xFFFFFF,
                                          strokeAlpha: 200.0 / 255, lineWidth: 0.4,
                                          selectedStroke: 0xECE8DF)
                } else {
                    style = MapShapeStyle(fill: Ramp.grey, fillAlpha: 120.0 / 255,
                                          stroke: 0xFFFFFF, strokeAlpha: 200.0 / 255,
                                          lineWidth: 0.4, selectedStroke: 0xECE8DF)
                }
                polygons.append(MapPolygon(id: "hood:\(hood.id)", parts: hood.parts,
                                           style: style, selected: hood.id == selectedHood?.id))
            }
        }
        return polygons
    }

    static func load(bundle: Bundle = .main) throws -> Snapshot {
        func decode<T: Decodable>(_ type: T.Type, _ name: String) throws -> T {
            guard let url = bundle.url(forResource: name, withExtension: "json") else {
                throw APIError(tr("The bundled data file \(name).json is missing.",
                                  "קובץ הנתונים \(name).json חסר בחבילה."))
            }
            return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
        }
        var snapshot = Snapshot(meta: try decode(Meta.self, "meta"),
                                towns: try decode([Town].self, "towns"),
                                series: try decode([String: [YearRow]].self, "series"),
                                national: try decode(National.self, "national").series)
        // Shapes are an enhancement, not the figures: a missing or
        // unreadable shape file leaves a dot map, never a dead app.
        if let url = bundle.url(forResource: "town_shapes", withExtension: "geojson"),
           let data = try? Data(contentsOf: url),
           let shapes = try? APIClient.decoder().decode(
               GeoJSON.Collection<GeoJSON.TownProps>.self, from: data) {
            for feature in shapes.features {
                let parts = feature.geometry?.parts ?? []
                if !parts.isEmpty { snapshot.townShapes[feature.properties.code] = parts }
            }
        }
        if let url = bundle.url(forResource: "hoods", withExtension: "geojson"),
           let data = try? Data(contentsOf: url),
           let collection = try? APIClient.decoder().decode(
               GeoJSON.Collection<GeoJSON.HoodProps>.self, from: data) {
            snapshot.hoods = collection.features.compactMap { feature in
                let parts = feature.geometry?.parts ?? []
                guard !parts.isEmpty else { return nil }
                let p = feature.properties
                return Hood(id: p.id, townCode: p.code, townHe: p.town,
                            townEn: p.townEn, name: p.hood, ppm: p.ppm,
                            deals: p.deals, parts: parts)
            }
        }
        // Rent, rooms, quarters and hood extras are enhancements in
        // the same way: missing or unreadable leaves those sections
        // out, never a dead app and never an invented figure.
        func optional<T: Decodable>(_ type: T.Type, _ name: String) -> T? {
            guard let url = bundle.url(forResource: name, withExtension: "json"),
                  let data = try? Data(contentsOf: url) else { return nil }
            return try? APIClient.decoder().decode(T.self, from: data)
        }
        struct RentFile: Decodable { let towns: [String: RentInfo] }
        if let file = optional(RentFile.self, "rent") {
            snapshot.rent = Dictionary(file.towns.compactMap { key, value in Int(key).map { ($0, value) } },
                           uniquingKeysWith: { first, _ in first })
        }
        struct RoomsFile: Decodable { let year: Int; let towns: [String: [RoomBand]] }
        if let file = optional(RoomsFile.self, "rooms") {
            snapshot.roomBandYear = file.year
            snapshot.roomBands = Dictionary(file.towns.compactMap { key, value in Int(key).map { ($0, value) } },
                           uniquingKeysWith: { first, _ in first })
        }
        struct QuartersFile: Decodable {
            let quarters: [String]
            let partialLastQuarter: Bool
            let towns: [String: [QuarterRow]]
        }
        if let file = optional(QuartersFile.self, "quarters") {
            snapshot.quarterLabels = file.quarters
            snapshot.quartersPartialLast = file.partialLastQuarter
            snapshot.quarters = Dictionary(file.towns.compactMap { key, value in Int(key).map { ($0, value) } },
                           uniquingKeysWith: { first, _ in first })
        }
        struct HoodExtraFile: Decodable { let hoods: [String: HoodExtra] }
        if let file = optional(HoodExtraFile.self, "hood_extra") {
            for index in snapshot.hoods.indices {
                if let extra = file.hoods[snapshot.hoods[index].id] {
                    snapshot.hoods[index].rent = extra.rent
                    snapshot.hoods[index].amenities = extra.amen
                }
            }
        }
        return snapshot
    }
}

/// The nadlan2 estimator, unchanged: town median ₪/m² at its typical size,
/// scaled by area elasticity, age and new-build coefficients. A town without
/// a reliable current figure falls back to the national median, labelled.
struct Estimate: Equatable, Sendable {
    let mid: Double
    let low: Double
    let high: Double
    let basePpm: Double
    let typicalArea: Double
    let areaFactor: Double
    let ageFactor: Double
    let newFactor: Double
    let usesTown: Bool
    /// True only when low/high really are the town's 25th–75th percentile.
    /// On the national fallback (or missing percentiles) the range is a
    /// flat ×0.80/×1.25 around the estimate and must be labelled as such.
    let rangeIsTownPercentiles: Bool

    static func make(snapshot: Snapshot, town: Town, area: Double, builtYear: Int?, isNew: Bool) -> Estimate? {
        guard let national = snapshot.nationalLatest, let nationalPpm = national.medianPpm else { return nil }
        let co = snapshot.meta.hedonic.coefficients
        // Only a gate-passing town is estimated from its own median;
        // below 30 sales the national median is used and labelled.
        let usesTown = snapshot.passesGate(town)
        let base = usesTown ? town.ppm! : nationalPpm
        let typical = town.area ?? national.medianArea ?? 100
        let size = min(max(area, 20), 400)
        let areaFactor = pow(size / typical, co.areaElasticity)
        let ageYears = builtYear.map { min(max(snapshot.meta.ytdYear - $0, 0), 60) } ?? 0
        let ageFactor = pow(1 + co.perDecadeOlderPct / 100, Double(ageYears) / 10)
        let newFactor = isNew ? 1 + co.newOrPlannedPct / 100 : 1
        let mid = base * typical * areaFactor * ageFactor * newFactor
        let rangeIsTownPercentiles = usesTown && town.p25Ppm != nil && town.p75Ppm != nil
        let lowRatio = rangeIsTownPercentiles ? town.p25Ppm! / town.ppm! : 0.8
        let highRatio = rangeIsTownPercentiles ? town.p75Ppm! / town.ppm! : 1.25
        func rounded(_ value: Double) -> Double { (value / 1000).rounded() * 1000 }
        return Estimate(mid: rounded(mid), low: rounded(mid * lowRatio), high: rounded(mid * highRatio),
                        basePpm: base, typicalArea: typical, areaFactor: areaFactor,
                        ageFactor: ageFactor, newFactor: newFactor, usesTown: usesTown,
                        rangeIsTownPercentiles: rangeIsTownPercentiles)
    }
}

/// The optional year-built field, parsed honestly: empty means none given,
/// a year outside 1900...latestYear (or half-typed) is invalid and must be
/// flagged, never silently treated as "no build year given".
enum BuiltYearInput: Equatable, Sendable {
    case none
    case year(Int)
    case invalid

    static func parse(_ text: String, latestYear: Int) -> BuiltYearInput {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty { return .none }
        guard trimmed.count == 4, let year = Int(trimmed),
              (1900...latestYear).contains(year) else { return .invalid }
        return .year(year)
    }

    var year: Int? {
        if case let .year(year) = self { return year }
        return nil
    }
}

/// Split sorted years into contiguous runs, so a chart line breaks across
/// missing or unreliable years instead of implying continuity.
func contiguousYearSegments(_ years: [Int]) -> [[Int]] {
    var segments: [[Int]] = []
    for year in years.sorted() {
        if let last = segments.last?.last, year == last + 1 {
            segments[segments.count - 1].append(year)
        } else if segments.last?.last != year {
            segments.append([year])
        }
    }
    return segments
}

enum Fmt {
    /// Whole shekels, as the website shows prices (no agorot).
    static func ils(_ value: Double?) -> String {
        guard let value else { return "–" }
        return "₪" + Int(value.rounded()).formatted(.number.locale(AppLanguage.locale))
    }

    static func ppm(_ value: Double?) -> String {
        guard let value else { return "–" }
        return ils(value) + tr("/m²", "/מ\"ר")
    }

    static func count(_ value: Double?) -> String {
        guard let value else { return "–" }
        return Int(value.rounded()).formatted(.number.locale(AppLanguage.locale))
    }

    static func area(_ value: Double?) -> String {
        guard let value else { return "–" }
        return count(value) + tr(" m²", " מ\"ר")
    }

    static func pct(_ value: Double?) -> String {
        guard let value else { return "–" }
        let sign = value > 0 ? "+" : ""
        return sign + value.formatted(.number.precision(.fractionLength(0...1)).locale(AppLanguage.locale)) + "%"
    }

    /// Whole days from the records-to date until `now`, or nil when
    /// the date does not parse. The snapshot ages until an app update
    /// ships, so its age is shown, not left to guesswork.
    static func snapshotAgeDays(dealsThrough iso: String, now: Date = Date()) -> Int? {
        let parser = DateFormatter()
        parser.locale = Locale(identifier: "en_US_POSIX")
        parser.dateFormat = "yyyy-MM-dd"
        guard let date = parser.date(from: iso) else { return nil }
        return max(0, Calendar.current.dateComponents([.day], from: date, to: now).day ?? 0)
    }

    /// "17 Sep 2026" from the snapshot's ISO date; the raw text if unparsable.
    static func dealsThrough(_ iso: String) -> String {
        let parser = DateFormatter()
        parser.locale = Locale(identifier: "en_US_POSIX")
        parser.dateFormat = "yyyy-MM-dd"
        guard let date = parser.date(from: iso) else { return iso }
        let out = DateFormatter()
        out.locale = AppLanguage.locale
        out.dateStyle = .medium
        out.timeStyle = .none
        return out.string(from: date)
    }
}

/// OG colour ramps (nadlan_prices/colors.py), replacing the
/// nadlan2 teal ramp: level metrics run pale sand (low) to deep
/// navy (high); change runs blue (falling) through pale to rust
/// (rising). The domain is the 5th–95th percentile of the values
/// shown, one domain shared by polygons, dots and legend, exactly
/// as OG computes it; the diverging domain is symmetric. Grey is
/// OG's no-figure grey.
enum Ramp {
    static let stops: [UInt32] = [0xF4D579, 0x8CC189, 0x2F9CA1, 0x1F649A, 0x1C2763]
    static let divergingStops: [UInt32] = [0x1F5FA8, 0x86B2D6, 0xDEDBD0, 0xE49862, 0xA83E18]
    static let grey: UInt32 = 0xC4C9CC
    /// OG's sequential teal, used as the app accent on the dark
    /// template theme instead of the old nadlan2 teal.
    static let accent: UInt32 = 0x2F9CA1

    /// Nil when there is nothing to scale: an empty snapshot must
    /// show an empty state, never an invented legend.
    static func scale(of values: [Double], diverging: Bool = false) -> (lo: Double, hi: Double)? {
        let sorted = values.filter { $0.isFinite }.sorted()
        guard let first = sorted.first, let last = sorted.last else { return nil }
        guard sorted.count > 2 else {
            return diverging ? (-max(abs(first), abs(last)), max(abs(first), abs(last)))
                             : (first, last)
        }
        func quantile(_ p: Double) -> Double {
            // Linear interpolation, as pandas' quantile does in OG.
            let position = p * Double(sorted.count - 1)
            let lower = Int(position)
            let fraction = position - Double(lower)
            guard lower + 1 < sorted.count else { return sorted[lower] }
            return sorted[lower] + (sorted[lower + 1] - sorted[lower]) * fraction
        }
        if diverging {
            let bound = max(abs(quantile(0.05)), abs(quantile(0.95)))
            return bound > 0 ? (-bound, bound) : (-1, 1)
        }
        return (quantile(0.05), quantile(0.95))
    }

    static func color(value: Double, scale: (lo: Double, hi: Double),
                      diverging: Bool = false) -> UInt32 {
        let ramp = diverging ? divergingStops : stops
        guard scale.hi > scale.lo, value.isFinite else { return ramp[ramp.count / 2] }
        let t = min(max((value - scale.lo) / (scale.hi - scale.lo), 0), 1)
            * Double(ramp.count - 1)
        let i = min(ramp.count - 2, Int(t))
        let f = t - Double(i)
        func channel(_ hex: UInt32, _ shift: UInt32) -> Double { Double((hex >> shift) & 0xFF) }
        var result: UInt32 = 0
        for shift in [UInt32(16), 8, 0] {
            let mixed = channel(ramp[i], shift) + (channel(ramp[i + 1], shift) - channel(ramp[i], shift)) * f
            result |= UInt32(mixed.rounded()) << shift
        }
        return result
    }
}
