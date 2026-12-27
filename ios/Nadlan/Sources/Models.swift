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

/// One neighbourhood outline with its last-12-months median, from
/// nadlan2's `hoods.geojson`. The raw `ppm` exists even for a single
/// sale (the bundled file's wildest is ₪258,844/m² on 1 sale), so it is never
/// shown directly: `headlinePpm` applies the same at-least-5-sales
/// reliability rule as towns, and a hood below it is grey with no
/// figure, exactly as the website's method page already promises.
struct Hood: Sendable, Identifiable, Hashable {
    let id: String
    let townCode: Int
    let townHe: String
    let townEn: String?
    let name: String
    let ppm: Double?
    let deals: Int
    let parts: [MapPolygonPart]

    static let minSales = 5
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

    func hoods(of town: Town) -> [Hood] {
        hoods.filter { $0.townCode == town.code }
            .sorted {
                let a = $0.headlinePpm ?? -1, b = $1.headlinePpm ?? -1
                return a != b ? a > b : $0.deals > $1.deals
            }
    }

    /// The one colour scale behind the town polygons, the fallback
    /// dots and the legend, so they can never disagree. Large-homes
    /// towns are grey and excluded: their ₪/m² is not comparable and
    /// must not stretch the scale for apartment towns.
    var mapScale: (lo: Double, hi: Double)? {
        Ramp.scale(of: current.filter { !$0.largeHomes })
    }

    var byCode: [Int: Town] { Dictionary(towns.map { ($0.code, $0) }, uniquingKeysWith: { a, _ in a }) }

    /// Towns with a reliable figure for the latest full year. These are the
    /// only towns ranked, mapped or estimated from their own median.
    var current: [Town] {
        towns.filter { $0.reliable && $0.ppmYear == meta.latestFullYear && $0.ppm != nil }
    }

    var nationalLatest: National.Row? { national.first { $0.year == meta.latestFullYear } }

    func years(of town: Town) -> [YearRow] { series[String(town.code)] ?? [] }

    func yearRow(of town: Town, year: Int) -> YearRow? {
        years(of: town).first { $0.year == year }
    }

    /// A change is shown only when both years behind it are reliable.
    /// `chg1Y` alone is not enough: it is computed whenever both medians
    /// exist, so a reliable town can carry a wild percentage off a
    /// two-sale base year. The five-year figure must also be comparable.
    func change1y(of town: Town) -> Double? {
        guard town.reliable, town.ppmYear == meta.latestFullYear, let change = town.chg1Y,
              yearRow(of: town, year: meta.latestFullYear - 1)?.reliable == true
        else { return nil }
        return change
    }

    func change5y(of town: Town) -> Double? {
        guard town.reliable, town.ppmYear == meta.latestFullYear, town.chg5YComparable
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
        if !town.reliable {
            return tr("No change is shown: fewer than 5 clean sales in \(meta.latestFullYear), so a percentage would swing on one or two sales.",
                      "לא מוצג שינוי: פחות מ־5 מכירות נקיות ב־\(meta.latestFullYear), ואחוז היה מתנדנד על מכירה אחת או שתיים.")
        }
        return tr("A change is shown only when both years have at least 5 clean sales (five years: 20+ in both, similar typical home size). This town does not meet that for every change.",
                  "שינוי מוצג רק כששתי השנים עם 5 מכירות נקיות לפחות (חמש שנים: 20+ בשתיהן וגודל דירה טיפוסי דומה). היישוב הזה לא עומד בכך בכל שינוי.")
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
        if !town.reliable {
            return tr("few sales — for reference only, not ranked",
                      "מעט מכירות — לעיון בלבד, לא מדורג")
        }
        return nil
    }

    /// Year-to-date ₪/m², only when the partial year itself is reliable.
    func ytdPpm(of town: Town) -> Double? {
        guard let ppm = town.ytdPpm,
              yearRow(of: town, year: meta.ytdYear)?.reliable == true
        else { return nil }
        return ppm
    }

    /// Map polygons, back to front: grey towns with no reliable
    /// current figure (drawn, not omitted, so the map is Israel-shaped
    /// and a tap still answers honestly), grey large-homes towns whose
    /// ₪/m² is not comparable, coloured reliable towns, then the
    /// selected town's neighbourhoods on top. Hood colours scale
    /// within the town over reliable hoods only, so one wild
    /// few-sales median cannot stretch the scale. `showHoods` is the
    /// city-zoom gate: at country zoom the selected town stays a
    /// single shaded outline (or dot), not a speck of hoods.
    func mapPolygons(selectedTown: Town?, selectedHood: Hood?,
                     showHoods: Bool = true) -> [MapPolygon] {
        let scale = mapScale
        let currentCodes = Set(current.map(\.code))
        var polygons: [MapPolygon] = []
        for town in towns {
            guard let parts = townShapes[town.code], !parts.isEmpty else { continue }
            let style: MapShapeStyle
            if !currentCodes.contains(town.code) {
                style = MapShapeStyle(fill: 0x4A4F4A, fillAlpha: 0.85,
                                      stroke: 0x1B1D1A, strokeAlpha: 0.9, lineWidth: 0.6,
                                      selectedStroke: 0xECE8DF)
            } else if town.largeHomes {
                style = MapShapeStyle(fill: 0x8A8A8A, fillAlpha: 0.75,
                                      stroke: 0x1B1D1A, strokeAlpha: 0.9, lineWidth: 0.6,
                                      selectedStroke: 0xECE8DF)
            } else {
                let fill = scale.map { Ramp.color(ppm: town.ppm ?? $0.lo, scale: $0) } ?? 0x3F8D85
                style = MapShapeStyle(fill: fill, fillAlpha: 0.88,
                                      stroke: 0x1B1D1A, strokeAlpha: 0.9, lineWidth: 0.6,
                                      selectedStroke: 0xECE8DF)
            }
            polygons.append(MapPolygon(id: "town:\(town.code)", parts: parts, style: style,
                                       selected: town.code == selectedTown?.code))
        }
        if showHoods, let selectedTown {
            let townHoods = hoods(of: selectedTown)
            let values = townHoods.compactMap(\.headlinePpm).sorted()
            let hoodScale: (lo: Double, hi: Double)? = values.count > 1
                ? (values[Int(0.05 * Double(values.count - 1))],
                   values[Int(0.95 * Double(values.count - 1))])
                : values.first.map { ($0, $0) }
            for hood in townHoods where !hood.parts.isEmpty {
                let style: MapShapeStyle
                if let ppm = hood.headlinePpm, let hoodScale {
                    style = MapShapeStyle(fill: Ramp.color(ppm: ppm, scale: hoodScale),
                                          fillAlpha: 0.92, stroke: 0x1B1D1A,
                                          strokeAlpha: 0.9, lineWidth: 0.6,
                                          selectedStroke: 0xECE8DF)
                } else {
                    style = MapShapeStyle(fill: 0x4A4F4A, fillAlpha: 0.85,
                                          stroke: 0x1B1D1A, strokeAlpha: 0.9,
                                          lineWidth: 0.6, selectedStroke: 0xECE8DF)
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
        let usesTown = town.reliable && town.ppmYear == snapshot.meta.latestFullYear && town.ppm != nil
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

/// Teal ramp of the nadlan2 map, log-scaled between the 3rd and 97th
/// percentile of reliable towns, as on the website.
enum Ramp {
    static let stops: [UInt32] = [0x2B5955, 0x3F8D85, 0x5FB3AD, 0xCFEEE9]

    /// Nil when there is nothing to scale: an empty snapshot must show an
    /// empty state, never an invented ₪1–₪2/m² legend.
    static func scale(of towns: [Town]) -> (lo: Double, hi: Double)? {
        let values = towns.compactMap(\.ppm).sorted()
        guard let first = values.first, let last = values.last else { return nil }
        guard values.count > 2 else { return (first, last) }
        func quantile(_ p: Double) -> Double { values[Int(p * Double(values.count - 1))] }
        return (max(quantile(0.03), 1), max(quantile(0.97), 2))
    }

    static func color(ppm: Double, scale: (lo: Double, hi: Double)) -> UInt32 {
        guard scale.hi > scale.lo, ppm > 0 else { return stops[stops.count / 2] }
        let t = min(max((log(ppm) - log(scale.lo)) / (log(scale.hi) - log(scale.lo)), 0), 1)
            * Double(stops.count - 1)
        let i = min(stops.count - 2, Int(t))
        let f = t - Double(i)
        func channel(_ hex: UInt32, _ shift: UInt32) -> Double { Double((hex >> shift) & 0xFF) }
        var result: UInt32 = 0
        for shift in [UInt32(16), 8, 0] {
            let mixed = channel(stops[i], shift) + (channel(stops[i + 1], shift) - channel(stops[i], shift)) * f
            result |= UInt32(mixed.rounded()) << shift
        }
        return result
    }
}
