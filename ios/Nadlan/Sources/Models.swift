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

/// The whole snapshot, decoded once from the bundle.
struct Snapshot: Sendable {
    let meta: Meta
    let towns: [Town]
    let series: [String: [YearRow]]
    let national: [National.Row]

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

    static func load(bundle: Bundle = .main) throws -> Snapshot {
        func decode<T: Decodable>(_ type: T.Type, _ name: String) throws -> T {
            guard let url = bundle.url(forResource: name, withExtension: "json") else {
                throw APIError(tr("The bundled data file \(name).json is missing.",
                                  "קובץ הנתונים \(name).json חסר בחבילה."))
            }
            return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
        }
        return Snapshot(meta: try decode(Meta.self, "meta"),
                        towns: try decode([Town].self, "towns"),
                        series: try decode([String: [YearRow]].self, "series"),
                        national: try decode(National.self, "national").series)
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
