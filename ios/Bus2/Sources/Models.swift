import Foundation
import ZiondataKit

/// Declared route geometry. Only an explicit GTFS street-shape
/// declaration (`gtfs_shape`) may be drawn as a normal route line.
/// Stop-to-stop, schematic, straight, absent and unknown values are
/// geometry missing: labelled as such, never drawn as the street.
enum RouteGeometry: Equatable, Sendable {
    case gtfsShape
    case missing

    init(serverValue: String?) {
        let text = (serverValue ?? "").lowercased()
            .map { $0.isLetter || $0.isNumber ? $0 : "_" }
        let normalized = String(text).split(separator: "_").joined(separator: "_")
        switch normalized {
        case "gtfs_shape", "gtfs_shapes", "gtfs_street_shape", "street_shape",
             "shapes_txt", "gtfs_shapes_txt":
            self = .gtfsShape
        default:
            self = .missing
        }
    }

    /// A row's own declaration beats the payload's.
    static func effective(item: String?, payload: String?) -> RouteGeometry {
        if let item, !item.trimmingCharacters(in: .whitespaces).isEmpty {
            return RouteGeometry(serverValue: item)
        }
        return RouteGeometry(serverValue: payload)
    }

    var isGTFS: Bool { self == .gtfsShape }

    var label: String {
        isGTFS
            ? tr("Geometry: gtfs_shape — line follows the GTFS street shape.",
                 "גאומטריה: gtfs_shape — הקו עוקב אחר צורת הרחובות של GTFS.")
            : tr("Geometry missing — no GTFS street shape; straight schematic lines are not drawn.",
                 "הגאומטריה חסרה — אין צורת רחובות של GTFS; קווים סכמטיים ישרים לא מצוירים.")
    }

    /// The [lon, lat] path to draw, or empty unless declared gtfs_shape.
    func drawablePath(_ path: [[Double]]?) -> [[Double]] {
        guard isGTFS, let path else { return [] }
        let valid = path.filter {
            $0.count >= 2 && $0[0].isFinite && $0[1].isFinite
                && (-180...180).contains($0[0]) && (-90...90).contains($0[1])
        }
        return valid.count >= 2 ? valid : []
    }
}

struct Bus: Decodable, Sendable, Identifiable, Equatable {
    let id: String
    let lat: Double
    let lon: Double
    let speed: Double?
    let line: String?
    let lineRef: Int?
    let operatorRef: String?
    let operatorName: String?
    let from: String?
    let to: String?
    let at: String?
    let delayMin: Int?
    /// Additive movement fields from the server (2026-12-28): heading and
    /// speed derived from the bus's previous report, for projecting the
    /// marker forward between reports. Optional so older answers and the
    /// disk cache still decode. `bearing` is the vehicle's own heading,
    /// the web map's fallback when no derived heading exists.
    var headingDeg: Double? = nil
    var moveSpeedMps: Double? = nil
    var bearing: Double? = nil
    /// False means lateness was not measured for this bus: the delay is
    /// unknown, never on time. Nil (older server) is not read as unknown,
    /// matching the web map.
    var delayKnown: Bool? = nil
    /// Vehicle details by license plate (2026-12-30, same contract as
    /// the bus2 website): the server joins the plate to the Ministry of
    /// Transport bus-fleet registry. All optional; nil is unknown and
    /// stays unknown. vehicleAccessible is true only for urban buses;
    /// intercity is nil, never false.
    var vehiclePlate: String? = nil
    var vehicleYear: Int? = nil
    var vehicleCountry: String? = nil
    var vehicleFlag: String? = nil
    var vehiclePropulsion: String? = nil
    var vehicleSeats: Int? = nil
    var vehicleAccessible: Bool? = nil
    var vehicleUrban: Bool? = nil

    /// The public line number. The server falls back to the internal line
    /// reference (4-5 digits, e.g. 39163) when it cannot name the route;
    /// that is not a line a rider can look for, so it is not shown.
    var lineName: String? {
        guard let raw = line else { return nil }
        let line = raw.trimmingCharacters(in: .whitespaces)
        guard !line.isEmpty, line.lowercased() != "nan" else { return nil }
        let digits = line.prefix { $0.isNumber }
        let suffix = line.dropFirst(digits.count)
        guard (1...3).contains(digits.count), suffix.count <= 1 else { return nil }
        return line
    }

    enum CodingKeys: String, CodingKey {
        case id, lat, lon, speed, line, lineRef, operatorRef, from, to, at, delayMin
        case headingDeg, moveSpeedMps, bearing, delayKnown
        case operatorName = "operator"
        case vehiclePlate
        case vehicleYear
        case vehicleCountry
        case vehicleFlag
        case vehiclePropulsion
        case vehicleSeats
        case vehicleAccessible
        case vehicleUrban
    }
}

extension Bus {
    /// Defensive decoding: the vehicle fields are additive, so a junk
    /// value in one of them (wrong type, a year as text) drops that
    /// field to unknown instead of failing the whole feed. Older
    /// payloads and the disk cache simply have none of them.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        lat = try c.decode(Double.self, forKey: .lat)
        lon = try c.decode(Double.self, forKey: .lon)
        speed = try c.decodeIfPresent(Double.self, forKey: .speed)
        line = try c.decodeIfPresent(String.self, forKey: .line)
        lineRef = try c.decodeIfPresent(Int.self, forKey: .lineRef)
        operatorRef = try c.decodeIfPresent(String.self, forKey: .operatorRef)
        operatorName = try c.decodeIfPresent(String.self, forKey: .operatorName)
        from = try c.decodeIfPresent(String.self, forKey: .from)
        to = try c.decodeIfPresent(String.self, forKey: .to)
        at = try c.decodeIfPresent(String.self, forKey: .at)
        delayMin = try c.decodeIfPresent(Int.self, forKey: .delayMin)
        headingDeg = try c.decodeIfPresent(Double.self, forKey: .headingDeg)
        moveSpeedMps = try c.decodeIfPresent(Double.self, forKey: .moveSpeedMps)
        bearing = try c.decodeIfPresent(Double.self, forKey: .bearing)
        delayKnown = try c.decodeIfPresent(Bool.self, forKey: .delayKnown)
        vehiclePlate = Self.flexibleText(c, .vehiclePlate)
        vehicleYear = Self.flexibleInt(c, .vehicleYear)
        vehicleCountry = Self.flexibleText(c, .vehicleCountry)
        vehicleFlag = Self.flexibleText(c, .vehicleFlag)
        vehiclePropulsion = Self.flexibleText(c, .vehiclePropulsion)
        vehicleSeats = Self.flexibleInt(c, .vehicleSeats)
        vehicleAccessible = Self.flexibleBool(c, .vehicleAccessible)
        vehicleUrban = Self.flexibleBool(c, .vehicleUrban)
    }

    private static func flexibleText(_ c: KeyedDecodingContainer<CodingKeys>,
                                     _ key: CodingKeys) -> String? {
        if let text = try? c.decodeIfPresent(String.self, forKey: key) {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        if let number = try? c.decodeIfPresent(Int.self, forKey: key) {
            return String(number)
        }
        return nil
    }

    private static func flexibleInt(_ c: KeyedDecodingContainer<CodingKeys>,
                                    _ key: CodingKeys) -> Int? {
        if let value = try? c.decodeIfPresent(Int.self, forKey: key) {
            return value > 0 ? value : nil
        }
        if let text = try? c.decodeIfPresent(String.self, forKey: key),
           let value = Int(text.trimmingCharacters(in: .whitespaces)) {
            return value > 0 ? value : nil
        }
        return nil
    }

    private static func flexibleBool(_ c: KeyedDecodingContainer<CodingKeys>,
                                     _ key: CodingKeys) -> Bool? {
        if let value = try? c.decodeIfPresent(Bool.self, forKey: key) {
            return value
        }
        if let text = try? c.decodeIfPresent(String.self, forKey: key) {
            switch text.lowercased() {
            case "true": return true
            case "false": return false
            default: return nil
            }
        }
        return nil
    }
}

/// `/api/buses` and `/api/area`. The freshness fields are additive on the
/// server, so they stay optional for older answers (and the disk cache).
struct BusFeed: Decodable, Sendable {
    let fetchedAt: String?
    let count: Int?
    let late: Int?
    let buses: [Bus]
    /// Served past the server TTL while a refresh runs or upstream is down.
    let stale: Bool?
    /// Age of the cached answer when served.
    let cacheAgeS: Double?
    /// Newest bus report in the answer (both spellings are served).
    let newestPingAt: String?
    let newestPing: String?
    /// Median bus report age when served: the age a rider actually sees.
    let medianPingAgeS: Double?
    /// Recorded-at window the server fetched, and whether its row cap cut it.
    let windowMin: Int?
    let truncated: Bool?
    /// Buses the server hid for not reporting (country answer only).
    let quietDropped: Int?
}

/// `/api/traces`: route paths for the lines in one square. Only traces
/// declared `gtfs_shape` (per trace, else the payload's `geometry`) are
/// drawn; stop-to-stop traces are geometry missing and stay off the map,
/// labelled in the map caption instead of drawn as streets.
struct Traces: Decodable, Sendable {
    struct Trace: Decodable, Sendable, Identifiable {
        let line: String?
        let lineRef: Int?
        let operatorRef: String?
        let path: [[Double]]
        var geometry: String? = nil
        var id: String { "\(lineRef ?? 0)-\(operatorRef ?? "")" }
        var routeGeometry: RouteGeometry { RouteGeometry(serverValue: geometry) }
        var mapPath: [[Double]] { routeGeometry.drawablePath(path) }
    }
    let fetchedAt: String?
    let geometry: String?
    let traces: [Trace]
    let routesInSquare: Int?
    let missing: Int?
    let truncated: Bool?

    /// Traces with the payload geometry applied where a trace has none.
    var effectiveTraces: [Trace] {
        traces.map { trace in
            var trace = trace
            if trace.geometry == nil { trace.geometry = geometry }
            return trace
        }
    }
}

struct Stop: Codable, Sendable, Identifiable, Equatable, Hashable {
    let id: Int
    let code: String?
    let name: String
    let city: String?
    /// Street address, when the source provides one. The bus2 server and
    /// the GTFS feed behind it send no address/street field today (only
    /// name, city, code, lat/lon), so this stays nil and the UI says so
    /// instead of guessing an address from the name or coordinates.
    let address: String?
    let street: String?
    let lat: Double?
    let lon: Double?
    let distanceM: Int?
    let walk: Walk?

    struct Walk: Codable, Sendable, Equatable, Hashable {
        let metres: Int?
        let minutes: Int?
    }

    /// The server sends "" (not null) for a stop with no city in the feed,
    /// e.g. a railway station the feed leaves blank. Blank means unknown.
    var cityName: String? { Self.cleaned(city) }

    /// The source-provided street address, if any. Never derived.
    var streetAddress: String? { Self.cleaned(address) ?? Self.cleaned(street) }

    /// "Street address, City" from source fields only; nil when the
    /// source provides no street address, however good the name looks.
    /// The official stop name (often "street / cross street") is shown
    /// separately, labelled as the stop name, not as an address.
    var addressLine: String? {
        guard let streetAddress else { return nil }
        return [streetAddress, cityName].compactMap { $0 }.joined(separator: ", ")
    }

    var codeText: String? { Self.cleaned(code) }

    static func cleaned(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

struct Stops: Decodable, Sendable {
    let stops: [Stop]
}

struct Departure: Decodable, Sendable, Identifiable {
    let line: String
    let operatorName: String?
    let lineRef: Int?
    let operatorRef: String?
    let depart: String?
    let inMin: Int?
    let to: String?

    var id: String { "\(line)|\(lineRef ?? 0)|\(depart ?? "")|\(to ?? "")" }

    enum CodingKeys: String, CodingKey {
        case line, lineRef, operatorRef, depart, inMin, to
        case operatorName = "operator"
    }
}

struct StopBoard: Decodable, Sendable {
    let departures: [Departure]
    let asOf: String?
}

struct LineRoute: Decodable, Sendable {
    struct Shape: Decodable, Sendable {
        struct Halt: Decodable, Sendable {
            let name: String?
            let city: String?
            /// As on `Stop`: only when the source provides one.
            let address: String?
            let street: String?
            let coordinates: [Double]

            var cityName: String? { Stop.cleaned(city) }
            var streetAddress: String? { Stop.cleaned(address) ?? Stop.cleaned(street) }
            /// Source address if there is one, else the city, else unknown:
            /// a blank city in the feed is unknown, not a place to invent,
            /// and an empty value in the route list reads as missing UI.
            var locationText: String {
                streetAddress ?? cityName ?? tr("City unknown", "העיר לא ידועה")
            }
        }
        let path: [[Double]]
        let stops: [Halt]
        var geometry: String? = nil
    }
    let found: Bool
    let line: String?
    let operatorName: String?
    let from: String?
    let to: String?
    let shape: Shape?
    var geometry: String? = nil

    var routeGeometry: RouteGeometry {
        RouteGeometry.effective(item: shape?.geometry, payload: geometry)
    }
    /// GTFS street-shape polyline to draw; empty when geometry missing.
    var mapPath: [[Double]] { routeGeometry.drawablePath(shape?.path) }
}

struct Shapes: Decodable, Sendable {
    struct Shape: Decodable, Sendable {
        let operatorName: String?
        let path: [[Double]]
        var geometry: String? = nil
    }
    let line: String
    let shapes: [Shape]
    let truncated: Bool?
    var geometry: String? = nil

    func routeGeometry(_ shape: Shape) -> RouteGeometry {
        RouteGeometry.effective(item: shape.geometry, payload: geometry)
    }
    func mapPath(_ shape: Shape) -> [[Double]] {
        routeGeometry(shape).drawablePath(shape.path)
    }
}

struct Delay: Decodable, Sendable, Identifiable {
    let busId: String
    let lateMin: Int?
    let kind: String
    let description: String
    let lat: Double?
    let lon: Double?
    let lineRef: Int?
    let operatorRef: Int?
    let line: String?
    let at: String?
    var id: String { "\(busId)|\(kind)|\(at ?? "")" }

    /// A lateness over an hour is shown with its number, never capped
    /// or hidden, but labelled: in practice it usually means a missing
    /// or reused trip report rather than a bus really running that
    /// late, and the bare number reads as measured fact.
    var sanityNote: String? {
        guard let lateMin, lateMin > 60 else { return nil }
        return tr("Over an hour late: treat with care. This often means a missing or reused trip report, not a bus really running that late.",
                  "איחור של יותר משעה: להתייחס בזהירות. לרוב זה דיווח נסיעה חסר או ממוחזר, לא אוטובוס שבאמת מאחר כל כך.")
    }

    /// The server writes `description` in English only. In Hebrew,
    /// rebuild the known sentence shapes from their numbers; a shape
    /// this build does not recognise is shown as the server wrote it,
    /// never guessed at. English keeps the server text verbatim.
    func localizedDescription(hebrew: Bool = AppLanguage.isHebrew) -> String {
        guard hebrew else { return description }
        let numbers = description.split { !$0.isNumber }.compactMap { Int($0) }
        guard let first = numbers.first else { return description }
        let second = numbers.dropFirst().first
        if description.hasPrefix("Left its first stop") {
            return "יצא מהתחנה הראשונה באיחור של \(first) דק׳"
        }
        if description.hasPrefix("Still at its first stop") {
            return "עדיין בתחנה הראשונה, \(first) דק׳ אחרי שעת היציאה המתוכננת"
        }
        if description.hasPrefix("First seen") {
            return "נראה לראשונה \(first) דק׳ אחרי שעת היציאה המתוכננת"
        }
        if description.hasPrefix("Running about") {
            return "מקדים את לוח הזמנים בכ־\(first) דק׳"
        }
        if description.contains(" m apart") {
            return second.map { "במרחק \(first) מטר זה מזה, \($0) דק׳ בין הדיווחים" }
                ?? "במרחק \(first) מטר זה מזה"
        }
        if description.hasPrefix("Stood") {
            return "עמד \(first) דק׳ במקום אחד באמצע המסלול"
                + (description.hasSuffix(", still there") ? ", עדיין שם" : "")
        }
        if description.contains(" m from its route") {
            return second.map { "במרחק \(first) מטר מהמסלול, מחוץ לו כבר \($0) דק׳" }
                ?? "במרחק \(first) מטר מהמסלול"
        }
        return description
    }
}

struct Delays: Decodable, Sendable {
    let available: Bool
    let delays: [Delay]?
    let unusual: [Delay]?
}

struct RouteChange: Decodable, Sendable, Identifiable {
    struct Named: Decodable, Sendable { let name: String? }
    let line: String?
    let lineRef: Int?
    let operatorName: String?
    let from: String?
    let to: String?
    let stopsAdded: [Named]?
    let stopsRemoved: [Named]?
    var id: String { "\(line ?? "")|\(lineRef ?? 0)|\(from ?? "")" }

    enum CodingKeys: String, CodingKey {
        case line, lineRef, from, to, stopsAdded, stopsRemoved
        case operatorName = "operator"
    }
}

struct RouteChanges: Decodable, Sendable {
    let changes: [RouteChange]?
    let compared: [String]?
    let linesChecked: Int?
    let status: String
    /// Set when the comparison could not run at all (e.g. no comparable
    /// earlier timetable). That is "unavailable", not "nothing changed".
    let error: String?
    let reason: String?

    var unavailable: Bool { error != nil || reason != nil }
}

struct FeedStatus: Decodable, Sendable {
    let feedNewestPing: String?
    let feedStopped: Bool?
    let positionsStale: Bool?
    let feedAgeS: Int?
    let medianPingAgeS: Double?
    let positionsAgeS: Double?
}

struct Operators: Decodable, Sendable {
    struct Operator: Decodable, Sendable {
        let ref: String
        let name: String
    }
    let operators: [Operator]
}

/// A line the user keeps.
struct SavedLine: Codable, Identifiable, Equatable {
    let line: String
    var id: String { line }
}

/// The 0.1 degree squares `/api/area` is split into, nearest the middle first.
enum Tiles {
    struct Square: Hashable {
        let y: Int
        let x: Int
    }

    static func covering(south: Double, north: Double, west: Double, east: Double, limit: Int = 9) -> [Square] {
        func index(_ degrees: Double, _ low: Int, _ high: Int) -> Int { min(high, max(low, Int((degrees * 10).rounded(.down)))) }
        let ys = index(south, 290, 334)...index(north, 290, 334)
        let xs = index(west, 340, 360)...index(east, 340, 360)
        let midLat = (south + north) / 2, midLon = (west + east) / 2
        let all = ys.flatMap { y in xs.map { x in Square(y: y, x: x) } }
        func away(_ s: Square) -> Double { hypot((Double(s.y) + 0.5) / 10 - midLat, ((Double(s.x) + 0.5) / 10 - midLon) * 0.85) }
        return Array(all.sorted { away($0) < away($1) }.prefix(limit))
    }
}

/// `/api/trips`: direct rides and one-change connections, soonest first,
/// as the bus2 website planner shows them.
struct TripPlan: Decodable, Sendable {
    /// Estimated walk between the picked stop and the stop actually
    /// used, when the planner searched nearby stops. Zero minutes
    /// means the ride uses the picked stop itself.
    struct WalkLeg: Decodable, Sendable {
        let metres: Int?
        let minutes: Int?
        let estimate: Bool?
        let fromStopId: Int?
        let toStopId: Int?
    }
    struct Leg: Decodable, Sendable, Identifiable {
        struct Place: Decodable, Sendable { let id: Int?; let name: String? }
        let line: String?
        let operatorName: String?
        let lineRef: Int?
        let operatorRef: String?
        let board: Place?
        let alight: Place?
        let depart: String?
        let arrive: String?
        /// Route polyline and its declared geometry, when the server
        /// sends them. Drawn only when geometry is gtfs_shape.
        var path: [[Double]]? = nil
        var geometry: String? = nil
        var id: String { "\(line ?? "")|\(depart ?? "")|\(board?.id ?? 0)" }
        func routeGeometry(payload: String?) -> RouteGeometry {
            RouteGeometry.effective(item: geometry, payload: payload)
        }
        func mapPath(payload: String?) -> [[Double]] {
            routeGeometry(payload: payload).drawablePath(path)
        }
        enum CodingKeys: String, CodingKey {
            case line, lineRef, operatorRef, board, alight, depart, arrive
            case path, geometry
            case operatorName = "operator"
        }
    }
    struct Direct: Decodable, Sendable, Identifiable {
        let line: String?
        let operatorName: String?
        let lineRef: Int?
        let operatorRef: String?
        let depart: String?
        let arrive: String?
        let minutes: Int?
        let board: Leg.Place?
        let alight: Leg.Place?
        let walkFrom: WalkLeg?
        let walkTo: WalkLeg?
        let totalMinutes: Int?
        let expanded: Bool?
        var id: String { "\(line ?? "")|\(depart ?? "")|\(arrive ?? "")|\(board?.id ?? 0)" }
        enum CodingKeys: String, CodingKey {
            case line, lineRef, operatorRef, depart, arrive, minutes
            case board, alight, walkFrom, walkTo, totalMinutes, expanded
            case operatorName = "operator"
        }
    }
    struct Connection: Decodable, Sendable, Identifiable {
        struct ChangeStop: Decodable, Sendable { let id: Int?; let name: String?; let city: String? }
        let changeStop: ChangeStop?
        let legs: [Leg]
        let depart: String?
        let arrive: String?
        let minutes: Int?
        let board: Leg.Place?
        let alight: Leg.Place?
        let walkFrom: WalkLeg?
        let walkTo: WalkLeg?
        let totalMinutes: Int?
        let expanded: Bool?
        var id: String { "\(depart ?? "")|\(arrive ?? "")|\(changeStop?.id ?? 0)|\(board?.id ?? 0)" }
    }
    let trips: [Direct]
    let connections: [Connection]
    /// True when nearby stops around each end were searched too.
    let expanded: Bool?
    let searchRadiusM: Int?
    let note: String?

    enum CodingKeys: String, CodingKey {
        case trips, connections, expanded, searchRadiusM, note
    }

    init(from decoder: Decoder) throws {
        let box = try decoder.container(keyedBy: CodingKeys.self)
        trips = try box.decodeIfPresent([Direct].self, forKey: .trips) ?? []
        connections = try box.decodeIfPresent([Connection].self, forKey: .connections) ?? []
        expanded = try box.decodeIfPresent(Bool.self, forKey: .expanded)
        searchRadiusM = try box.decodeIfPresent(Int.self, forKey: .searchRadiusM)
        note = try box.decodeIfPresent(String.self, forKey: .note)
    }
}


/// Live-map drawing rules, kept pure so they can be tested without a map.
enum LiveMapRules {
    /// Cluster only when zoomed out, with hysteresis: crossing one span
    /// threshold back and forth must not flip every pin's clustering flag
    /// (each flip replaces the pin in the map kit and drops its callout).
    static func clusters(span: Double, filterEmpty: Bool, current: Bool) -> Bool {
        guard filterEmpty else { return false }
        if current { return span > 0.07 }
        return span > 0.10
    }

    /// How many buses to draw at this span. One filtered line shows in full.
    static func cap(span: Double, filterEmpty: Bool) -> Int {
        guard filterEmpty else { return 350 }
        return span > 0.15 ? 120 : span > 0.08 ? 200 : 350
    }

    /// The as-of time of a tile is when the server fetched the positions,
    /// not when the phone received them: a slow fetch must not make old
    /// positions look fresh. Falls back to the phone's fetch time.
    static func tileAsOf(fetchedAt: String?, receivedAt: Date) -> Date {
        guard let fetchedAt, let parsed = Format.date(fetchedAt) else { return receivedAt }
        return min(parsed, receivedAt)
    }

    /// Line-number pills only close in (or for one filtered line): zoomed
    /// out they are an unreadable pile, dots plus clustering are the answer.
    static func showsLabels(span: Double, filterEmpty: Bool) -> Bool {
        !filterEmpty || span <= 0.08
    }

    struct KPIs: Equatable {
        let lines: Int
        let movingShare: Int
        let medianMovingKmh: Int?
        let operators: Int
    }

    /// Headline numbers for the buses in view, as the OG live page
    /// tiles them. Moving is 3+ km/h, the same cut the traffic discs
    /// use; typical speed is the median of the moving buses only, so
    /// buses at stops do not drag it to zero.
    static func kpis(_ buses: [Bus]) -> KPIs {
        let moving = buses.compactMap(\.speed).filter { $0.isFinite && $0 >= 3 }
        return KPIs(
            lines: Set(buses.compactMap(\.lineName)).count,
            movingShare: buses.isEmpty ? 0 : Int((Double(moving.count) / Double(buses.count) * 100).rounded()),
            medianMovingKmh: moving.isEmpty ? nil : Int(TrafficSpeed.median(moving).rounded()),
            operators: Set(buses.compactMap(\.operatorRef)).count)
    }

    /// Live-map refresh cadence, as on the OG site (15 s). The server
    /// refreshes positions in the background at the same cadence, so a
    /// poll normally gets a newer answer, not the same one again.
    static let pollSeconds = 15.0
    /// Country view polls slower: the whole-country answer is the big one.
    static let countryPollSeconds = 30.0
    /// Past this span the map shows country clusters, not individual buses.
    static let countrySpan = 0.30
    /// Route-path traces only zoomed in, where they read as streets.
    static let tracesSpan = 0.08
    /// A report older than this is a bus that stopped reporting, not a
    /// live position (the OG site's active window is 5 minutes).
    static let maxReportAgeSeconds = 360.0

    /// Hide buses that stopped reporting, unless the feed itself is
    /// behind (newest report old too): then show everything and let the
    /// age label tell the truth instead of an empty map. This protects
    /// the app even against a server still serving a wide window.
    static func freshEnough(_ buses: [Bus], now: Date) -> (kept: [Bus], dropped: Int) {
        let ages = buses.map { pingAge($0, now: now) }
        guard let newest = ages.compactMap({ $0 }).min(), newest <= 240 else {
            return (buses, 0)
        }
        let kept = zip(buses, ages).filter { _, age in
            age.map { $0 <= maxReportAgeSeconds } ?? false
        }.map(\.0)
        return (kept, buses.count - kept.count)
    }

    /// Typical (median) report age of these buses right now, seconds.
    static func medianReportAgeSeconds(_ buses: [Bus], now: Date) -> Double? {
        let ages = buses.compactMap { pingAge($0, now: now) }.sorted()
        guard !ages.isEmpty else { return nil }
        let mid = ages.count / 2
        return ages.count.isMultiple(of: 2) ? (ages[mid - 1] + ages[mid]) / 2 : ages[mid]
    }

    /// The buses running one route now: same line reference and operator.
    static func onRoute(_ buses: [Bus], lineRef: Int, operatorRef: String) -> [Bus] {
        buses.filter { $0.lineRef == lineRef && $0.operatorRef == operatorRef }
            .sorted { $0.id < $1.id }
    }

    /// Seconds since this bus last reported, or nil when it sent no time.
    static func pingAge(_ bus: Bus, now: Date) -> Double? {
        guard let at = Format.date(bus.at) else { return nil }
        return max(0, now.timeIntervalSince(at))
    }

    /// A report older than this is not a position any more: the bus is dropped
    /// rather than drawn where it was ten minutes ago.
    static let dropAgeS = 600.0
    /// Reports start fading here, reaching the floor at the drop age.
    static let fadeAgeS = 180.0

    static func isDropped(ageSeconds: Double?) -> Bool {
        guard let ageSeconds else { return false }  // no time sent: keep, faded
        return ageSeconds > dropAgeS
    }

    /// Pin opacity for a report age: full to 180s, then fading to 0.25 at
    /// 600s. An unknown age is half-faded — shown, but not as certain.
    static func opacity(ageSeconds: Double?) -> Double {
        guard let ageSeconds else { return 0.5 }
        if ageSeconds <= fadeAgeS { return 1 }
        if ageSeconds >= dropAgeS { return 0.25 }
        let faded = 1 - 0.75 * (ageSeconds - fadeAgeS) / (dropAgeS - fadeAgeS)
        // Stepped to twentieths: the map re-ages pins every 5 s, and a
        // continuously changing opacity restyled every faded pin each
        // tick even though nobody can see a 0.009 change.
        return (faded * 20).rounded() / 20
    }
}

/// Predicted movement between reports, the same projection the bus2
/// website shipped 2026-12-28: forward along the heading the server
/// derived from the bus's previous report, speed decaying with a 90 s
/// time constant because buses stop, capped at 3 minutes of travel.
/// Backtested there against held-out reports (median error 148 m vs
/// 206 m for the frozen last report). No projection for fresh reports,
/// stale ones, slow buses, or unknown heading; the marker is ringed
/// white and labelled estimated, and the real report age stays shown.
enum BusProjection {
    struct Position: Equatable, Sendable {
        let lat: Double
        let lon: Double
        /// Projected distance from the last real report, metres.
        let distanceMetres: Double
        /// Real age of the report projected from, seconds.
        let reportAgeSeconds: Double
    }

    static let minAgeSeconds = 15.0
    static let maxAgeSeconds = 240.0
    static let tauSeconds = 90.0
    static let horizonCapSeconds = 180.0
    static let minSpeedMps = 1.0
    static let maxSpeedMps = 25.0
    static let minDistanceMetres = 30.0

    static func estimatedPosition(_ bus: Bus, now: Date) -> Position? {
        guard let age = LiveMapRules.pingAge(bus, now: now) else { return nil }
        // The web map also skips buses faded as "old" (5+ minutes behind
        // the rest); the 240 s cap here already excludes those.
        guard age >= minAgeSeconds, age <= maxAgeSeconds else { return nil }
        guard bus.lat.isFinite, bus.lon.isFinite else { return nil }
        guard let heading = bus.headingDeg ?? bus.bearing, heading.isFinite else { return nil }
        // Web fallback: the report's own speed (km/h) when the server sent
        // no derived movement speed; a stopped report has no fallback.
        let speed = bus.moveSpeedMps ?? bus.speed.flatMap { $0 != 0 ? $0 / 3.6 : nil }
        guard let speed, speed.isFinite, speed >= minSpeedMps, speed <= maxSpeedMps else { return nil }
        let horizon = min(age, horizonCapSeconds)
        let distance = speed * tauSeconds * (1 - exp(-horizon / tauSeconds))
        guard distance >= minDistanceMetres else { return nil }
        // Headings wrap: 360 is north, -90 is west, as on the web.
        let wrapped = heading.truncatingRemainder(dividingBy: 360)
        let rad = wrapped * .pi / 180
        let cosLat = cos(bus.lat * .pi / 180)
        guard abs(cosLat) > 0.01 else { return nil }
        let lat = bus.lat + distance * cos(rad) / 111_320
        let lon = bus.lon + distance * sin(rad) / (111_320 * cosLat)
        guard lat.isFinite, lon.isFinite else { return nil }
        return Position(lat: lat, lon: lon, distanceMetres: distance, reportAgeSeconds: age)
    }

    /// Delay honesty, as the web popup: a measured 5+ minute delay is
    /// shown; otherwise an explicitly unmeasured delay is unknown.
    /// Anything else (small measured delay, older server) shows nothing.
    enum DelayState: Equatable {
        case late(minutes: Int)
        case unknown
        case unremarkable
    }

    static func delayState(_ bus: Bus) -> DelayState {
        if let late = bus.delayMin, late >= 5 { return .late(minutes: late) }
        if bus.delayKnown == false { return .unknown }
        return .unremarkable
    }
}

/// One traffic-speed disc: the median speed of the moving buses in one
/// 300 m grid cell, as the OG buses site draws it (`traffic_speed.py`
/// `speed_grid`, live-traffic page). A rough signal from the buses' own
/// GPS reports, not a road-traffic feed.
struct TrafficDisc: Identifiable, Equatable, Sendable {
    let id: String
    let lat: Double
    let lon: Double
    /// Median moving-bus speed, rounded to whole km/h as OG shows "~N".
    let kmh: Int
    /// Moving buses the median rests on. Always at least 3.
    let vehicles: Int
    let colour: UInt32
}

/// Port of OG `traffic_speed.speed_grid` / `speed_colour`, on the buses
/// `/api/area` already sends (lat/lon/speed per bus), so no new endpoint.
/// Same rules: 300 m cells, only moving buses (3+ km/h; stopped buses at
/// stops and lights are left out), a cell needs at least 3 moving buses,
/// disc centre is the mean position of those buses, radius 220 m.
enum TrafficSpeed {
    static let cellMetres = 300.0
    static let minVehicles = 3
    static let movingMinKmh = 3.0
    static let radiusMetres = 220.0

    static func discs(from buses: [Bus]) -> [TrafficDisc] {
        let moving = buses.filter { bus in
            guard let speed = bus.speed, speed.isFinite, speed >= movingMinKmh else { return false }
            return bus.lat.isFinite && bus.lon.isFinite
        }
        guard !moving.isEmpty else { return [] }
        let lat0 = median(moving.map(\.lat))
        let dy = cellMetres / 110_574.0
        let dx = cellMetres / (111_320.0 * cos(lat0 * .pi / 180))
        guard dy > 0, dx > 0 else { return [] }
        var cells: [String: [Bus]] = [:]
        for bus in moving {
            let key = "\(Int((bus.lat / dy).rounded(.down)))-\(Int((bus.lon / dx).rounded(.down)))"
            cells[key, default: []].append(bus)
        }
        return cells.compactMap { key, cell -> TrafficDisc? in
            guard cell.count >= minVehicles else { return nil }
            let kmh = Int(median(cell.compactMap(\.speed)).rounded())
            return TrafficDisc(
                id: "traffic-\(key)",
                lat: cell.map(\.lat).reduce(0, +) / Double(cell.count),
                lon: cell.map(\.lon).reduce(0, +) / Double(cell.count),
                kmh: kmh,
                vehicles: cell.count,
                colour: colour(kmh: Double(kmh)))
        }
        .sorted { $0.id < $1.id }
    }

    /// Canonical green→red ramp, fast green to slow red: 30+ km/h
    /// is the green end, 15 km/h the yellow middle, a standstill
    /// the red end. (OG's three bands, on the shared ramp.)
    static func colour(kmh: Double) -> UInt32 {
        HeatRamp.color(t: (30 - kmh) / 30)
    }

    static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        guard !sorted.isEmpty else { return 0 }
        let mid = sorted.count / 2
        return sorted.count.isMultiple(of: 2) ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
    }
}


/// Country view: buses grouped into 0.15-degree cells with counts, as the
/// OG site draws All of Israel (grey discs, count labels, sample lines).
/// Zooming out used to show an empty map and "Zoom in to see buses".
struct CountryCell: Identifiable, Equatable, Sendable {
    let id: String
    let lat: Double
    let lon: Double
    let count: Int
    /// Up to three line numbers running in the cell, for the callout.
    let sampleLines: [String]
}

enum CountryClusters {
    static let cellDegrees = 0.15

    static func cells(from buses: [Bus]) -> [CountryCell] {
        var grouped: [String: [Bus]] = [:]
        for bus in buses where bus.lat.isFinite && bus.lon.isFinite {
            let y = Int((bus.lat / cellDegrees).rounded(.down))
            let x = Int((bus.lon / cellDegrees).rounded(.down))
            grouped["\(y)-\(x)", default: []].append(bus)
        }
        return grouped.map { key, cell in
            let parts = key.split(separator: "-").compactMap { Int($0) }
            var lines: [String] = []
            for bus in cell {
                if let line = bus.lineName, !lines.contains(line) { lines.append(line) }
                if lines.count == 3 { break }
            }
            return CountryCell(
                id: "cell-\(key)",
                lat: (Double(parts[0]) + 0.5) * cellDegrees,
                lon: (Double(parts[1]) + 0.5) * cellDegrees,
                count: cell.count,
                sampleLines: lines)
        }
        .sorted { $0.count > $1.count }
    }
}
