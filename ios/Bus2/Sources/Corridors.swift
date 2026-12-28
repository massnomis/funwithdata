import SwiftUI
import ZiondataKit

/// Busy corridors: where scheduled morning service is densest, from
/// bus2's `api/corridors`.
///
/// Contract this screen consumes (the endpoint is being built beside
/// this screen, so the decoder is deliberately tolerant of the field
/// spellings the rest of bus2 and the Streamlit corridors page use):
///
///     GET api/corridors?lat=32.08&lon=34.78&radius=2500
///     { "basis": "scheduled", "basis_label": "…", "as_of": "…",
///       "windows": {"morning_peak": {"label": "07:00–09:00", …}},
///       "corridors": [
///         { "id": "101-102-3", "name": "A → B",
///           "from": {"id": 101, "name": "A", "city": "…",
///                    "coordinates": [lon, lat]},
///           "to":   {"id": 102, "name": "B", "city": "…",
///                    "coordinates": [lon, lat]},
///           "lines": [{"line": "5", "operator": "Dan", …}],
///           "lines_count": 3,
///           "departures_morning_peak_total": 84,
///           "departures_morning_peak_per_hour": 42.0,
///           "headway_min_morning_peak": 1.4,
///           "score": 8.6, "score_basis": "morning_peak_departures",
///           "color": "#…", "bearing_deg": 4, "compass": "N",
///           "geometry": "gtfs_shape", "path": [[lon, lat], …] } ] }
///
/// Geometry is strict: `path` is drawn only when declared `gtfs_shape`
/// (per corridor, else the payload's top-level `geometry`) — a GTFS
/// street-shape polyline. Stop-to-stop, schematic or undeclared paths,
/// and bare end coordinates, are geometry missing: listed and labelled,
/// never drawn as a straight line pretending to be the street.
///
/// The server score is 0–10, log-scaled from morning departures an
/// hour (120/h is 10); this screen shows it as sent, out of 10.
///
/// Also accepted: a bare top-level array; `per_hour` /
/// `frequency_per_hour` for departures per hour; `trips` /
/// `morning_departures` for departures; `corridor_score`; lines as
/// objects or one comma-joined string; direction as a bare bearing.
/// Anything absent stays absent on screen: no frequency, score or
/// direction is invented from thin air. The one derived number is the
/// fallback score (see `CorridorRules.localScore`), and the screen
/// says when it is showing that instead of a server score.
///
/// These are timetable counts (scheduled departures in the morning
/// window), never live buses or passenger numbers, and the screen
/// labels them that way wherever they appear.
struct CorridorsResponse: Decodable, Sendable {
    var basis: String?
    var basisLabel: String?
    /// Top-level declared geometry ("gtfs_shape", "stop_to_stop", …).
    var geometry: String?
    var geometryLabel: String?
    var generatedAt: String?
    var source: String?
    var note: String?
    var warming: Bool?
    /// Morning window, "07:00"–"09:00" unless the server says else.
    var windowFrom: String?
    var windowTo: String?
    var corridors: [Corridor]

    /// Hours in the window, for turning departures into a frequency
    /// when the server sends only the count. Two hours (07–09) is the
    /// morning window this screen asks for.
    var windowHours: Double {
        CorridorRules.windowHours(from: windowFrom, to: windowTo) ?? 2
    }

    var windowLabel: String {
        "\(windowFrom ?? "07:00")–\(windowTo ?? "09:00")"
    }

    private enum Keys: String, CodingKey {
        case basis, basisLabel, geometry, geometryKind, geometryLabel
        case generatedAt, asOf, source, note
        case window, windows, windowFrom, windowTo, warming
        case corridors, segments, items, results
    }

    private struct Windows: Decodable {
        struct Peak: Decodable { var label: String? }
        var morningPeak: Peak?
    }

    private struct Window: Decodable {
        var from: String?
        var to: String?
        var label: String?
    }

    init(from decoder: Decoder) throws {
        // A bare array of corridors is a fine answer too.
        if var list = try? decoder.unkeyedContainer() {
            var decoded: [Corridor] = []
            while !list.isAtEnd {
                decoded.append(try list.decode(Corridor.self))
            }
            corridors = decoded
            return
        }
        let box = try decoder.container(keyedBy: Keys.self)
        basis = try box.decodeIfPresent(String.self, forKey: .basis)
        basisLabel = try box.decodeIfPresent(String.self, forKey: .basisLabel)
        geometry = try box.decodeIfPresent(String.self, forKey: .geometry)
            ?? box.decodeIfPresent(String.self, forKey: .geometryKind)
        geometryLabel = try box.decodeIfPresent(String.self, forKey: .geometryLabel)
        generatedAt = try box.decodeIfPresent(String.self, forKey: .generatedAt)
            ?? box.decodeIfPresent(String.self, forKey: .asOf)
        source = try box.decodeIfPresent(String.self, forKey: .source)
        note = try box.decodeIfPresent(String.self, forKey: .note)
        warming = try box.decodeIfPresent(Bool.self, forKey: .warming)
        if let label = (try? box.decode(Windows.self, forKey: .windows))?.morningPeak?.label {
            let parts = label.split(whereSeparator: { $0 == "–" || $0 == "-" })
                .map { $0.trimmingCharacters(in: .whitespaces) }
            if parts.count == 2 { windowFrom = parts[0]; windowTo = parts[1] }
        }
        if let window = try? box.decode(Window.self, forKey: .window) {
            windowFrom = window.from
            windowTo = window.to
        } else if let text = try? box.decode(String.self, forKey: .window) {
            let parts = text.split(separator: "-").map {
                $0.trimmingCharacters(in: .whitespaces)
            }
            if parts.count == 2 { windowFrom = parts[0]; windowTo = parts[1] }
        }
        if windowFrom == nil {
            windowFrom = try box.decodeIfPresent(String.self, forKey: .windowFrom)
        }
        if windowTo == nil {
            windowTo = try box.decodeIfPresent(String.self, forKey: .windowTo)
        }
        corridors = try box.decodeIfPresent([Corridor].self, forKey: .corridors)
            ?? box.decodeIfPresent([Corridor].self, forKey: .segments)
            ?? box.decodeIfPresent([Corridor].self, forKey: .items)
            ?? box.decodeIfPresent([Corridor].self, forKey: .results)
            ?? []
        // The payload's geometry declaration applies to corridors that
        // do not declare their own.
        if let geometry {
            corridors = corridors.map { corridor in
                var corridor = corridor
                if corridor.geometry == nil { corridor.geometry = geometry }
                return corridor
            }
        }
    }

    /// Memberwise, for tests and previews.
    init(basis: String? = nil, generatedAt: String? = nil, source: String? = nil,
         note: String? = nil, windowFrom: String? = nil, windowTo: String? = nil,
         geometry: String? = nil, geometryLabel: String? = nil,
         corridors: [Corridor]) {
        self.basis = basis
        self.geometry = geometry
        self.geometryLabel = geometryLabel
        self.generatedAt = generatedAt
        self.source = source
        self.note = note
        self.windowFrom = windowFrom
        self.windowTo = windowTo
        self.corridors = corridors
    }
}

/// One stop-to-stop (or named) stretch with its morning service.
struct Corridor: Decodable, Sendable, Identifiable, Equatable {
    var id: String
    var rank: Int?
    var fromName: String?
    var toName: String?
    var city: String?
    var fromStopID: Int?
    var toStopID: Int?
    var fromLat: Double?
    var fromLon: Double?
    var toLat: Double?
    var toLon: Double?
    /// Public line numbers running on the corridor, in server order.
    var lines: [String]
    /// Distinct lines, when the server counts them (may exceed the
    /// named list if that list was capped).
    var lineCount: Int?
    /// Scheduled departures in the morning window.
    var departures: Int?
    /// Scheduled departures per hour in the morning window.
    var departuresPerHour: Double?
    /// The server's corridor score, 0-10, when it sends one.
    var score: Double?
    /// What the score rests on ("morning_peak_departures",
    /// "current_hour_departures", "lines_only").
    var scoreBasis: String?
    /// Minutes between morning buses, when the server sends it.
    var headwayMinutes: Double?
    /// The server's map colour for this corridor ("#rrggbb").
    var colorHex: String?
    /// The server's direction words ("northbound", "towards …"), if any.
    var directionLabel: String?
    /// Direction of travel, degrees clockwise from north, if sent.
    var bearingDeg: Double?
    /// [lon, lat] pairs, as every bus2 server path is sent.
    var path: [[Double]]
    /// Declared geometry ("gtfs_shape", "stop_to_stop", …), when sent.
    var geometry: String?

    var routeGeometry: RouteGeometry { RouteGeometry(serverValue: geometry) }

    var title: String {
        let from = Stop.cleaned(fromName)
        let to = Stop.cleaned(toName)
        switch (from, to) {
        case let (from?, to?) where from != to:
            return tr("\(from) → \(to)", "\(from) ← \(to)")
        case let (from?, _):
            return from
        case let (_, to?):
            return to
        default:
            return tr("Unnamed corridor", "מסדרון ללא שם")
        }
    }

    /// Distinct lines: the server's count, else the named lines.
    var distinctLines: Int? {
        lineCount ?? (lines.isEmpty ? nil : Set(lines).count)
    }

    /// The path to draw: the server's GTFS street-shape polyline, and
    /// only when declared gtfs_shape. Geometry missing draws nothing —
    /// no straight stop-to-stop fallback.
    var mapPath: [[Double]] {
        routeGeometry.drawablePath(path)
    }

    var hasStreetPath: Bool { !mapPath.isEmpty }

    /// Kept name for callers: now means a drawable GTFS street path.
    var hasServerPath: Bool { hasStreetPath }

    /// Direction of travel: server words, else the server bearing,
    /// else the bearing of the stretch itself. Nil when none is known:
    /// a corridor with no geometry gets no invented direction.
    var directionText: String? {
        if let label = Stop.cleaned(directionLabel) { return label }
        let bearing = bearingDeg.flatMap(RouteDirection.normalized)
            ?? endpointBearing
        guard let bearing, let compass = RouteDirection.compass(bearing) else { return nil }
        return tr("heading \(compass)", "לכיוון \(compass)")
    }

    var endpointBearing: Double? {
        // Direction from the end stops (not a drawn line), else the
        // GTFS shape's own ends.
        if let fromLat, let fromLon, let toLat, let toLon {
            return RouteDirection.bearing(lat1: fromLat, lon1: fromLon,
                                          lat2: toLat, lon2: toLon)
        }
        let points = mapPath
        guard let first = points.first, let last = points.last, points.count >= 2 else { return nil }
        return RouteDirection.bearing(lat1: first[1], lon1: first[0],
                                      lat2: last[1], lon2: last[0])
    }

    /// The end stops as planner/race stops, when the server named ids.
    var fromStop: Stop? { stop(id: fromStopID, name: fromName, lat: fromLat, lon: fromLon) }
    var toStop: Stop? { stop(id: toStopID, name: toName, lat: toLat, lon: toLon) }

    private func stop(id: Int?, name: String?, lat: Double?, lon: Double?) -> Stop? {
        guard let id else { return nil }
        return Stop(id: id, code: nil, name: Stop.cleaned(name) ?? tr("Stop \(id)", "תחנה \(id)"),
                    city: city, address: nil, street: nil, lat: lat, lon: lon,
                    distanceM: nil, walk: nil)
    }

    // MARK: Decoding (tolerant; see CorridorsResponse)

    private enum Keys: String, CodingKey {
        case id, rank, fromName, toName, name, title, city
        case from, to, fromStop, toStop, fromId, toId, fromStopId, toStopId
        case fromLat, fromLon, toLat, toLon, lat, lon
        case lines, lineCount, distinctLines, linesCount
        case departures, morningDepartures, trips, departuresPerHour
        case departuresMorningPeakTotal, departuresMorningPeakPerHour
        case headwayMinMorningPeak
        case perHour, frequencyPerHour, morningPerHour
        case score, corridorScore, scoreBasis, color, compass
        case direction, directionLabel
        case bearingDeg, headingDeg, bearing, path
        case geometry, geometryKind, geometryType, pathGeometry, shapeSource
    }

    /// `geometry` as a box: {"kind": "gtfs_shape", "coordinates": […]}.
    private struct GeometryBox: Decodable {
        var kind: String?
        var type: String?
        var source: String?
        var geometry: String?
        var coordinates: [[Double]]?
        var declared: String? { kind ?? type ?? source ?? geometry }
    }

    private struct EndStop: Decodable {
        var id: Int?
        var name: String?
        var city: String?
        var lat: Double?
        var lon: Double?

        private enum Keys: String, CodingKey {
            case id, name, city, lat, lon, coordinates
        }

        init(from decoder: Decoder) throws {
            let box = try decoder.container(keyedBy: Keys.self)
            id = Corridor.flexibleInt(box, .id)
            name = try box.decodeIfPresent(String.self, forKey: .name)
            city = try box.decodeIfPresent(String.self, forKey: .city)
            lat = Corridor.flexibleDouble(box, .lat)
            lon = Corridor.flexibleDouble(box, .lon)
            // bus2 sends stop coordinates as [lon, lat].
            if lat == nil || lon == nil,
               let pair = try? box.decode([Double].self, forKey: .coordinates),
               pair.count >= 2 {
                lon = pair[0]
                lat = pair[1]
            }
        }
    }

    private struct DirectionBox: Decodable {
        var label: String?
        var bearingDeg: Double?

        private enum Keys: String, CodingKey {
            case label, name, bearingDeg, headingDeg, bearing
        }

        init(from decoder: Decoder) throws {
            let box = try decoder.container(keyedBy: Keys.self)
            label = try box.decodeIfPresent(String.self, forKey: .label)
                ?? box.decodeIfPresent(String.self, forKey: .name)
            bearingDeg = Corridor.flexibleDouble(box, .bearingDeg)
                ?? Corridor.flexibleDouble(box, .headingDeg)
                ?? Corridor.flexibleDouble(box, .bearing)
        }
    }

    fileprivate static func flexibleInt<K: CodingKey>(
        _ box: KeyedDecodingContainer<K>, _ key: K) -> Int? {
        if let value = try? box.decodeIfPresent(Int.self, forKey: key) { return value }
        if let value = try? box.decodeIfPresent(Double.self, forKey: key) {
            return Int(value.rounded())
        }
        if let text = try? box.decodeIfPresent(String.self, forKey: key) {
            return Int(text.trimmingCharacters(in: .whitespaces))
        }
        return nil
    }

    fileprivate static func flexibleDouble<K: CodingKey>(
        _ box: KeyedDecodingContainer<K>, _ key: K) -> Double? {
        if let value = try? box.decodeIfPresent(Double.self, forKey: key) { return value }
        if let text = try? box.decodeIfPresent(String.self, forKey: key) {
            return Double(text.trimmingCharacters(in: .whitespaces))
        }
        return nil
    }

    init(from decoder: Decoder) throws {
        let box = try decoder.container(keyedBy: Keys.self)
        rank = Self.flexibleInt(box, .rank)
        let from = (try? box.decode(EndStop.self, forKey: .from))
            ?? (try? box.decode(EndStop.self, forKey: .fromStop))
        let to = (try? box.decode(EndStop.self, forKey: .to))
            ?? (try? box.decode(EndStop.self, forKey: .toStop))
        fromName = try box.decodeIfPresent(String.self, forKey: .fromName) ?? from?.name
        toName = try box.decodeIfPresent(String.self, forKey: .toName) ?? to?.name
        if fromName == nil, toName == nil {
            fromName = try box.decodeIfPresent(String.self, forKey: .name)
                ?? box.decodeIfPresent(String.self, forKey: .title)
        }
        city = try box.decodeIfPresent(String.self, forKey: .city) ?? from?.city ?? to?.city
        fromStopID = Self.flexibleInt(box, .fromStopId)
            ?? Self.flexibleInt(box, .fromId) ?? from?.id
        toStopID = Self.flexibleInt(box, .toStopId)
            ?? Self.flexibleInt(box, .toId) ?? to?.id
        fromLat = Self.flexibleDouble(box, .fromLat) ?? from?.lat
            ?? Self.flexibleDouble(box, .lat)
        fromLon = Self.flexibleDouble(box, .fromLon) ?? from?.lon
            ?? Self.flexibleDouble(box, .lon)
        toLat = Self.flexibleDouble(box, .toLat) ?? to?.lat
        toLon = Self.flexibleDouble(box, .toLon) ?? to?.lon
        lines = Self.decodeLines(box)
        lineCount = Self.flexibleInt(box, .lineCount)
            ?? Self.flexibleInt(box, .distinctLines)
            ?? Self.flexibleInt(box, .linesCount)
        departures = Self.flexibleInt(box, .departuresMorningPeakTotal)
            ?? Self.flexibleInt(box, .departures)
            ?? Self.flexibleInt(box, .morningDepartures)
            ?? Self.flexibleInt(box, .trips)
        departuresPerHour = Self.flexibleDouble(box, .departuresMorningPeakPerHour)
            ?? Self.flexibleDouble(box, .departuresPerHour)
            ?? Self.flexibleDouble(box, .perHour)
            ?? Self.flexibleDouble(box, .frequencyPerHour)
            ?? Self.flexibleDouble(box, .morningPerHour)
        headwayMinutes = Self.flexibleDouble(box, .headwayMinMorningPeak)
        score = Self.flexibleDouble(box, .score)
            ?? Self.flexibleDouble(box, .corridorScore)
        scoreBasis = try box.decodeIfPresent(String.self, forKey: .scoreBasis)
        colorHex = try box.decodeIfPresent(String.self, forKey: .color)
        if let text = try? box.decode(String.self, forKey: .direction) {
            directionLabel = text
        } else if let direction = try? box.decode(DirectionBox.self, forKey: .direction) {
            directionLabel = direction.label
            bearingDeg = direction.bearingDeg
        }
        if directionLabel == nil {
            directionLabel = try box.decodeIfPresent(String.self, forKey: .directionLabel)
        }
        // The server's compass point is a fallback only: the bearing
        // gives a fuller direction word in the rider's language.
        let compass = try box.decodeIfPresent(String.self, forKey: .compass)
        if directionLabel == nil, bearingDeg == nil,
           Self.flexibleDouble(box, .bearingDeg) == nil {
            directionLabel = compass
        }
        bearingDeg = bearingDeg ?? Self.flexibleDouble(box, .bearingDeg)
            ?? Self.flexibleDouble(box, .headingDeg)
            ?? Self.flexibleDouble(box, .bearing)
        path = (try? box.decode([[Double]].self, forKey: .path)) ?? []
        if let text = try? box.decode(String.self, forKey: .geometry) {
            geometry = text
        } else if let declared = try? box.decode(GeometryBox.self, forKey: .geometry) {
            geometry = declared.declared
            if path.isEmpty, let coordinates = declared.coordinates {
                path = coordinates
            }
        }
        if geometry == nil {
            geometry = try box.decodeIfPresent(String.self, forKey: .geometryKind)
                ?? box.decodeIfPresent(String.self, forKey: .geometryType)
                ?? box.decodeIfPresent(String.self, forKey: .pathGeometry)
                ?? box.decodeIfPresent(String.self, forKey: .shapeSource)
        }
        if let text = try? box.decode(String.self, forKey: .id), !text.isEmpty {
            id = text
        } else if let number = Self.flexibleInt(box, .id) {
            id = "\(number)"
        } else if let fromStopID, let toStopID {
            id = "\(fromStopID)-\(toStopID)"
        } else {
            id = "\(fromName ?? "")→\(toName ?? "")"
        }
    }

    private static func decodeLines(_ box: KeyedDecodingContainer<Keys>) -> [String] {
        struct LineBox: Decodable {
            var line: String?
            var name: String?
            var routeShortName: String?
        }
        var raw: [String] = []
        if let list = try? box.decode([String].self, forKey: .lines) {
            raw = list
        } else if let list = try? box.decode([Int].self, forKey: .lines) {
            raw = list.map(String.init)
        } else if let list = try? box.decode([LineBox].self, forKey: .lines) {
            raw = list.compactMap { $0.line ?? $0.routeShortName ?? $0.name }
        } else if let text = try? box.decode(String.self, forKey: .lines) {
            raw = text.split(separator: ",").map(String.init)
        }
        var seen = Set<String>()
        return raw.map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && seen.insert($0).inserted }
    }

    /// Memberwise, for tests and previews.
    init(id: String, rank: Int? = nil, fromName: String? = nil, toName: String? = nil,
         city: String? = nil, fromStopID: Int? = nil, toStopID: Int? = nil,
         fromLat: Double? = nil, fromLon: Double? = nil,
         toLat: Double? = nil, toLon: Double? = nil,
         lines: [String] = [], lineCount: Int? = nil,
         departures: Int? = nil, departuresPerHour: Double? = nil,
         score: Double? = nil, scoreBasis: String? = nil,
         headwayMinutes: Double? = nil, colorHex: String? = nil,
         directionLabel: String? = nil,
         bearingDeg: Double? = nil, path: [[Double]] = [],
         geometry: String? = nil) {
        self.id = id
        self.rank = rank
        self.fromName = fromName
        self.toName = toName
        self.city = city
        self.fromStopID = fromStopID
        self.toStopID = toStopID
        self.fromLat = fromLat
        self.fromLon = fromLon
        self.toLat = toLat
        self.toLon = toLon
        self.lines = lines
        self.lineCount = lineCount
        self.departures = departures
        self.departuresPerHour = departuresPerHour
        self.score = score
        self.scoreBasis = scoreBasis
        self.headwayMinutes = headwayMinutes
        self.colorHex = colorHex
        self.directionLabel = directionLabel
        self.bearingDeg = bearingDeg
        self.path = path
        self.geometry = geometry
    }
}

/// The corridor arithmetic, kept pure so tests can pin it: ranking,
/// the fallback score and its explanation, map colours, race pairing.
enum CorridorRules {
    /// What the screen asks the server for: corridors near central
    /// Tel Aviv (the server's own default centre), a little wider
    /// than its 1.5 km default so the ranking has depth.
    static let query = ["lat": "32.08", "lon": "34.78", "radius": "2500"]

    /// Departures per hour: the server's frequency, else its
    /// departure count spread over the window. Nil when it sent
    /// neither: the screen then shows no frequency at all.
    static func perHour(_ corridor: Corridor, windowHours: Double) -> Double? {
        if let frequency = corridor.departuresPerHour, frequency.isFinite, frequency >= 0 {
            return frequency
        }
        guard let departures = corridor.departures, departures >= 0, windowHours > 0 else {
            return nil
        }
        return Double(departures) / windowHours
    }

    /// The fallback corridor score, used only when the server sends
    /// none: 100 × √(frequency ÷ busiest frequency). The square root
    /// is the corridors pages' own scale: a few trunk corridors would
    /// otherwise wash everything else out. It ranks corridors against
    /// each other; it is not a passenger count or a live measure.
    static func localScore(perHour: Double?, busiestPerHour: Double?) -> Double? {
        guard let perHour, let busiestPerHour, perHour >= 0, busiestPerHour > 0 else {
            return nil
        }
        return 100 * sqrt(min(perHour, busiestPerHour) / busiestPerHour)
    }

    /// The score to show, normalised to 0-100 for ranking and the
    /// progress bar: the server's 0-10 score (log-scaled from morning
    /// departures an hour) times ten, else the fallback above. A
    /// score above 10 is read as already out of 100.
    static func score(_ corridor: Corridor, windowHours: Double,
                      busiestPerHour: Double?) -> Double? {
        if let server = corridor.score, server.isFinite, server >= 0 {
            return server <= 10 ? server * 10 : min(server, 100)
        }
        return localScore(perHour: perHour(corridor, windowHours: windowHours),
                          busiestPerHour: busiestPerHour)
    }

    /// The score as the rider reads it: the server's own 0-10 when it
    /// sent one ("8.6/10"), else the fallback out of 100.
    static func scoreText(_ corridor: Corridor, windowHours: Double,
                          busiestPerHour: Double?) -> String? {
        if let server = corridor.score, server.isFinite, server >= 0, server <= 10 {
            let text = server == server.rounded()
                ? "\(Int(server))" : String(format: "%.1f", server)
            return tr("score \(text)/10", "ציון \(text)/10")
        }
        guard let score = score(corridor, windowHours: windowHours,
                                busiestPerHour: busiestPerHour) else { return nil }
        return tr("score \(Int(score.rounded()))", "ציון \(Int(score.rounded()))")
    }

    /// The server's "#rrggbb" corridor colour, when it sent one.
    static func serverColour(_ corridor: Corridor) -> UInt32? {
        guard let hex = corridor.colorHex?.trimmingCharacters(in: .whitespaces),
              hex.hasPrefix("#"), hex.count == 7,
              let value = UInt32(hex.dropFirst(), radix: 16) else { return nil }
        return value
    }

    static func busiestPerHour(_ corridors: [Corridor], windowHours: Double) -> Double? {
        corridors.compactMap { perHour($0, windowHours: windowHours) }.max()
    }

    /// Busiest first: score, then frequency, then departures, then
    /// name, so equal corridors keep a stable, explainable order.
    static func ranked(_ corridors: [Corridor], windowHours: Double) -> [Corridor] {
        let busiest = busiestPerHour(corridors, windowHours: windowHours)
        return corridors.sorted { a, b in
            let scoreA = score(a, windowHours: windowHours, busiestPerHour: busiest) ?? -1
            let scoreB = score(b, windowHours: windowHours, busiestPerHour: busiest) ?? -1
            if scoreA != scoreB { return scoreA > scoreB }
            let hourA = perHour(a, windowHours: windowHours) ?? -1
            let hourB = perHour(b, windowHours: windowHours) ?? -1
            if hourA != hourB { return hourA > hourB }
            if (a.departures ?? -1) != (b.departures ?? -1) {
                return (a.departures ?? -1) > (b.departures ?? -1)
            }
            return a.title < b.title
        }
    }

    /// Map colour on the corridors ramp: red for few buses an hour,
    /// green for many, square-root scaled like the score.
    static func colour(perHour: Double?, busiestPerHour: Double?) -> UInt32 {
        guard let perHour, let busiestPerHour, busiestPerHour > 0 else { return 0x8A8A8A }
        let t = sqrt(min(max(perHour, 0), busiestPerHour) / busiestPerHour)
        // red -> amber -> green
        let stops: [[Double]] = [
            [0xFF, 0x64, 0x69], [0xE0, 0xAB, 0x48], [0x4C, 0xCB, 0x7A],
        ]
        let scaled = t * Double(stops.count - 1)
        let index = min(Int(scaled), stops.count - 2)
        let fraction = scaled - Double(index)
        func channel(_ component: Int) -> UInt32 {
            let start = stops[index][component]
            let value = start + (stops[index + 1][component] - start) * fraction
            return UInt32(min(255, max(0, value.rounded())))
        }
        return channel(0) << 16 | channel(1) << 8 | channel(2)
    }

    /// Stroke width by score: the busiest corridor reads first.
    static func width(score: Double?) -> Double {
        guard let score else { return 3 }
        return 3 + 5 * min(max(score, 0), 100) / 100
    }

    /// Race two corridors end to end, when both ends are named stops
    /// and each corridor actually goes somewhere.
    static func raceIDs(_ first: Corridor, _ second: Corridor) -> [Int]? {
        guard let a = first.fromStopID, let b = first.toStopID,
              let c = second.fromStopID, let d = second.toStopID,
              a != b, c != d else { return nil }
        return [a, b, c, d]
    }

    /// "07:00" to "09:00" is two hours; anything unreadable is nil.
    static func windowHours(from: String?, to: String?) -> Double? {
        func minutes(_ text: String?) -> Int? {
            guard let text else { return nil }
            let parts = text.split(separator: ":")
            guard parts.count == 2, let hour = Int(parts[0]), let minute = Int(parts[1]),
                  (0...24).contains(hour), (0...59).contains(minute) else { return nil }
            return hour * 60 + minute
        }
        guard let start = minutes(from), let end = minutes(to), end > start else { return nil }
        return Double(end - start) / 60
    }

    /// "42", "12.5": one decimal at most, no trailing ".0".
    static func frequencyText(_ perHour: Double) -> String {
        let rounded = (perHour * 10).rounded() / 10
        return rounded == rounded.rounded()
            ? "\(Int(rounded))" : String(format: "%.1f", rounded)
    }
}

/// Busiest corridors screen. Pushed from the trip planner, the live
/// map (via the planner tab) and More, so it has no NavigationStack
/// of its own — the same pattern as RaceScreen.
struct CorridorsScreen: View {
    @Environment(Buses.self) private var buses
    @State private var answer = Resource<CorridorsResponse>()
    @State private var selectedID: String?
    @State private var focus: MapArea?
    @State private var focusFlip = false
    @AppStorage("coolMap") private var cool = CoolMapToggle.initial

    var body: some View {
        ResourceView(answer, retry: { Task { await load() } }) { value in
            let ranked = CorridorRules.ranked(value.corridors, windowHours: value.windowHours)
            List {
                headerSection(value, ranked: ranked)
                if ranked.isEmpty {
                    Section {
                        Text(tr("No corridors in this answer. The morning timetable may not be built yet; pull to retry.",
                                "אין מסדרונות בתשובה הזו. ייתכן שלוח הזמנים של הבוקר עוד לא נבנה; משכו כדי לנסות שוב."))
                            .foregroundStyle(Theme.ink2)
                    }
                } else {
                    mapSection(value, ranked: ranked)
                    if let selected = ranked.first(where: { $0.id == selectedID }) ?? ranked.first {
                        detailSection(selected, value: value, ranked: ranked)
                    }
                    rankedSection(value, ranked: ranked)
                    raceSection(ranked)
                }
                methodSection(value)
            }
            .ziondataList()
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: answer.asOf, cached: answer.isCached) }
        }
        .navigationTitle(tr("Busy corridors", "מסדרונות עמוסים"))
        .task { await load() }
    }

    private func load() async {
        await answer.load {
            try await buses.api.get("api/corridors", query: CorridorRules.query, timeout: 90)
        }
    }

    // MARK: Sections

    private func headerSection(_ value: CorridorsResponse, ranked: [Corridor]) -> some View {
        Section {
            if let busiest = ranked.first {
                VStack(alignment: .leading, spacing: 4) {
                    Text(tr("Busiest this morning", "העמוס ביותר הבוקר"))
                        .font(.caption.bold()).foregroundStyle(Theme.green)
                    Text(busiest.title).font(.title3.bold()).foregroundStyle(Theme.ink)
                    Text(summary(busiest, value: value, ranked: ranked))
                        .font(.subheadline).foregroundStyle(Theme.ink2)
                }
                .accessibilityElement(children: .combine)
                .accessibilityAddTraits(.isHeader)
            }
            Label(tr("Scheduled departures \(value.windowLabel), from the timetable — not live buses, not passenger counts.",
                     "יציאות מתוכננות \(value.windowLabel), מלוח הזמנים — לא אוטובוסים חיים ולא ספירת נוסעים."),
                  systemImage: "calendar.badge.clock")
                .font(.footnote).foregroundStyle(Theme.amber)
        } footer: {
            Text(tr("Tap a corridor on the map or in the list for its lines, stops and a trip along it.",
                    "הקישו על מסדרון במפה או ברשימה לקווים, לתחנות ולנסיעה לאורכו."))
        }
    }

    private func mapSection(_ value: CorridorsResponse, ranked: [Corridor]) -> some View {
        // Only declared GTFS street shapes are drawn; the rest are
        // geometry missing and counted in the caption, not drawn straight.
        let listed = Array(ranked.prefix(30))
        let drawn = listed.filter { $0.hasStreetPath }
        let missing = listed.count - drawn.count
        let busiest = CorridorRules.busiestPerHour(ranked, windowHours: value.windowHours)
        let lines = drawn.map { corridor in
            MapLine(id: corridor.id, path: corridor.mapPath,
                    color: CorridorRules.serverColour(corridor) ?? CorridorRules.colour(
                        perHour: CorridorRules.perHour(corridor, windowHours: value.windowHours),
                        busiestPerHour: busiest),
                    width: CorridorRules.width(score: CorridorRules.score(
                        corridor, windowHours: value.windowHours, busiestPerHour: busiest)),
                    selected: corridor.id == selectedID)
        }
        // One direction chevron per drawn corridor, pointing the way
        // its buses travel along the stretch.
        let arrows = drawn.prefix(15).flatMap { corridor in
            RouteDirection.arrows(path: corridor.mapPath, spacingMetres: 100_000, maxCount: 1)
                .map { arrow in
                    MapItem(id: "dir-\(corridor.id)", lat: arrow.lat, lon: arrow.lon,
                            title: corridor.title,
                            subtitle: corridor.directionText ?? "",
                            symbol: "chevron.right",
                            color: CorridorRules.serverColour(corridor) ?? CorridorRules.colour(
                                perHour: CorridorRules.perHour(corridor, windowHours: value.windowHours),
                                busiestPerHour: busiest),
                            heading: arrow.heading, size: 15)
                }
        }
        return Section {
            ZStack(alignment: .bottomTrailing) {
                ZiondataMap(items: arrows, lines: lines,
                            initial: MapArea.fitting(lines.flatMap(\.coordinates))
                                ?? MapArea(lat: 32.075, lon: 34.79, latSpan: 0.05, lonSpan: 0.05),
                            focus: focus, cool: cool,
                            onSelectLine: { id in select(id, in: ranked) })
                    .frame(height: 300)
                // 3D pitch where the map supports it: the kit pitches
                // at city zoom and stays flat at country zoom.
                CoolMapToggle(cool: $cool).padding(10)
            }
            .listRowInsets(EdgeInsets())
            Text(missing > 0
                 ? tr("Thicker and greener = more scheduled buses an hour. Chevrons point the way buses travel. Solid lines follow GTFS street shapes (geometry: gtfs_shape). Geometry missing for \(missing) of \(listed.count) listed corridors — those are not drawn, rather than shown as straight schematic lines.",
                      "עבה וירוק יותר = יותר אוטובוסים מתוכננים בשעה. החצים מצביעים לכיוון הנסיעה. קווים מלאים עוקבים אחר צורות רחובות של GTFS (geometry: gtfs_shape). הגאומטריה חסרה עבור \(missing) מתוך \(listed.count) מסדרונות ברשימה — הם לא מצוירים, במקום להופיע כקווים סכמטיים ישרים.")
                 : tr("Thicker and greener = more scheduled buses an hour. Chevrons point the way buses travel. Lines follow GTFS street shapes (geometry: gtfs_shape).",
                      "עבה וירוק יותר = יותר אוטובוסים מתוכננים בשעה. החצים מצביעים לכיוון הנסיעה. הקווים עוקבים אחר צורות רחובות של GTFS (geometry: gtfs_shape)."))
                .font(.caption2).foregroundStyle(Theme.ink2)
        } header: {
            Text(tr("Corridor map", "מפת מסדרונות"))
        }
    }

    private func detailSection(_ corridor: Corridor, value: CorridorsResponse,
                               ranked: [Corridor]) -> some View {
        Section {
            VStack(alignment: .leading, spacing: 6) {
                Text(corridor.title).font(.headline).foregroundStyle(Theme.ink)
                Text(summary(corridor, value: value, ranked: ranked))
                    .font(.subheadline).foregroundStyle(Theme.ink2)
                if corridor.scoreBasis == "lines_only" {
                    Text(tr("No departures could be counted for this corridor, so its score rests on its line count alone.",
                            "לא ניתן היה לספור יציאות למסדרון הזה, לכן הציון שלו מבוסס על מספר הקווים בלבד."))
                        .font(.footnote).foregroundStyle(Theme.amber)
                }
                if let direction = corridor.directionText {
                    Label(direction, systemImage: "arrow.up.right")
                        .font(.subheadline).foregroundStyle(Theme.sky)
                }
                Text(corridor.hasStreetPath
                     ? corridor.routeGeometry.label
                     : RouteGeometry.missing.label)
                    .font(.footnote)
                    .foregroundStyle(corridor.hasStreetPath ? Theme.ink2 : Theme.amber)
                if let score = CorridorRules.score(
                    corridor, windowHours: value.windowHours,
                    busiestPerHour: CorridorRules.busiestPerHour(ranked, windowHours: value.windowHours)) {
                    ProgressView(value: min(max(score, 0), 100), total: 100)
                        .accessibilityLabel(tr("Corridor score \(Int(score.rounded())) of 100",
                                               "ציון מסדרון \(Int(score.rounded())) מתוך 100"))
                }
            }
            .accessibilityElement(children: .combine)
            if !corridor.lines.isEmpty {
                ForEach(corridor.lines, id: \.self) { line in
                    NavigationLink {
                        RouteScreen(line: line, lineRef: nil, operatorRef: nil)
                    } label: {
                        Label(tr("Line \(line)", "קו \(line)"), systemImage: "bus")
                    }
                    .accessibilityHint(tr("Opens line \(line)", "פותח את קו \(line)"))
                }
            }
            if let from = corridor.fromStop {
                NavigationLink {
                    StopBoardScreen(stop: from)
                } label: {
                    Label(tr("Next buses from \(from.name)", "האוטובוסים הבאים מ־\(from.name)"),
                          systemImage: "signpost.right")
                }
            }
            if let to = corridor.toStop {
                NavigationLink {
                    StopBoardScreen(stop: to)
                } label: {
                    Label(tr("Next buses from \(to.name)", "האוטובוסים הבאים מ־\(to.name)"),
                          systemImage: "signpost.right")
                }
            }
            if let from = corridor.fromStop, let to = corridor.toStop, from.id != to.id {
                NavigationLink {
                    TripPlanner(initialFrom: from, initialTo: to, showCorridorsEntry: false)
                } label: {
                    Label(tr("Plan a trip along this corridor", "תכנון נסיעה לאורך המסדרון"),
                          systemImage: "arrow.triangle.swap")
                }
                .accessibilityHint(tr("Opens the trip planner with this corridor's stops filled in",
                                      "פותח את מתכנן הנסיעות עם תחנות המסדרון"))
            }
            if let rival = ranked.first(where: {
                    $0.id != corridor.id && CorridorRules.raceIDs(corridor, $0) != nil }),
               let ids = CorridorRules.raceIDs(corridor, rival) {
                NavigationLink {
                    RaceScreen(initialIDs: ids)
                } label: {
                    Label(tr("Race this corridor against \(rival.title)",
                             "מרוץ בין המסדרון הזה ל־\(rival.title)"),
                          systemImage: "flag.checkered")
                }
                .accessibilityHint(tr("Opens the race with both corridors' stops filled in",
                                      "פותח את המרוץ עם תחנות שני המסדרונות"))
            }
        } header: {
            Text(tr("Selected corridor", "המסדרון הנבחר"))
        }
    }

    private func rankedSection(_ value: CorridorsResponse, ranked: [Corridor]) -> some View {
        Section {
            ForEach(Array(ranked.enumerated()), id: \.element.id) { index, corridor in
                Button {
                    select(corridor.id, in: ranked)
                } label: {
                    HStack(alignment: .top, spacing: 12) {
                        Text("\(corridor.rank ?? index + 1)")
                            .font(.headline).monospacedDigit()
                            .foregroundStyle(corridor.id == selectedID ? Theme.green : Theme.ink2)
                            .frame(minWidth: 28, alignment: .trailing)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(corridor.title)
                                .font(.headline).foregroundStyle(Theme.ink)
                                .multilineTextAlignment(.leading)
                            Text(summary(corridor, value: value, ranked: ranked))
                                .font(.caption).foregroundStyle(Theme.ink2)
                                .multilineTextAlignment(.leading)
                            if !corridor.lines.isEmpty {
                                Text(tr("Lines \(corridor.lines.joined(separator: " · "))",
                                        "קווים \(corridor.lines.joined(separator: " · "))"))
                                    .font(.caption.bold()).foregroundStyle(Theme.green)
                                    .multilineTextAlignment(.leading)
                            }
                        }
                        Spacer()
                        if corridor.id == selectedID {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(Theme.green)
                        }
                    }
                }
                .accessibilityLabel("\(index + 1). \(corridor.title). \(summary(corridor, value: value, ranked: ranked))")
                .accessibilityHint(tr("Shows this corridor on the map and in detail above",
                                      "מציג את המסדרון במפה ובפירוט למעלה"))
                .accessibilityAddTraits(corridor.id == selectedID ? .isSelected : [])
            }
        } header: {
            Text(tr("Ranked corridors", "מסדרונות מדורגים"))
        } footer: {
            Text(tr("Ranked by corridor score, then scheduled buses an hour.",
                    "מדורג לפי ציון מסדרון, ואז לפי אוטובוסים מתוכננים בשעה."))
        }
    }

    @ViewBuilder
    private func raceSection(_ ranked: [Corridor]) -> some View {
        if ranked.count >= 2, let ids = CorridorRules.raceIDs(ranked[0], ranked[1]) {
            Section {
                NavigationLink {
                    RaceScreen(initialIDs: ids)
                } label: {
                    Label(tr("Race the top two corridors", "מרוץ בין שני המסדרונות המובילים"),
                          systemImage: "flag.checkered")
                }
                .accessibilityHint(tr("Opens the race with both corridors' stops filled in",
                                      "פותח את המרוץ עם תחנות שני המסדרונות"))
            }
        }
    }

    private func methodSection(_ value: CorridorsResponse) -> some View {
        let serverScore = value.corridors.contains { $0.score != nil }
        return Section {
            Text(serverScore
                 ? tr("Score is the server's, out of 10: log-scaled from scheduled morning departures an hour, so 2 an hour scores about 2.3 and 120 an hour scores 10. Frequency is scheduled departures in the \(value.windowLabel) window divided by its hours, unless the server sends the frequency itself.",
                      "הציון הוא של השרת, מתוך 10: בקנה מידה לוגריתמי מיציאות בוקר מתוכננות בשעה, כך ש־2 בשעה הן כ־2.3 ו־120 בשעה הן 10. התדירות היא יציאות מתוכננות בחלון \(value.windowLabel) חלקי שעותיו, אלא אם השרת שולח את התדירות עצמה.")
                 : tr("Score = 100 × √(this corridor's buses an hour ÷ the busiest corridor's). It only ranks corridors against each other. Frequency is scheduled departures in the \(value.windowLabel) window divided by its hours, unless the server sends the frequency itself.",
                      "ציון = 100 × √(אוטובוסים בשעה במסדרון הזה ÷ במסדרון העמוס ביותר). הוא רק מדרג מסדרונות זה מול זה. התדירות היא יציאות מתוכננות בחלון \(value.windowLabel) חלקי שעותיו, אלא אם השרת שולח את התדירות עצמה."))
                .font(.footnote).foregroundStyle(Theme.ink2)
            if let basis = Stop.cleaned(value.basisLabel) {
                Text(basis).font(.footnote).foregroundStyle(Theme.ink2)
            }
            if let geometry = Stop.cleaned(value.geometryLabel) {
                Text(geometry).font(.footnote).foregroundStyle(Theme.ink2)
            }
            Text(tr("Map lines are drawn only from GTFS street shapes (geometry: gtfs_shape). Corridors without one are geometry missing and are not drawn as straight schematic lines.",
                    "קווי המפה מצוירים רק מצורות רחובות של GTFS (geometry: gtfs_shape). מסדרונות בלי צורה כזו הם בעלי גאומטריה חסרה ולא מצוירים כקווים סכמטיים ישרים."))
                .font(.footnote).foregroundStyle(Theme.ink2)
            if value.warming == true {
                Text(tr("Some route paths near here are still loading on the server; pull to refresh for a fuller ranking.",
                        "חלק מהמסלולים באזור עדיין נטענים בשרת; משכו לרענון לדירוג מלא יותר."))
                    .font(.footnote).foregroundStyle(Theme.amber)
            }
            if let source = Stop.cleaned(value.source) {
                LabeledContent(tr("Source", "מקור"), value: source)
                    .font(.footnote)
            }
            if let note = Stop.cleaned(value.note) {
                Text(note).font(.footnote).foregroundStyle(Theme.ink2)
            }
            if let generated = value.generatedAt {
                LabeledContent(tr("Timetable built", "לוח הזמנים נבנה"),
                               value: Format.clock(generated))
                    .font(.footnote)
            }
        } header: {
            Text(tr("How to read this", "איך לקרוא את זה"))
        }
    }

    // MARK: Helpers

    private func select(_ id: String, in ranked: [Corridor]) {
        selectedID = id
        guard let corridor = ranked.first(where: { $0.id == id }),
              corridor.mapPath.count >= 2 else { return }
        focusFlip.toggle()
        let area = MapArea.fitting(
            MapLine(id: corridor.id, path: corridor.mapPath).coordinates)
        if let area {
            // A hair of span change so re-tapping the same corridor
            // still recentres the map (the kit ignores an equal focus).
            let nudge = focusFlip ? 0.000001 : 0
            focus = MapArea(lat: area.lat, lon: area.lon,
                            latSpan: max(area.latSpan, 0.012) + nudge,
                            lonSpan: max(area.lonSpan, 0.012) + nudge)
        }
    }

    /// "42 buses/hour · 84 departures 07:00–09:00 · 9 lines · score 100 · heading north · Tel Aviv"
    /// — only the parts the server actually sent (or the labelled
    /// fallback score), never a filled-in guess.
    private func summary(_ corridor: Corridor, value: CorridorsResponse,
                         ranked: [Corridor]) -> String {
        var parts: [String] = []
        if let perHour = CorridorRules.perHour(corridor, windowHours: value.windowHours) {
            parts.append(tr("\(CorridorRules.frequencyText(perHour)) buses/hour",
                            "\(CorridorRules.frequencyText(perHour)) אוטובוסים/שעה"))
        }
        if let departures = corridor.departures {
            parts.append(tr("\(departures) departures \(value.windowLabel)",
                            "\(departures) יציאות \(value.windowLabel)"))
        }
        if let lines = corridor.distinctLines {
            parts.append(tr("\(lines) lines", "\(lines) קווים"))
        }
        if let headway = corridor.headwayMinutes, headway > 0 {
            parts.append(tr("every \(CorridorRules.frequencyText(headway)) min",
                            "כל \(CorridorRules.frequencyText(headway)) דק׳"))
        }
        if let score = CorridorRules.scoreText(
            corridor, windowHours: value.windowHours,
            busiestPerHour: CorridorRules.busiestPerHour(ranked, windowHours: value.windowHours)) {
            parts.append(score)
        }
        if let direction = corridor.directionText {
            parts.append(direction)
        }
        if let city = Stop.cleaned(corridor.city) {
            parts.append(city)
        }
        return parts.isEmpty
            ? tr("No frequency sent for this corridor", "לא נשלחה תדירות למסדרון הזה")
            : parts.joined(separator: " · ")
    }
}
