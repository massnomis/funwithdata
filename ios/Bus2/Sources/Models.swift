import Foundation
import ZiondataKit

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
        case operatorName = "operator"
    }
}

/// `/api/buses` and `/api/area`.
struct BusFeed: Decodable, Sendable {
    let fetchedAt: String?
    let count: Int?
    let late: Int?
    let buses: [Bus]
}

struct Stop: Codable, Sendable, Identifiable, Equatable {
    let id: Int
    let code: String?
    let name: String
    let city: String?
    let lat: Double?
    let lon: Double?
    let distanceM: Int?
    let walk: Walk?

    struct Walk: Codable, Sendable, Equatable {
        let metres: Int?
        let minutes: Int?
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
            let coordinates: [Double]
        }
        let path: [[Double]]
        let stops: [Halt]
    }
    let found: Bool
    let line: String?
    let operatorName: String?
    let from: String?
    let to: String?
    let shape: Shape?
}

struct Shapes: Decodable, Sendable {
    struct Shape: Decodable, Sendable {
        let operatorName: String?
        let path: [[Double]]
    }
    let line: String
    let shapes: [Shape]
    let truncated: Bool?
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
        var id: String { "\(line ?? "")|\(depart ?? "")|\(board?.id ?? 0)" }
        enum CodingKeys: String, CodingKey {
            case line, lineRef, operatorRef, board, alight, depart, arrive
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
        var id: String { "\(line ?? "")|\(depart ?? "")|\(arrive ?? "")" }
        enum CodingKeys: String, CodingKey {
            case line, lineRef, operatorRef, depart, arrive, minutes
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
        var id: String { "\(depart ?? "")|\(arrive ?? "")|\(changeStop?.id ?? 0)" }
    }
    let trips: [Direct]
    let connections: [Connection]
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

    /// One traffic-speed disc: median speed of the moving buses in a
    /// 300 m square, after the Streamlit app (shown with 3+ of them).
    struct TrafficCell: Equatable, Identifiable {
        let id: String
        let lat: Double
        let lon: Double
        let speed: Int
        let buses: Int
    }

    static func trafficCells(_ buses: [Bus]) -> [TrafficCell] {
        let latStep = 300.0 / 111_320
        let lonStep = 300.0 / (111_320 * cos(31.8 * .pi / 180))
        var cells: [String: [Double]] = [:]
        var centres: [String: (Double, Double)] = [:]
        for bus in buses where (bus.speed ?? 0) >= 3 {
            let cy = Int((bus.lat / latStep).rounded(.down))
            let cx = Int((bus.lon / lonStep).rounded(.down))
            let key = "\(cy),\(cx)"
            cells[key, default: []].append(bus.speed ?? 0)
            centres[key] = ((Double(cy) + 0.5) * latStep, (Double(cx) + 0.5) * lonStep)
        }
        return cells.compactMap { key, speeds in
            guard speeds.count >= 3, let centre = centres[key] else { return nil }
            let sorted = speeds.sorted()
            return TrafficCell(id: key, lat: centre.0, lon: centre.1,
                               speed: Int(sorted[sorted.count / 2].rounded()), buses: speeds.count)
        }.sorted { $0.id < $1.id }
    }

    /// The buses running one route now: same line reference and operator.
    static func onRoute(_ buses: [Bus], lineRef: Int, operatorRef: String) -> [Bus] {
        buses.filter { $0.lineRef == lineRef && $0.operatorRef == operatorRef }
            .sorted { $0.id < $1.id }
    }
}
