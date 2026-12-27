import Foundation
import ZiondataKit

// MARK: - planes.ziondata.link (live picture, fleets, landings)


struct Route: Decodable, Sendable, Equatable {
    let flightIata: String?
    let airline: String?
    let from: String?
    let fromName: String?
    let fromCity: String?
    let to: String?
    let toName: String?
    let toCity: String?

    var short: String { "\(from ?? "???") → \(to ?? "???")" }
}

struct Plane: Decodable, Sendable, Identifiable, Equatable {
    let hex: String
    let reg: String?
    let flight: String?
    let type: String?
    let model: String?
    let operatorName: String?
    let israeli: Bool
    let israeliWhy: String?
    let owner: String?
    let military: Bool?
    let lat: Double
    let lon: Double
    let alt: Double?
    let onGround: Bool?
    let gs: Double?
    let track: Double?
    let squawk: String?
    let emergency: Bool?
    let distTlv: Double?
    let phase: String?
    let etaMin: Int?
    let route: Route?
    let group: String?
    let whereText: String?
    let seenS: Double?
    let baro: Double?
    let squawkNotable: Bool?

    var id: String { hex }
    var name: String {
        if let flight, !flight.isEmpty { return flight }
        return reg ?? hex.uppercased()
    }
    var isInbound: Bool { phase == "Inbound TLV" || route?.to == "TLV" }
    /// The web KPI definition: Israeli, within 40 nm, low and descending.
    var isApproach: Bool { israeli && phase == "Inbound TLV" }
    var isElAl: Bool { group == "el_al" || (flight ?? "").hasPrefix("ELY") }
    func matches(_ query: String) -> Bool {
        let q = query.trimmingCharacters(in: .whitespaces).lowercased()
        guard !q.isEmpty else { return true }
        let hay = [flight, reg, hex, operatorName, type, model, owner,
                   route?.from, route?.to, route?.flightIata, route?.airline]
            .compactMap { $0 }.joined(separator: " ").lowercased()
        return hay.contains(q)
    }

    enum CodingKeys: String, CodingKey {
        case hex, reg, flight, type, model, israeli, israeliWhy, owner, military, lat, lon, alt, onGround, gs, track
        case squawk, emergency, distTlv, phase, etaMin, route, group, seenS, baro, squawkNotable
        case operatorName = "operator"
        case whereText = "where"
    }
}

struct Count: Decodable, Sendable, Identifiable {
    let label: String
    let count: Int
    var id: String { label }
}

struct Summary: Decodable, Sendable {
    let total: Int
    let israeli: Int
    let elAl: Int?
    let otherIsraeli: Int?
    let foreign: Int?
    let inboundTlv: Int
    let emergencies: Int
    let onGround: Int
    let bands: [Count]?
    let operators: [Count]
}

/// The planes service's own feed state, so the app can say waiting /
/// down / delayed / quiet exactly like the website instead of showing
/// a confident zero.
struct FeedState: Decodable, Sendable {
    let state: String
    let rateLimited: Bool?
    let lastGood: String?
    var isDown: Bool { state == "down" || state == "waiting" }
}

struct Leg: Decodable, Sendable, Identifiable {
    let flight: String
    let direction: String?
    let scheduled: String?
    let expected: String?
    let delayMin: Int?
    let status: String?
    let other: String?
    let terminal: String?

    var id: String { "\(flight)|\(direction ?? "")|\(scheduled ?? "")|\(other ?? "")" }
    var isArrival: Bool { direction?.hasPrefix("A") == true }
}

struct Schedule: Decodable, Sendable {
    let connected: Bool?
    let matched: [Leg]?
    let board: [Leg]?
    let message: String?
}

struct Landing: Decodable, Sendable, Identifiable {
    let reg: String?
    let flight: String?
    let israeli: Bool
    let seenAt: Double
    var id: String { "\(reg ?? "")|\(flight ?? "")|\(seenAt)" }
}

struct Landings: Decodable, Sendable {
    struct Today: Decodable, Sendable {
        let all: Int
        let israeli: Int
    }
    let today: Today
    let recent: [Landing]
}

struct Live: Decodable, Sendable {
    let fetchedAt: String?
    let planes: [Plane]
    let summary: Summary
    let stale: Bool?
    let schedule: Schedule?
    let landings: Landings?
    let feed: FeedState?
    let error: String?

    /// When the server fetched these positions, not when we downloaded
    /// them. Age labels must use this or stale data poses as fresh.
    var asOfDate: Date? { Format.date(fetchedAt) ?? Format.date(feed?.lastGood) }
    var approach: [Plane] {
        planes.filter(\.isApproach).sorted { ($0.etaMin ?? .max) < ($1.etaMin ?? .max) }
    }
    var emergencies: [Plane] { planes.filter { $0.emergency == true } }

    var israeliPlanes: [Plane] { planes.filter(\.israeli) }

    /// Altitude bands counted from the planes themselves. The server
    /// summary has arrived with zeroed bands while its planes were live,
    /// and a chart of zeros is a number nobody should trust.
    var altitudeBands: [Count] {
        let labels = ["Ground", "Under 5k ft", "5–15k ft", "15–25k ft", "25–35k ft", "35k ft+"]
        var counts = [Int](repeating: 0, count: labels.count)
        for plane in planes {
            if plane.onGround == true { counts[0] += 1 }
            else if let alt = plane.alt {
                switch alt {
                case ..<5_000: counts[1] += 1
                case ..<15_000: counts[2] += 1
                case ..<25_000: counts[3] += 1
                case ..<35_000: counts[4] += 1
                default: counts[5] += 1
                }
            }
        }
        return zip(labels, counts).map { Count(label: $0, count: $1) }
    }
    var inbound: [Plane] {
        planes.filter(\.isInbound).sorted { ($0.distTlv ?? .infinity) < ($1.distTlv ?? .infinity) }
    }
}

struct FleetAircraft: Decodable, Sendable, Identifiable {
    let hex: String
    let reg: String?
    let type: String?
    let model: String?
    let year: Int?
    let military: Bool?
    var id: String { hex }
}

struct Fleet: Decodable, Sendable, Identifiable {
    let key: String
    let label: String
    let kind: String
    let count: Int
    let types: [String]
    let aircraft: [FleetAircraft]
    var hexes: [String] { aircraft.map(\.hex) }
    var id: String { key }

    // The live server sends aircraft: [{hex, reg, ...}]; older fixtures
    // send hexes: [...]. Accept both, or the whole list fails to decode
    // and the fleets section sits empty.
    private enum CodingKeys: String, CodingKey { case key, label, kind, count, types, hexes, aircraft }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        key = try c.decode(String.self, forKey: .key)
        label = try c.decode(String.self, forKey: .label)
        kind = try c.decode(String.self, forKey: .kind)
        count = try c.decode(Int.self, forKey: .count)
        types = try c.decodeIfPresent([String].self, forKey: .types) ?? []
        if let list = try c.decodeIfPresent([FleetAircraft].self, forKey: .aircraft) {
            aircraft = list
        } else {
            aircraft = (try c.decodeIfPresent([String].self, forKey: .hexes) ?? [])
                .map { FleetAircraft(hex: $0, reg: nil, type: nil, model: nil, year: nil, military: nil) }
        }
    }
}

struct Fleets: Decodable, Sendable {
    struct Registry: Decodable, Sendable {
        let loaded: Bool
        let entries: Int
    }
    let updated: String?
    let registry: Registry?
    let fleets: [Fleet]

    /// Share of registrations with no owner loaded. Near 1 the section
    /// is a tail-number register, not a fleet ranking, and must say so.
    var unknownCount: Int { fleets.filter { $0.kind == "unknown" }.reduce(0) { $0 + $1.count } }
    var totalRegistrations: Int { registry?.entries ?? fleets.reduce(0) { $0 + $1.count } }
    var unknownShare: Double {
        let total = registry?.entries ?? fleets.reduce(0) { $0 + $1.count }
        guard total > 0 else { return 0 }
        let unknown = fleets.filter { $0.kind == "unknown" }.reduce(0) { $0 + $1.count }
        return Double(unknown) / Double(total)
    }
}

// MARK: - flights.ziondata.link (airline progress, Ben Gurion board)


struct Flight: Decodable, Sendable, Identifiable, Equatable {
    let hex: String
    let flight: String
    let reg: String?
    let type: String?
    let lat: Double
    let lon: Double
    let alt: Double?
    let onGround: Bool
    let gs: Double?
    let track: Double?
    let israeli: Bool
    let israeliAirline: Bool
    /// True when the position is from the worldwide snapshot, not the live feed.
    let world: Bool
    let airline: String?
    let from: String?
    let fromCity: String?
    let to: String?
    let toCity: String?
    let progress: Int?

    var id: String { hex }
    var name: String { flight.isEmpty ? (reg ?? hex.uppercased()) : flight }
    var route: String? {
        guard let from, let to else { return nil }
        return "\(from) → \(to)"
    }
}

struct LiveAnswer: Decodable, Sendable {
    let fetchedAt: String?
    let worldAt: String?
    let liveAvailable: Bool
    let planes: [Flight]

    var airlines: [Flight] {
        planes.filter(\.israeliAirline).sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
    /// Server fetch time, or the snapshot time when the live feed is
    /// paused. Never the download time: a 15-minute snapshot must not
    /// pose as fresh.
    var asOfDate: Date? { Format.date(fetchedAt) ?? Format.date(worldAt) }
    var airborneAirlines: [Flight] { airlines.filter { !$0.onGround } }
    var toTlv: [Flight] { airborneAirlines.filter { $0.to == "TLV" } }
    var fromTlv: [Flight] { airborneAirlines.filter { $0.from == "TLV" && $0.to != "TLV" } }
    var otherRoutes: [Flight] {
        airborneAirlines.filter { $0.from != nil && $0.from != "TLV" && $0.to != "TLV" }
    }
    var routeUnknown: [Flight] { airborneAirlines.filter { $0.from == nil } }
    var onGroundAirlines: [Flight] { airlines.filter(\.onGround) }
}

struct BoardFlight: Decodable, Sendable, Identifiable {
    let flight: String
    let direction: String
    let scheduled: String
    let expected: String?
    let delayMin: Int?
    let status: String
    let city: String
    let code: String
    let terminal: String
    let operatorName: String

    var id: String { "\(flight)|\(direction)|\(scheduled)|\(code)" }

    enum CodingKeys: String, CodingKey {
        case flight, direction, scheduled, expected, delayMin, status, city, code, terminal
        case operatorName = "operator"
    }
}

struct BoardAnswer: Decodable, Sendable {
    let available: Bool
    let fetchedAt: String?
    let flights: [BoardFlight]
    var asOfDate: Date? { Format.date(fetchedAt) }
}
