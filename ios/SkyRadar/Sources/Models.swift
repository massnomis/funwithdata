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

    var id: String { hex }
    var name: String {
        if let flight, !flight.isEmpty { return flight }
        return reg ?? hex.uppercased()
    }
    var isInbound: Bool { phase == "Inbound TLV" || route?.to == "TLV" }

    enum CodingKeys: String, CodingKey {
        case hex, reg, flight, type, model, israeli, israeliWhy, owner, military, lat, lon, alt, onGround, gs, track
        case squawk, emergency, distTlv, phase, etaMin, route
        case operatorName = "operator"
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
    let inboundTlv: Int
    let emergencies: Int
    let onGround: Int
    let bands: [Count]?
    let operators: [Count]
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

struct Fleet: Decodable, Sendable, Identifiable {
    let key: String
    let label: String
    let kind: String
    let count: Int
    let types: [String]
    let hexes: [String]
    var id: String { key }
}

struct Fleets: Decodable, Sendable {
    let updated: String?
    let fleets: [Fleet]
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
}
