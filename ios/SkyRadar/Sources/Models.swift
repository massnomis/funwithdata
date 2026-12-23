import Foundation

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
