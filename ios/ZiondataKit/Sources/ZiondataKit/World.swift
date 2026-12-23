import Foundation

/// A cell of the compact world snapshot: text, number or nothing.
public enum Cell: Decodable, Equatable, Sendable {
    case text(String)
    case number(Double)
    case empty

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() { self = .empty }
        else if let value = try? container.decode(Double.self) { self = .number(value) }
        else if let value = try? container.decode(String.self) { self = .text(value) }
        else { self = .empty }
    }

    public var string: String? { if case let .text(value) = self { return value } else { return nil } }
    public var double: Double? { if case let .number(value) = self { return value } else { return nil } }
}

public struct WorldPlane: Identifiable, Equatable, Sendable {
    public let id: String
    public let flight: String
    public let lat: Double
    public let lon: Double
    public let altitude: Double?
    public let speed: Double?
    public let track: Double?
    public let country: String
}

/// `/api/world`: {fields: [...], aircraft: [[...]]} from the OpenSky snapshot.
public struct WorldSnapshot: Decodable, Sendable {
    public let fetchedAt: String?
    public let fields: [String]
    public let aircraft: [[Cell]]

    public func planes() -> [WorldPlane] {
        let index = Dictionary(fields.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        guard let hex = index["hex"], let lat = index["lat"], let lon = index["lon"] else { return [] }
        return aircraft.compactMap { row in
            func cell(_ name: String) -> Cell {
                guard let i = index[name], i < row.count else { return .empty }
                return row[i]
            }
            guard hex < row.count, lat < row.count, lon < row.count,
                  let id = row[hex].string, let y = row[lat].double, let x = row[lon].double else { return nil }
            return WorldPlane(id: id, flight: (cell("flight").string ?? "").trimmingCharacters(in: .whitespaces),
                              lat: y, lon: x, altitude: cell("alt_baro").double, speed: cell("gs").double,
                              track: cell("track").double, country: cell("country").string ?? "")
        }
    }

    /// At most `limit` planes inside `area`, evenly thinned so the map stays smooth.
    public static func thin(_ planes: [WorldPlane], to area: MapArea, limit: Int = 500) -> [WorldPlane] {
        let inside = planes.filter { area.contains(lat: $0.lat, lon: $0.lon) }
        guard inside.count > limit else { return inside }
        let step = Double(inside.count) / Double(limit)
        return (0..<limit).map { inside[Int(Double($0) * step)] }
    }
}
