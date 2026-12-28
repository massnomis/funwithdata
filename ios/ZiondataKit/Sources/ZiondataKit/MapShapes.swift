import Foundation

/// Fill and stroke for a `MapPolygon` or `MapCircle`. Colours are
/// 0xRRGGBB, as elsewhere in the kit; alphas are 0...1 and are clamped
/// when drawn. Non-finite values are sanitised when drawn: a NaN alpha
/// or line width draws as 0, an infinite alpha clamps to 1. Note that
/// `fillAlpha: 0` (outline-only) still hit-tests the shape's whole
/// interior — taps select it exactly as a filled shape. The default
/// fill is solid (alpha 1): heat shading is never half-transparent
/// (see `HeatRamp`), with a thin pale edge between neighbours.
public struct MapShapeStyle: Equatable, Sendable {
    public var fill: UInt32
    public var fillAlpha: Double
    public var stroke: UInt32
    public var strokeAlpha: Double
    /// Stroke width in points.
    public var lineWidth: Double
    /// Ring colour when the shape is selected. Nil reuses `stroke`.
    public var selectedStroke: UInt32?

    public init(fill: UInt32, fillAlpha: Double = 1.0, stroke: UInt32 = 0xFFFFFF,
                strokeAlpha: Double = 0.8, lineWidth: Double = 0.8,
                selectedStroke: UInt32? = nil) {
        self.fill = fill
        self.fillAlpha = fillAlpha
        self.stroke = stroke
        self.strokeAlpha = strokeAlpha
        self.lineWidth = lineWidth
        self.selectedStroke = selectedStroke
    }
}

/// One part of a polygon: an outer ring plus any hole rings inside it.
/// Rings are [longitude, latitude] pairs, as GeoJSON and the servers
/// send them. A ring may repeat its first point at the end (GeoJSON
/// style) or not; both draw and hit-test the same.
public struct MapPolygonPart: Equatable, Sendable {
    public var outer: [[Double]]
    public var holes: [[[Double]]]

    public init(outer: [[Double]], holes: [[[Double]]] = []) {
        self.outer = outer
        self.holes = holes
    }
}

/// A filled area on a `ZiondataMap`: a town, a neighbourhood, a council.
/// `parts` is more than one entry for a multi-part shape (a town with an
/// exclave, a regional council in pieces). Later polygons in the array
/// draw over earlier ones, so pass the broad layer first and the detail
/// layer after it (municipal areas, then city outlines; towns, then
/// neighbourhoods). Ids must be unique within one map; a repeated id is
/// ignored after its first occurrence.
///
/// A selected polygon keeps its fill and gains an unfilled ring, at
/// least 2.8pt, drawn over its neighbours — the OG selected-town ring.
/// Taps are reported through `ZiondataMap`'s `onSelectPolygon`: among
/// the polygons under the tap the smallest by area wins (a city outline
/// inside its municipal area, a neighbourhood inside its town), and an
/// exact area tie goes to the later, topmost polygon.
public struct MapPolygon: Equatable, Identifiable, Sendable {
    public var id: String
    public var parts: [MapPolygonPart]
    public var style: MapShapeStyle
    public var selected: Bool

    public init(id: String, parts: [MapPolygonPart], style: MapShapeStyle, selected: Bool = false) {
        self.id = id
        self.parts = parts
        self.style = style
        self.selected = selected
    }

    /// From one GeoJSON Polygon's `coordinates`: the first ring is the
    /// outer ring, the rest are holes.
    public init(id: String, geoJSONPolygon rings: [[[Double]]], style: MapShapeStyle, selected: Bool = false) {
        self.init(id: id,
                  parts: rings.isEmpty ? [] : [MapPolygonPart(outer: rings[0], holes: Array(rings.dropFirst()))],
                  style: style, selected: selected)
    }

    /// From one GeoJSON MultiPolygon's `coordinates`: one entry per
    /// part, each entry's first ring outer and the rest holes.
    public init(id: String, geoJSONMultiPolygon polygons: [[[[Double]]]], style: MapShapeStyle, selected: Bool = false) {
        self.init(id: id,
                  parts: polygons.compactMap { rings in
                      rings.isEmpty ? nil : MapPolygonPart(outer: rings[0], holes: Array(rings.dropFirst()))
                  },
                  style: style, selected: selected)
    }

    /// Whether the point is inside any part and outside its holes.
    /// Points exactly on an edge may fall either way; neighbouring
    /// areas share edges, so a boundary tap naming either is honest.
    public func contains(lat: Double, lon: Double) -> Bool {
        prepared.contains(lat: lat, lon: lon)
    }

    /// The polygon a tap at this point selects: smallest area among the
    /// polygons containing it, ties to the later (topmost) one.
    public static func hitTest(lat: Double, lon: Double, in polygons: [MapPolygon]) -> MapPolygon? {
        var best: (polygon: MapPolygon, area: Double)?
        for polygon in polygons {
            let prepared = polygon.prepared
            guard prepared.contains(lat: lat, lon: lon) else { continue }
            if best == nil || prepared.area <= best!.area {
                best = (polygon, prepared.area)
            }
        }
        return best?.polygon
    }

    /// Validated geometry with a bounding box and area, computed once
    /// per geometry change by the map coordinator and on demand here.
    var prepared: PreparedPolygon { PreparedPolygon(self) }
}

/// A filled disc on a `ZiondataMap`, sized in metres on the ground:
/// a Bus2 traffic-speed cell, an accuracy disc. Circles draw over
/// polygons and under lines and pins. Taps are reported through
/// `onSelectCircle` and win over a polygon under the same tap; among
/// overlapping circles the smallest radius wins, ties to the later
/// (topmost) one. A selected circle's stroke thickens to at least
/// 2.8pt at full alpha. Ids must be unique within one map; a repeated
/// id is ignored after its first occurrence, as with polygons. A
/// circle whose centre is non-finite or out of range, or whose radius
/// is non-finite or not positive, is never drawn and never hit-tested
/// (an infinite radius must not swallow every tap on the map).
public struct MapCircle: Equatable, Identifiable, Sendable {
    public var id: String
    public var lat: Double
    public var lon: Double
    public var radiusMetres: Double
    public var style: MapShapeStyle
    public var selected: Bool

    public init(id: String, lat: Double, lon: Double, radiusMetres: Double,
                style: MapShapeStyle, selected: Bool = false) {
        self.id = id
        self.lat = lat
        self.lon = lon
        self.radiusMetres = radiusMetres
        self.style = style
        self.selected = selected
    }

    /// Whether this circle can be drawn and hit-tested at all.
    var isValid: Bool {
        lat.isFinite && lon.isFinite && radiusMetres.isFinite && radiusMetres > 0
            && (-90...90).contains(lat) && (-180...180).contains(lon)
    }

    public func contains(lat: Double, lon: Double) -> Bool {
        isValid && lat.isFinite && lon.isFinite
            && Self.distanceMetres(lat1: self.lat, lon1: self.lon, lat2: lat, lon2: lon) <= radiusMetres
    }

    /// The circle a tap at this point selects: smallest radius among
    /// the circles containing it, ties to the later (topmost) one.
    public static func hitTest(lat: Double, lon: Double, in circles: [MapCircle]) -> MapCircle? {
        var best: MapCircle?
        for circle in circles where circle.contains(lat: lat, lon: lon) {
            if best == nil || circle.radiusMetres <= best!.radiusMetres {
                best = circle
            }
        }
        return best
    }

    static func distanceMetres(lat1: Double, lon1: Double, lat2: Double, lon2: Double) -> Double {
        let earthRadius = 6_371_008.8
        let dLat = (lat2 - lat1) * .pi / 180
        let dLon = (lon2 - lon1) * .pi / 180
        let a = sin(dLat / 2) * sin(dLat / 2)
            + cos(lat1 * .pi / 180) * cos(lat2 * .pi / 180) * sin(dLon / 2) * sin(dLon / 2)
        return 2 * earthRadius * asin(min(1, sqrt(a)))
    }
}

/// A polygon's rings after validation: malformed points dropped, rings
/// with fewer than three valid points dropped, a repeated closing
/// point removed. Area is in square degrees — only ever compared
/// between overlapping polygons at the same place, where the
/// distortion is shared, so no projection is needed.
struct PreparedPolygon {
    struct Part {
        var outer: [(lon: Double, lat: Double)]
        var holes: [[(lon: Double, lat: Double)]]
    }

    var parts: [Part]
    var area: Double
    var south: Double
    var north: Double
    var west: Double
    var east: Double

    init(_ polygon: MapPolygon) {
        var parts: [Part] = []
        var area = 0.0
        var south = Double.infinity, north = -Double.infinity
        var west = Double.infinity, east = -Double.infinity
        for part in polygon.parts {
            let outer = Self.validRing(part.outer)
            guard outer.count >= 3 else { continue }
            let holes = part.holes.map(Self.validRing).filter { $0.count >= 3 }
            parts.append(Part(outer: outer, holes: holes))
            area += max(Self.ringArea(outer) - holes.reduce(0) { $0 + Self.ringArea($1) }, 0)
            for point in outer {
                south = min(south, point.lat); north = max(north, point.lat)
                west = min(west, point.lon); east = max(east, point.lon)
            }
        }
        self.parts = parts
        self.area = area
        self.south = south; self.north = north; self.west = west; self.east = east
    }

    func contains(lat: Double, lon: Double) -> Bool {
        guard lat >= south, lat <= north, lon >= west, lon <= east else { return false }
        return parts.contains { part in
            Self.ringContains(part.outer, lon: lon, lat: lat)
                && !part.holes.contains { Self.ringContains($0, lon: lon, lat: lat) }
        }
    }

    private static func validRing(_ ring: [[Double]]) -> [(lon: Double, lat: Double)] {
        var points: [(lon: Double, lat: Double)] = []
        points.reserveCapacity(ring.count)
        for pair in ring where pair.count >= 2 {
            let lon = pair[0], lat = pair[1]
            guard lon.isFinite, lat.isFinite, (-180...180).contains(lon), (-90...90).contains(lat) else { continue }
            points.append((lon, lat))
        }
        if points.count > 1, let first = points.first, let last = points.last,
           first.lon == last.lon, first.lat == last.lat {
            points.removeLast()
        }
        return points
    }

    private static func ringArea(_ ring: [(lon: Double, lat: Double)]) -> Double {
        var sum = 0.0
        for i in ring.indices {
            let a = ring[i], b = ring[(i + 1) % ring.count]
            sum += a.lon * b.lat - b.lon * a.lat
        }
        return abs(sum) / 2
    }

    /// Ray casting towards +longitude. Winding order does not matter.
    private static func ringContains(_ ring: [(lon: Double, lat: Double)], lon: Double, lat: Double) -> Bool {
        var inside = false
        var previous = ring[ring.count - 1]
        for point in ring {
            if (point.lat > lat) != (previous.lat > lat) {
                let crossingLon = point.lon + (lat - point.lat) / (previous.lat - point.lat) * (previous.lon - point.lon)
                if lon < crossingLon { inside.toggle() }
            }
            previous = point
        }
        return inside
    }
}
