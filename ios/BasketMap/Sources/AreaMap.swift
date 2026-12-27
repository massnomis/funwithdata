import Foundation
import ZiondataKit

/// Town outlines from `/api/geo/areas` (the same shapes the website shades),
/// decoded once and recoloured per screen: basket price on Basket, store
/// count on Stores. Neighbourhood outlines come from `/api/geo/hoods`
/// (live again 2026-12-27: 2,988 outlines, `available: true`) in the same
/// shape, with `area_id` spelled "h:<hood id>"; which town a hood belongs
/// to is read from `/api/places`, never guessed from the outline.
struct TownShapes: Decodable, Sendable {
    struct Feature: Decodable, Sendable {
        struct Properties: Decodable, Sendable {
            let areaId: String
            let nameHe: String?
            let nameEn: String?
        }
        struct Geometry: Decodable, Sendable {
            /// MultiPolygon coordinates; a plain Polygon is wrapped as one part.
            let parts: [[[[Double]]]]

            private enum CodingKeys: String, CodingKey { case type, coordinates }

            init(from decoder: Decoder) throws {
                let box = try decoder.container(keyedBy: CodingKeys.self)
                let kind = try box.decode(String.self, forKey: .type)
                if kind == "MultiPolygon" {
                    parts = try box.decode([[[[Double]]]].self, forKey: .coordinates)
                } else {
                    parts = [try box.decode([[[Double]]].self, forKey: .coordinates)]
                }
            }
        }
        let properties: Properties
        let geometry: Geometry
    }

    let features: [Feature]
    /// Hoods answer only: false when the outlines file is missing on the
    /// server. Nil on the towns answer, which has no such field.
    let available: Bool?

    var names: [String: String] {
        Dictionary(features.map { feature in
            (feature.properties.areaId,
             AppLanguage.isHebrew
                ? (feature.properties.nameHe ?? feature.properties.nameEn ?? feature.properties.areaId)
                : (feature.properties.nameEn ?? feature.properties.nameHe ?? feature.properties.areaId))
        }, uniquingKeysWith: { first, _ in first })
    }

    /// One shaded polygon per town that has a value. `t` is 0 (cheapest /
    /// fewest) to 1 (dearest / most); towns with no value are left unshaded
    /// rather than coloured as if they were average.
    func polygons(values: [String: Double], selected: String?,
                  colour: (Double) -> UInt32) -> [MapPolygon] {
        guard let lo = values.values.min(), let hi = values.values.max() else { return [] }
        let span = hi - lo
        return features.compactMap { feature in
            guard let value = values[feature.properties.areaId] else { return nil }
            let t = span > 0 ? (value - lo) / span : 0
            return MapPolygon(
                id: feature.properties.areaId,
                geoJSONMultiPolygon: feature.geometry.parts,
                style: MapShapeStyle(fill: colour(t), fillAlpha: 0.55,
                                     stroke: 0xFFFFFF, strokeAlpha: 0.35, lineWidth: 0.6,
                                     selectedStroke: 0xFFFFFF),
                selected: feature.properties.areaId == selected)
        }
    }
}

/// Legend swatches sampled from the same scales the polygons use, so
/// the legend cannot drift from the shading it explains.
let countLegendRamp: [UInt32] = [0, 0.25, 0.5, 0.75, 1].map(countColour)
let priceLegendRamp: [UInt32] = [0, 0.25, 0.5, 0.75, 1].map(priceColour)

/// The website's price scale: green cheapest, grey middle, red dearest.
func priceColour(_ t: Double) -> UInt32 {
    let x = min(1, max(0, t))
    return x < 0.5 ? mixColour(0x4CCB7A, 0x6E6E6E, x * 2)
                   : mixColour(0x6E6E6E, 0xE5484D, (x - 0.5) * 2)
}

/// The website's store-count scale: dark to bright green.
func countColour(_ t: Double) -> UInt32 {
    mixColour(0x183424, 0x4CCB7A, min(1, max(0, t)))
}

private func mixColour(_ a: UInt32, _ b: UInt32, _ t: Double) -> UInt32 {
    func channel(_ shift: UInt32) -> UInt32 {
        let from = Double((a >> shift) & 0xFF), to = Double((b >> shift) & 0xFF)
        return UInt32((from + (to - from) * t).rounded())
    }
    return (channel(16) << 16) | (channel(8) << 8) | channel(0)
}

/// `/api/map/areas`: compared-store count per town.
struct AreaCounts: Decodable, Sendable {
    struct Row: Decodable, Sendable {
        let areaId: String
        let stores: Int
    }
    let max: Int
    let areas: [Row]

    /// First row wins on a duplicate area id; a repeated id from the
    /// server must not crash the app.
    var byId: [String: Int] {
        Dictionary(areas.map { ($0.areaId, $0.stores) }, uniquingKeysWith: { first, _ in first })
    }
}

/// Neighbourhoods of one town, from `/api/places`: the join between hood
/// outlines ("h:<id>") and their town. Only hoods the server places in
/// this town are returned; an unplaced hood is never assigned by eye.
enum Hoods {
    static func inTown(_ places: [Place], areaId: String) -> [Place] {
        places.filter { $0.kind == "hood" && $0.areaId == areaId && $0.hood != nil }
    }

    /// Store-count shading values for a town's hoods, keyed "h:<id>".
    /// Hoods with no store are left out, so they stay unshaded.
    static func countValues(_ places: [Place], areaId: String) -> [String: Double] {
        Dictionary(inTown(places, areaId: areaId).compactMap { place in
            place.hood.flatMap { hood in place.stores > 0 ? ("h:\(hood)", Double(place.stores)) : nil }
        }, uniquingKeysWith: { first, _ in first })
    }

    static func hoodId(fromPolygonId id: String) -> Int? {
        id.hasPrefix("h:") ? Int(id.dropFirst(2)) : nil
    }
}
