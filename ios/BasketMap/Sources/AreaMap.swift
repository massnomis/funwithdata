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

    /// One solid polygon per outline in scope, shaded on the
    /// canonical green→red ramp. `t` is the value's place on
    /// its scale, 0 at the low end to 1 at the high end, on the
    /// 5th–95th percentile domain of the values shown, so one
    /// extreme town does not wash out the rest; `colour` owns
    /// the direction (price: cheap green; count: many green). An outline with
    /// no value is solid no-data grey — never left unshaded,
    /// never coloured as if average — and the legend says so.
    /// `onlyIDs` scopes the layer (a town's hoods, out of the
    /// nationwide hood file); nil draws every outline, which is
    /// right for the town file and wrong for hoods.
    func polygons(values: [String: Double], selected: String?,
                  onlyIDs: Set<String>? = nil,
                  colour: (Double) -> UInt32) -> [MapPolygon] {
        let scale = HeatRamp.scale(of: Array(values.values))
        return features.compactMap { feature in
            let id = feature.properties.areaId
            if let onlyIDs, !onlyIDs.contains(id), values[id] == nil { return nil }
            let style: MapShapeStyle
            if let value = values[id], let scale {
                style = MapShapeStyle(fill: colour(HeatRamp.t(value: value, scale: scale)),
                                      fillAlpha: HeatRamp.solidAlpha,
                                      stroke: 0xFFFFFF, strokeAlpha: 0.35, lineWidth: 0.6,
                                      selectedStroke: 0xFFFFFF)
            } else {
                style = .noData(lineWidth: 0.6, selectedStroke: 0xFFFFFF)
                    .withStrokeAlpha(0.35)
            }
            return MapPolygon(id: id,
                              geoJSONMultiPolygon: feature.geometry.parts,
                              style: style,
                              selected: id == selected)
        }
    }
}

extension MapShapeStyle {
    /// Same style with a different edge alpha (Basket's pale
    /// town edges over solid heat fills).
    func withStrokeAlpha(_ alpha: Double) -> MapShapeStyle {
        var copy = self
        copy.strokeAlpha = alpha
        return copy
    }
}

/// Legend swatches sampled from the same scales the polygons use, so
/// the legend cannot drift from the shading it explains. Solid,
/// exactly as shaded.
let countLegendRamp: [UInt32] = [0, 0.25, 0.5, 0.75, 1].map(countColour)
let priceLegendRamp: [UInt32] = [0, 0.25, 0.5, 0.75, 1].map(priceColour)

/// Basket price: cheapest green (t=0), dearest red (t=1), on the
/// canonical ramp.
func priceColour(_ t: Double) -> UInt32 {
    HeatRamp.color(t: t)
}

/// Store count, inverted against price: `t` here is the value's
/// place on the count scale (0 = fewest, 1 = most), and more
/// stores is the green end — fewest red, most green.
func countColour(_ t: Double) -> UInt32 {
    HeatRamp.color(t: t.isFinite ? 1 - min(max(t, 0), 1) : t)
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
    /// Hoods with no store are left out of the values, so they
    /// shade solid no-data grey (the caller scopes to the town).
    static func countValues(_ places: [Place], areaId: String) -> [String: Double] {
        Dictionary(inTown(places, areaId: areaId).compactMap { place in
            place.hood.flatMap { hood in place.stores > 0 ? ("h:\(hood)", Double(place.stores)) : nil }
        }, uniquingKeysWith: { first, _ in first })
    }

    static func hoodId(fromPolygonId id: String) -> Int? {
        id.hasPrefix("h:") ? Int(id.dropFirst(2)) : nil
    }
}
