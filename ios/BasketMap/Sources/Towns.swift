import Foundation
import SwiftUI
import ZiondataKit

/// One municipal area (town or regional council) from `/api/geo/areas`:
/// the OpenStreetMap boundary the websites shade. Neighbourhood outlines
/// are not served in production (`/api/geo/hoods` 404s), so towns are
/// the finest area this app draws; nothing finer is invented.
struct TownArea: Decodable, Sendable, Identifiable {
    let id: String
    let nameEn: String
    let nameHe: String
    let regional: Bool
    let lat: Double
    let lon: Double
    let parts: [MapPolygonPart]

    var name: String { AppLanguage.isHebrew ? nameHe : nameEn }
    var otherName: String { AppLanguage.isHebrew ? nameEn : nameHe }

    /// Bounding box as a map focus, from the outer rings.
    var focus: MapArea? {
        var south = Double.infinity, north = -Double.infinity
        var west = Double.infinity, east = -Double.infinity
        for part in parts {
            for pair in part.outer where pair.count >= 2 {
                west = min(west, pair[0]); east = max(east, pair[0])
                south = min(south, pair[1]); north = max(north, pair[1])
            }
        }
        guard south.isFinite else { return nil }
        return MapArea(lat: (south + north) / 2, lon: (west + east) / 2,
                       latSpan: max((north - south) * 1.15, 0.02),
                       lonSpan: max((east - west) * 1.15, 0.02))
    }

    private enum CodingKeys: String, CodingKey { case properties, geometry }
    private struct Properties: Decodable {
        let areaId: String
        let nameHe: String
        let nameEn: String
        let regional: Bool
        let lat: Double
        let lon: Double
    }
    private struct Geometry: Decodable {
        let type: String
        let polygon: [[[Double]]]?
        let multiPolygon: [[[[Double]]]]?

        private enum CodingKeys: String, CodingKey { case type, coordinates }
        init(from decoder: Decoder) throws {
            let box = try decoder.container(keyedBy: CodingKeys.self)
            type = try box.decode(String.self, forKey: .type)
            if type == "MultiPolygon" {
                multiPolygon = try box.decode([[[[Double]]]].self, forKey: .coordinates)
                polygon = nil
            } else {
                polygon = try box.decode([[[Double]]].self, forKey: .coordinates)
                multiPolygon = nil
            }
        }
    }

    init(from decoder: Decoder) throws {
        let box = try decoder.container(keyedBy: CodingKeys.self)
        let props = try box.decode(Properties.self, forKey: .properties)
        let geometry = try box.decode(Geometry.self, forKey: .geometry)
        id = props.areaId
        nameEn = props.nameEn
        nameHe = props.nameHe
        regional = props.regional
        lat = props.lat
        lon = props.lon
        if let multi = geometry.multiPolygon {
            parts = multi.compactMap { rings in
                rings.isEmpty ? nil : MapPolygonPart(outer: rings[0], holes: Array(rings.dropFirst()))
            }
        } else if let rings = geometry.polygon, !rings.isEmpty {
            parts = [MapPolygonPart(outer: rings[0], holes: Array(rings.dropFirst()))]
        } else {
            parts = []
        }
    }

    /// For tests and previews.
    init(id: String, nameEn: String, nameHe: String, regional: Bool = false,
         lat: Double = 0, lon: Double = 0, parts: [MapPolygonPart] = []) {
        self.id = id; self.nameEn = nameEn; self.nameHe = nameHe
        self.regional = regional; self.lat = lat; self.lon = lon; self.parts = parts
    }
}

struct GeoAreas: Decodable, Sendable {
    let features: [TownArea]
}

/// `/api/map/areas`: how many live stores each area holds.
struct AreaCounts: Decodable, Sendable {
    struct Row: Decodable, Sendable {
        let areaId: String
        let stores: Int
    }
    let max: Int
    let areas: [Row]

    var byId: [String: Int] { Dictionary(uniqueKeysWithValues: areas.map { ($0.areaId, $0.stores) }) }
}

/// The OG choropleth ramps (apps/supermarkets/config.py), interpolated
/// in plain RGB. Counts use the blue ramp on a log scale; a price gap
/// uses green → amber → red, clamped like the website.
enum TownShade {
    static let countRamp: [UInt32] = [0xDBE7F6, 0xA9C4E8, 0x6F97D3, 0x3F6CB5, 0x1F437F]
    static let gapRamp: [UInt32] = [0x0F7A45, 0xF2C14E, 0xD63B3B]

    static func interpolate(_ ramp: [UInt32], _ t: Double) -> UInt32 {
        guard ramp.count > 1 else { return ramp.first ?? 0 }
        let clamped = min(max(t, 0), 1) * Double(ramp.count - 1)
        let index = min(Int(clamped), ramp.count - 2)
        let f = clamped - Double(index)
        func channel(_ colour: UInt32, _ shift: UInt32) -> Double {
            Double((colour >> shift) & 0xFF)
        }
        var out: UInt32 = 0
        for shift in [UInt32(16), 8, 0] {
            let value = channel(ramp[index], shift) * (1 - f) + channel(ramp[index + 1], shift) * f
            out |= UInt32(value.rounded()) << shift
        }
        return out
    }

    /// Log scale, as OG: one store is the palest blue, the biggest town
    /// the deepest. Nil when the area has no stores (drawn unshaded).
    static func countColour(stores: Int, max: Int) -> UInt32? {
        guard stores > 0, max > 0 else { return nil }
        let t = max <= 1 ? 1.0 : log(Double(stores)) / log(Double(max))
        return interpolate(countRamp, t)
    }

    /// Gap in percent against the typical total; `limit` is the clamp,
    /// as OG (90th percentile of |gap|, bounded 5–30%).
    static func gapColour(gapPercent: Double, limit: Double) -> UInt32 {
        let t = limit > 0 ? min(max(gapPercent / limit, -1), 1) : 0
        return interpolate(gapRamp, (t + 1) / 2)
    }

    static func gapLimit(gaps: [Double]) -> Double {
        let sorted = gaps.map(abs).sorted()
        guard !sorted.isEmpty else { return 5 }
        let p90 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.9))]
        return min(max(p90, 5), 30)
    }

    /// Shaded style on the app's dark basemap: the OG fill is 88% opaque
    /// on a light map; here a slightly clearer fill keeps streets
    /// legible under the town while the ramp still reads.
    static func style(colour: UInt32?) -> MapShapeStyle {
        if let colour {
            return MapShapeStyle(fill: colour, fillAlpha: 0.62, stroke: 0xFFFFFF,
                                 strokeAlpha: 0.45, lineWidth: 0.8, selectedStroke: 0xE0AB48)
        }
        // No data: outline only, so the country stays legible (OG underlay).
        return MapShapeStyle(fill: 0x17201B, fillAlpha: 0.08, stroke: 0x8C948F,
                             strokeAlpha: 0.4, lineWidth: 0.6, selectedStroke: 0xE0AB48)
    }

    static func polygons(areas: [TownArea], colours: [String: UInt32?],
                         selectedId: String?) -> [MapPolygon] {
        // Regional councils first, towns over them (array order is draw order).
        areas.sorted { $0.regional && !$1.regional }.map { area in
            MapPolygon(id: area.id, parts: area.parts,
                       style: style(colour: colours[area.id] ?? nil),
                       selected: area.id == selectedId)
        }
    }
}

/// A store's address exactly as far as the chain feed states it — and
/// no further. The feed gives a street address for most stores, only a
/// town for some, and nothing for a few; a missing street is shown as
/// unknown, never filled in from the town centre or the store name.
enum StoreAddress {
    static func clean(_ text: String?) -> String? {
        guard let text else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// The street part, or nil when the feed gives none. An "address"
    /// that is only the town's own name (169 live stores) is not a
    /// street address and reads as unknown.
    static func street(address: String?, city: String?, cityEn: String? = nil) -> String? {
        guard let street = clean(address) else { return nil }
        if street == clean(city) || street == clean(cityEn) { return nil }
        return street
    }

    /// "Herzl 5, Haifa" / "הרצל 5, חיפה" when both are known; the town
    /// alone when only the town is known; nil when neither is.
    static func line(address: String?, city: String?, cityEn: String? = nil) -> String? {
        let town = AppLanguage.isHebrew ? (clean(city) ?? clean(cityEn)) : (clean(cityEn) ?? clean(city))
        let street = street(address: address, city: city, cityEn: cityEn)
        switch (street, town) {
        case let (street?, town?): return "\(street), \(town)"
        case let (street?, nil): return street
        case let (nil, town?): return town
        case (nil, nil): return nil
        }
    }
}

/// What is known about one store's place, for the detail sheet. Every
/// field is the feed's own words; unknowns stay unknown.
struct StorePlace: Identifiable {
    let id: String
    let banner: String
    let storeName: String?
    let address: String?
    let city: String?
    let cityEn: String?
    /// "street" (geocoded from the street address), "town" (only the
    /// town is known; the pin is fanned around its centre), or nil
    /// when the store has no pin at all.
    let pin: String?
    let locationHow: String?

    var street: String? { StoreAddress.street(address: address, city: city, cityEn: cityEn) }
    var town: String? {
        AppLanguage.isHebrew ? (StoreAddress.clean(city) ?? StoreAddress.clean(cityEn))
            : (StoreAddress.clean(cityEn) ?? StoreAddress.clean(city))
    }
}

/// Store detail: full address and town when the feed gives them, an
/// honest unknown when it does not, and what the map pin really means.
struct StoreDetailView: View {
    let place: StorePlace

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text(place.banner).font(.headline)
                    if let name = StoreAddress.clean(place.storeName), name != place.banner {
                        Text(name).foregroundStyle(Theme.ink2)
                    }
                }
                Section(tr("Address", "כתובת")) {
                    if let street = place.street {
                        Text(street)
                    } else {
                        Text(tr("Street address unknown — the chain's file does not give one.",
                                "כתובת הרחוב אינה ידועה — קובץ הרשת אינו נותן אותה."))
                            .foregroundStyle(Theme.amber)
                    }
                    if let town = place.town {
                        LabeledContent(tr("Town", "יישוב"), value: town)
                    } else {
                        Text(tr("Town unknown — the chain's file does not give one.",
                                "היישוב אינו ידוע — קובץ הרשת אינו נותן אותו."))
                            .foregroundStyle(Theme.amber)
                    }
                    Text(tr("Address and town are the chain feed's own words, shown as given.",
                            "הכתובת והיישוב הם כפי שהרשת מסרה אותם, ללא שינוי."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                }
                Section(tr("Map pin", "סיכה במפה")) {
                    switch place.pin {
                    case "street":
                        Text(tr("Placed on its street, geocoded from the address above.",
                                "ממוקמת ברחוב שלה, לפי הכתובת שלמעלה."))
                    case "town":
                        Text(tr("Only the town is known, so the pin sits near the town centre. It is not the shop's exact spot.",
                                "ידוע רק היישוב, ולכן הסיכה ליד מרכז היישוב. זה אינו המיקום המדויק של החנות."))
                            .foregroundStyle(Theme.amber)
                    default:
                        Text(tr("No pin: this store's town could not be placed, so it is not shown on the map.",
                                "אין סיכה: לא ניתן למקם את יישוב החנות, ולכן היא אינה מופיעה במפה."))
                            .foregroundStyle(Theme.amber)
                    }
                    if let how = StoreAddress.clean(place.locationHow) {
                        Text(how).font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
            }
            .ziondataList()
            .navigationTitle(tr("Store", "חנות"))
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

/// Ramp legend naming the scale ends and what unshaded means, as OG.
struct TownLegend: View {
    let lowLabel: String
    let highLabel: String
    let ramp: [UInt32]

    var body: some View {
        HStack(spacing: 6) {
            Text(lowLabel).font(.caption2)
            HStack(spacing: 0) {
                ForEach(Array(ramp.enumerated()), id: \.offset) { _, colour in
                    Rectangle().fill(Color(hex: colour).opacity(0.85)).frame(width: 18, height: 8)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 2))
            Text(highLabel).font(.caption2)
            Text(tr("· unshaded: no stores", "· ללא הצללה: אין חנויות"))
                .font(.caption2).foregroundStyle(Theme.ink2)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(Theme.surface.opacity(0.9), in: RoundedRectangle(cornerRadius: 8))
    }
}
