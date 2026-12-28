import XCTest
import ZiondataKit
@testable import Nadlan

/// Hot streets + Sexy Neighbourhoods: ranking gates, heat
/// direction, and the tolerant streets-file decoder. The file
/// comes from the website pipeline, so spellings vary; figures
/// never get invented to fill a gap.
final class HotTests: XCTestCase {
    private func decode(_ json: String) throws -> StreetsFile {
        try APIClient.decoder().decode(StreetsFile.self, from: Data(json.utf8))
    }

    func testStreetsFileDecodesSnakeCaseAndRanksDearestFirst() throws {
        let file = try decode("""
        {"town_code": 5000, "deals_through": "2026-09-17",
         "as_of": "2026-12-28", "period": "2024-2026",
         "streets": [
           {"name": "רחוב זול", "name_en": "Cheap St", "sales": 40,
            "median_ppm": 30000, "q25_ppm": 25000, "q75_ppm": 35000,
            "premium_pct": -46.2,
            "segments": [[[34.77, 32.06], [34.78, 32.07]]],
            "dots": [[34.775, 32.065]]},
           {"name": "רחוב יקר", "name_en": "Dear St", "sales": 25,
            "median_ppm": 90000, "premium_pct": 61.0,
            "segments": [[[34.76, 32.08], [34.77, 32.09]],
                         [[34.77, 32.09], [34.78, 32.10]]]},
           {"name": "רחוב דק", "sales": 2, "median_ppm": 200000},
           {"name": "רחוב בלי חציון", "sales": 90}
         ]}
        """)
        XCTAssertEqual(file.dealsThrough, "2026-09-17")
        XCTAssertEqual(file.asOf, "2026-12-28")
        XCTAssertEqual(file.period, "2024-2026")
        XCTAssertEqual(file.streets.count, 4)

        // Dearest first; the 2-sale street and the median-less
        // street are not ranked, however wild their figures.
        let ranked = file.ranked
        XCTAssertEqual(ranked.map(\.street.name), ["רחוב יקר", "רחוב זול"])
        // Heat direction: dearest red, cheapest green.
        XCTAssertEqual(ranked.first?.heat, HeatRamp.stops.last)
        XCTAssertEqual(ranked.last?.heat, HeatRamp.stops.first)
        let cheap = try XCTUnwrap(ranked.last?.street)
        XCTAssertEqual(cheap.q25Ppm, 25000)
        XCTAssertEqual(cheap.q75Ppm, 35000)
        XCTAssertEqual(cheap.premiumPct ?? 0, -46.2, accuracy: 0.001)
        XCTAssertEqual(cheap.segments.count, 1)
        XCTAssertEqual(cheap.dots.count, 1)
        XCTAssertEqual(ranked.first?.street.segments.count, 2)
    }

    func testStreetsFileAcceptsGeoJSONAndBareArray() throws {
        let geojson = try decode("""
        {"type": "FeatureCollection", "deals_through": "2026-09-17",
         "features": [
           {"type": "Feature",
            "properties": {"street": "דיזנגוף", "deals": 120, "ppm": 65000},
            "geometry": {"type": "MultiLineString",
                         "coordinates": [[[34.77, 32.07], [34.78, 32.08]]]}}]}
        """)
        XCTAssertEqual(geojson.ranked.count, 1)
        XCTAssertEqual(geojson.ranked.first?.street.name, "דיזנגוף")
        XCTAssertEqual(geojson.ranked.first?.street.sales, 120)
        XCTAssertEqual(geojson.ranked.first?.street.segments.count, 1)

        let bare = try decode("""
        [{"name": "הרצל", "n": 30, "median": 40000, "premium": 0.23,
          "geometry": {"type": "LineString",
                       "coordinates": [[34.77, 32.06], [34.78, 32.06]]}}]
        """)
        XCTAssertEqual(bare.ranked.count, 1)
        // A bare fraction premium is scaled to percent.
        XCTAssertEqual(bare.ranked.first?.street.premiumPct ?? 0, 23, accuracy: 0.001)
        XCTAssertEqual(bare.ranked.first?.street.segments.count, 1)
        XCTAssertNil(bare.dealsThrough)
    }

    /// The exact shape `build_streets.py` emits: town `code` on
    /// every street (never an id), fitted segments, parcel dots
    /// with a sales count, badge, captions, recent sales.
    func testPipelineShapeDecodes() throws {
        let file = try decode("""
        {"code": 5000, "settlement": "תל אביב -יפו",
         "deals_through": "2026-09-17", "window_months": 24,
         "min_sales": 8, "placed": 1, "total": 1,
         "caption": {"line": "Each line is fitted through the centres of the sale parcels (the dots)"},
         "streets": [
           {"rank": 1, "code": 5000, "settlement": "תל אביב -יפו",
            "street": "רוטשילד", "hood": "לב העיר", "sales": 42,
            "median_ppm": 72000, "q25_ppm": 60000, "q75_ppm": 85000,
            "median_amount": 5200000, "town_median_ppm": 55843,
            "premium_town_pct": 28.9, "hood_median_ppm": 68000,
            "premium_hood_pct": 5.9,
            "segments": [[[34.77, 32.06], [34.78, 32.07]]],
            "dots": [[34.775, 32.065, 3], [34.776, 32.066, 1]],
            "badge": [34.775, 32.065], "placed": true,
            "recent": [{"date": "2026-08-01", "address": "רוטשילד 10",
                        "rooms": 3.5, "area_m2": 82.0,
                        "amount": 5900000, "ppm": 71951}]}],
         "hoods": [], "hoods_below_min": 4, "hood_min_sales": 5}
        """)
        XCTAssertEqual(file.dealsThrough, "2026-09-17")
        XCTAssertTrue(file.period?.contains("24") == true)
        XCTAssertTrue(file.captionLine?.contains("fitted") == true)
        let street = try XCTUnwrap(file.ranked.first?.street)
        XCTAssertEqual(street.id, "1|רוטשילד")  // not the town code
        XCTAssertEqual(street.hood, "לב העיר")
        XCTAssertEqual(street.premiumPct ?? 0, 28.9, accuracy: 0.001)
        XCTAssertEqual(street.premiumHoodPct ?? 0, 5.9, accuracy: 0.001)
        XCTAssertEqual(street.dots.count, 2)
        XCTAssertEqual(street.badge?.count, 2)
        XCTAssertEqual(street.placed, true)
        XCTAssertEqual(street.recent.first?.amount, 5900000)
        XCTAssertEqual(street.recent.first?.areaM2, 82)
    }

    func testEmptyAndUnrankableFilesRankNothing() throws {
        XCTAssertTrue(try decode(#"{"streets": []}"#).ranked.isEmpty)
        XCTAssertTrue(try decode(#"[]"#).ranked.isEmpty)
        // The street gate is 8 sales (not the 5-sale hood gate):
        // 7 stated sales never rank, however dear.
        XCTAssertEqual(HotStreet.minSales, 8)
        let thin = try decode(#"{"streets": [{"name": "x", "sales": 7, "median_ppm": 1}]}"#)
        XCTAssertTrue(thin.ranked.isEmpty)
        // Sales unstated: not ranked either -- the gate cannot
        // be shown to hold without the count.
        let unstated = try decode(#"{"streets": [{"name": "x", "median_ppm": 50000}]}"#)
        XCTAssertTrue(unstated.ranked.isEmpty)
        // Exactly 8 sales ranks.
        let gated = try decode(#"{"streets": [{"name": "x", "sales": 8, "median_ppm": 50000}]}"#)
        XCTAssertEqual(gated.ranked.count, 1)
    }

    func testSexyHoodsRankDearestFirstWithGate() throws {
        let snapshot = try Snapshot.load()
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        let sexy = snapshot.sexyHoods(of: telAviv)
        XCTAssertFalse(sexy.isEmpty)
        // Every ranked hood clears the 5-sale gate, dearest first.
        XCTAssertTrue(sexy.allSatisfy { $0.hood.deals >= Gate.hoodSales })
        XCTAssertEqual(sexy.map(\.ppm), sexy.map(\.ppm).sorted(by: >))
        // Dearest hood is the red end of the within-town scale,
        // cheapest ranked hood the green end.
        XCTAssertEqual(sexy.first?.heat, HeatRamp.stops.last)
        XCTAssertEqual(sexy.last?.heat, HeatRamp.stops.first)
        // Hood polygons: solid everywhere, grey under the gate.
        let polygons = snapshot.hoodPolygons(of: telAviv)
        XCTAssertEqual(polygons.count, snapshot.hoods(of: telAviv).count)
        XCTAssertTrue(polygons.allSatisfy { $0.style.fillAlpha == 1.0 })
        let greyIDs = Set(polygons.filter { $0.style.fill == HeatRamp.noData }.map(\.id))
        for hood in snapshot.hoods(of: telAviv) where hood.headlinePpm == nil {
            XCTAssertTrue(greyIDs.contains("hood:\(hood.id)"), hood.name)
        }
    }
}
