import XCTest
@testable import ZiondataKit

/// The canonical green→red ramp (2026-12-28): solid fills, grey
/// no-data, one direction rule per metric kind. These pins are
/// deliberate — changing a stop changes every app at once.
final class HeatRampTests: XCTestCase {
    func testCanonicalStopsAndSolidAlpha() {
        XCTAssertEqual(HeatRamp.stops,
                       [0x0F7A45, 0x8CC63F, 0xF2C14E, 0xEF8A4C, 0xD63B3B])
        XCTAssertEqual(HeatRamp.noData, 0x8A8A8A)
        XCTAssertEqual(HeatRamp.solidAlpha, 1.0)
        XCTAssertEqual(MapShapeStyle.heat(t: 0).fillAlpha, 1.0)
        XCTAssertEqual(MapShapeStyle.noData().fill, 0x8A8A8A)
        XCTAssertEqual(MapShapeStyle.noData().fillAlpha, 1.0)
        // The kit default fill is solid too: no half-shading.
        XCTAssertEqual(MapShapeStyle(fill: 0x123456).fillAlpha, 1.0)
    }

    func testColorInterpolationAndClamping() {
        XCTAssertEqual(HeatRamp.color(t: 0), 0x0F7A45)      // green end
        XCTAssertEqual(HeatRamp.color(t: 0.25), 0x8CC63F)
        XCTAssertEqual(HeatRamp.color(t: 0.5), 0xF2C14E)    // yellow middle
        XCTAssertEqual(HeatRamp.color(t: 0.75), 0xEF8A4C)
        XCTAssertEqual(HeatRamp.color(t: 1), 0xD63B3B)      // red end
        XCTAssertEqual(HeatRamp.color(t: -3), 0x0F7A45)     // clamped
        XCTAssertEqual(HeatRamp.color(t: 7), 0xD63B3B)
        // Halfway green→lime interpolates per channel.
        XCTAssertEqual(HeatRamp.color(t: 0.125), 0x4EA042)
        // Non-finite is no data, never a mid-ramp guess.
        XCTAssertEqual(HeatRamp.color(t: .nan), HeatRamp.noData)
        XCTAssertEqual(HeatRamp.color(t: .infinity), HeatRamp.noData)
    }

    func testDirectionRules() {
        let scale = (lo: 10.0, hi: 20.0)
        // Price-like: low green, high red.
        XCTAssertEqual(HeatRamp.color(value: 10, scale: scale), 0x0F7A45)
        XCTAssertEqual(HeatRamp.color(value: 20, scale: scale), 0xD63B3B)
        // Yield / store-count / speed-like: high green, low red.
        XCTAssertEqual(HeatRamp.color(value: 20, scale: scale, inverted: true), 0x0F7A45)
        XCTAssertEqual(HeatRamp.color(value: 10, scale: scale, inverted: true), 0xD63B3B)
        // Change on a symmetric scale: falling green, zero middle,
        // rising red.
        let change = (lo: -10.0, hi: 10.0)
        XCTAssertEqual(HeatRamp.color(value: -10, scale: change), 0x0F7A45)
        XCTAssertEqual(HeatRamp.color(value: 0, scale: change), 0xF2C14E)
        XCTAssertEqual(HeatRamp.color(value: 10, scale: change), 0xD63B3B)
        // Outliers clamp to the end colour; degenerate is middle.
        XCTAssertEqual(HeatRamp.color(value: 999, scale: scale), 0xD63B3B)
        XCTAssertEqual(HeatRamp.color(value: 5, scale: (lo: 5, hi: 5)), 0xF2C14E)
        XCTAssertEqual(HeatRamp.color(value: .nan, scale: scale), HeatRamp.noData)
    }

    func testLegendStopsMatchDirection() {
        XCTAssertEqual(HeatRamp.legendStops(), HeatRamp.stops)
        XCTAssertEqual(HeatRamp.legendStops(inverted: true),
                       Array(HeatRamp.stops.reversed()))
    }

    func testPercentileScale() {
        XCTAssertNil(HeatRamp.scale(of: []))
        XCTAssertNil(HeatRamp.scale(of: [.nan, .infinity]))
        // 5th–95th percentile of 0...100 in steps of 10.
        let values = stride(from: 0.0, through: 100.0, by: 10).map { $0 }
        let scale = HeatRamp.scale(of: values)
        XCTAssertEqual(scale?.lo ?? -1, 5, accuracy: 0.001)
        XCTAssertEqual(scale?.hi ?? -1, 95, accuracy: 0.001)
        // Diverging is symmetric about zero.
        let change = HeatRamp.scale(of: [-30, -10, 0, 5, 12], diverging: true)
        XCTAssertEqual(change?.lo ?? 0, -(change?.hi ?? 1), accuracy: 0.001)
        XCTAssertEqual(HeatRamp.scale(of: [0, 0, 0], diverging: true)?.hi, 1)
        // Two values: the values themselves.
        XCTAssertEqual(HeatRamp.scale(of: [3, 9])?.lo, 3)
        XCTAssertEqual(HeatRamp.scale(of: [3, 9])?.hi, 9)
    }

    // MARK: - MapLine width and tap selection

    func testLineDistanceToSegment() {
        // East-west street at lat 32, lon 34.7→34.8 (~9.4 km).
        let street = MapLine(id: "s", path: [[34.7, 32.0], [34.8, 32.0]],
                             color: 0xD63B3B, width: 6)
        XCTAssertEqual(street.width, 6)
        // On the line: ~0. ~111 m north of its middle: ~111 m
        // (0.001° of latitude), not the distance to an endpoint.
        XCTAssertEqual(street.distanceMetres(lat: 32.0, lon: 34.75) ?? -1, 0, accuracy: 1)
        XCTAssertEqual(street.distanceMetres(lat: 32.001, lon: 34.75) ?? -1, 111, accuracy: 2)
        // Past the end, distance is to the endpoint.
        let pastEnd = street.distanceMetres(lat: 32.0, lon: 34.81) ?? -1
        XCTAssertGreaterThan(pastEnd, 900)
        XCTAssertLessThan(pastEnd, 1000)
        // One-point line, empty line, non-finite query.
        let dot = MapLine(id: "d", path: [[34.75, 32.0]])
        XCTAssertEqual(dot.distanceMetres(lat: 32.001, lon: 34.75) ?? -1, 111, accuracy: 2)
        XCTAssertNil(MapLine(id: "e", path: []).distanceMetres(lat: 32, lon: 34.75))
        XCTAssertNil(street.distanceMetres(lat: .nan, lon: 34.75))
        // Malformed points are skipped, not fatal.
        let messy = MapLine(id: "m", path: [[34.7], [.nan, 32], [34.7, 32], [34.8, 32]])
        XCTAssertEqual(messy.distanceMetres(lat: 32, lon: 34.75) ?? -1, 0, accuracy: 1)
    }

    func testLineHitTestNearestWithinTolerance() {
        let near = MapLine(id: "near", path: [[34.7, 32.0], [34.8, 32.0]])
        let far = MapLine(id: "far", path: [[34.7, 32.01], [34.8, 32.01]])
        // ~55 m north of `near`, ~1 km south of `far`.
        XCTAssertEqual(MapLine.hitTest(lat: 32.0005, lon: 34.75,
                                       in: [far, near], toleranceMetres: 100)?.id, "near")
        // Outside tolerance: no selection, however close it looks.
        XCTAssertNil(MapLine.hitTest(lat: 32.0005, lon: 34.75,
                                     in: [near], toleranceMetres: 10))
        XCTAssertNil(MapLine.hitTest(lat: 32.0, lon: 34.75,
                                     in: [near], toleranceMetres: .nan))
        // Exact tie goes to the later (topmost) line.
        let twin = MapLine(id: "twin", path: near.path)
        XCTAssertEqual(MapLine.hitTest(lat: 32.0, lon: 34.75,
                                       in: [near, twin], toleranceMetres: 100)?.id, "twin")
    }
}
