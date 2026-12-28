import XCTest
import ZiondataKit
@testable import Bus2

final class DirectionTests: XCTestCase {
    private func bus(speed: Double?, heading: Double?, bearing: Double?) -> Bus {
        Bus(id: "b1", lat: 32.08, lon: 34.78, speed: speed, line: "5", lineRef: 1,
            operatorRef: "3", operatorName: "Dan", from: "A", to: "B", at: nil,
            delayMin: nil, headingDeg: heading, moveSpeedMps: nil,
            bearing: bearing, delayKnown: nil)
    }

    func testBusHeadingNeedsMovementAndNormalizes() {
        XCTAssertEqual(RouteDirection.busHeading(bus(speed: 20, heading: 370, bearing: nil)), 10)
        XCTAssertEqual(RouteDirection.busHeading(bus(speed: 20, heading: nil, bearing: -90)), 270)
        XCTAssertNil(RouteDirection.busHeading(bus(speed: 0, heading: 90, bearing: nil)))
        XCTAssertNil(RouteDirection.busHeading(bus(speed: 20, heading: nil, bearing: nil)))
        XCTAssertNil(RouteDirection.busHeading(bus(speed: nil, heading: 90, bearing: nil)))
    }

    func testCompassWinds() {
        XCTAssertNotNil(RouteDirection.compass(0))
        XCTAssertNotEqual(RouteDirection.compass(0), RouteDirection.compass(90))
        XCTAssertEqual(RouteDirection.compass(359), RouteDirection.compass(1))
        XCTAssertEqual(RouteDirection.compass(45), RouteDirection.compass(405))
        XCTAssertNil(RouteDirection.compass(.nan))
    }

    func testArrowsPointAlongRoute() {
        // Due north, ~2.2 km: arrows head north (0 degrees).
        let north = RouteDirection.arrows(path: [[34.78, 32.06], [34.78, 32.08]])
        XCTAssertFalse(north.isEmpty)
        XCTAssertTrue(north.allSatisfy { $0.heading < 1 || $0.heading > 359 })
        XCTAssertTrue(north.allSatisfy { (32.06...32.08).contains($0.lat) })
        // Due east: heading 90. Reversed path flips the arrows.
        let east = RouteDirection.arrows(path: [[34.76, 32.08], [34.80, 32.08]])
        XCTAssertTrue(east.allSatisfy { abs($0.heading - 90) < 1 })
        let west = RouteDirection.arrows(path: [[34.80, 32.08], [34.76, 32.08]])
        XCTAssertTrue(west.allSatisfy { abs($0.heading - 270) < 1 })
        // Too short / degenerate paths get no arrows, never a guess.
        XCTAssertTrue(RouteDirection.arrows(path: [[34.78, 32.08], [34.7801, 32.0801]]).isEmpty)
        XCTAssertTrue(RouteDirection.arrows(path: [[34.78, 32.08]]).isEmpty)
        XCTAssertTrue(RouteDirection.arrows(path: []).isEmpty)
    }

    func testArrowsAreCappedAndSpaced() {
        // ~55 km north: capped, not one arrow per segment.
        let arrows = RouteDirection.arrows(path: [[34.78, 31.8], [34.78, 32.3]])
        XCTAssertEqual(arrows.count, 36)
        let lats = arrows.map(\.lat)
        XCTAssertEqual(lats, lats.sorted())
    }

    func testNextStopsAlongRoute() {
        let stops = [(name: "A", lat: 32.06, lon: 34.78),
                     (name: "B", lat: 32.07, lon: 34.78),
                     (name: "C", lat: 32.08, lon: 34.78),
                     (name: "D", lat: 32.09, lon: 34.78)]
        // Halfway between A and B.
        let progress = RouteDirection.progress(lat: 32.065, lon: 34.78, stops: stops)
        XCTAssertEqual(progress?.nextStops.map(\.name), ["B", "C", "D"])
        XCTAssertEqual(progress?.nextStops.first?.index, 1)
        XCTAssertEqual(progress?.fraction ?? 0, 1.0 / 6.0, accuracy: 0.02)
        XCTAssertLessThan(progress?.offRouteMetres ?? 999, 5)
        // Past the terminus: no next stops.
        XCTAssertTrue(RouteDirection.progress(lat: 32.095, lon: 34.78, stops: stops)?
            .nextStops.isEmpty ?? false)
    }

    func testNextStopsRefusedWhenOffRoute() {
        let stops = [(name: "A", lat: 32.06, lon: 34.78),
                     (name: "B", lat: 32.08, lon: 34.78)]
        // ~2 km east of the line: too far to name a next stop.
        let progress = RouteDirection.progress(lat: 32.07, lon: 34.80, stops: stops)
        XCTAssertTrue(progress?.nextStops.isEmpty ?? false)
        XCTAssertGreaterThan(progress?.offRouteMetres ?? 0, 600)
        XCTAssertNil(RouteDirection.progress(lat: .nan, lon: 34.78, stops: stops))
        XCTAssertNil(RouteDirection.progress(lat: 32.07, lon: 34.78, stops: [stops[0]]))
    }
}
