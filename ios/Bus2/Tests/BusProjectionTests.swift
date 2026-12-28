import XCTest
import ZiondataKit
@testable import Bus2

/// Predicted movement: the web bus2 projection (decayed, tau 90 s,
/// 3-minute horizon cap, reports 15-240 s old) ported to iOS.
final class BusProjectionTests: XCTestCase {
    private let now = Date(timeIntervalSince1970: 1_800_000_000)

    private func bus(ageSeconds: Double? = 90, lat: Double = 32.08, lon: Double = 34.78,
                     speedKmh: Double? = 36, delayMin: Int? = 0,
                     headingDeg: Double? = 0, moveSpeedMps: Double? = 10,
                     bearing: Double? = nil, delayKnown: Bool? = nil) -> Bus {
        let at = ageSeconds.map {
            ISO8601DateFormatter().string(from: now.addingTimeInterval(-$0))
        }
        return Bus(id: "v", lat: lat, lon: lon, speed: speedKmh, line: "5", lineRef: nil,
                   operatorRef: nil, operatorName: nil, from: nil, to: "Dest", at: at,
                   delayMin: delayMin, headingDeg: headingDeg, moveSpeedMps: moveSpeedMps,
                   bearing: bearing, delayKnown: delayKnown)
    }

    private func estimate(_ bus: Bus) -> BusProjection.Position? {
        BusProjection.estimatedPosition(bus, now: now)
    }

    func testDecayedProjectionNorth() throws {
        // 10 m/s, 90 s old: 10 * 90 * (1 - e^-1) = 569 m due north.
        let est = try XCTUnwrap(estimate(bus()))
        XCTAssertEqual(est.distanceMetres, 568.9, accuracy: 0.5)
        XCTAssertEqual(est.lat, 32.08 + 568.9 / 111_320, accuracy: 0.00001)
        XCTAssertEqual(est.lon, 34.78, accuracy: 0.0000001)
        XCTAssertEqual(est.reportAgeSeconds, 90, accuracy: 1)
    }

    func testAgeBounds() {
        XCTAssertNil(estimate(bus(ageSeconds: 14)))   // fresh report: show it as-is
        XCTAssertNotNil(estimate(bus(ageSeconds: 15)))
        XCTAssertNotNil(estimate(bus(ageSeconds: 240)))
        XCTAssertNil(estimate(bus(ageSeconds: 241)))  // stale: no guessing
        XCTAssertNil(estimate(bus(ageSeconds: nil)))  // no report time
    }

    func testHorizonCappedAtThreeMinutes() throws {
        // Past 180 s the projection stops growing, however old the
        // report (up to the 240 s cut-off): the cap, not the age.
        let at180 = try XCTUnwrap(estimate(bus(ageSeconds: 180)))
        let at240 = try XCTUnwrap(estimate(bus(ageSeconds: 240)))
        XCTAssertEqual(at180.distanceMetres, at240.distanceMetres, accuracy: 0.001)
        XCTAssertEqual(at240.distanceMetres, 10 * 90 * (1 - exp(-2.0)), accuracy: 0.5)
        // And decay means it is well under 3 minutes at full speed.
        XCTAssertLessThan(at240.distanceMetres, 10 * 180)
    }

    func testSpeedBoundsAndMinimumDistance() {
        XCTAssertNotNil(estimate(bus(moveSpeedMps: 1)))
        XCTAssertNil(estimate(bus(speedKmh: nil, moveSpeedMps: 0.99)))
        XCTAssertNotNil(estimate(bus(moveSpeedMps: 25)))
        XCTAssertNil(estimate(bus(moveSpeedMps: 25.01)))
        XCTAssertNil(estimate(bus(moveSpeedMps: .nan)))
        // 1 m/s for 15 s decays to ~14 m: too small to call estimated.
        XCTAssertNil(estimate(bus(ageSeconds: 15, moveSpeedMps: 1)))
    }

    func testMissingFieldsAndWebFallbacks() throws {
        XCTAssertNil(estimate(bus(headingDeg: nil)))                    // no heading at all
        XCTAssertNil(estimate(bus(headingDeg: .infinity)))
        XCTAssertNotNil(estimate(bus(headingDeg: nil, bearing: 90)))    // bearing fallback
        // Derived heading wins over the vehicle's own bearing.
        let east = try XCTUnwrap(estimate(bus(headingDeg: 90, bearing: 0)))
        XCTAssertGreaterThan(east.lon, 34.78)
        XCTAssertEqual(east.lat, 32.08, accuracy: 0.0000001)
        // No derived speed: the report's own speed (36 km/h = 10 m/s).
        let fallback = try XCTUnwrap(estimate(bus(moveSpeedMps: nil)))
        XCTAssertEqual(fallback.distanceMetres, 568.9, accuracy: 0.5)
        // A stopped report has no speed fallback, and a derived speed
        // wins over the report's speed when both are present.
        XCTAssertNil(estimate(bus(speedKmh: 0, moveSpeedMps: nil)))
        XCTAssertNil(estimate(bus(speedKmh: nil, moveSpeedMps: nil)))
        let derived = try XCTUnwrap(estimate(bus(speedKmh: 3.6, moveSpeedMps: 10)))
        XCTAssertEqual(derived.distanceMetres, 568.9, accuracy: 0.5)
    }

    func testHeadingWrap() throws {
        let north = try XCTUnwrap(estimate(bus(headingDeg: 0)))
        for wrapped in [360.0, 720.0, -360.0] {
            let est = try XCTUnwrap(estimate(bus(headingDeg: wrapped)))
            XCTAssertEqual(est.lat, north.lat, accuracy: 0.0000001, "\(wrapped)")
            XCTAssertEqual(est.lon, north.lon, accuracy: 0.0000001, "\(wrapped)")
        }
        let west = try XCTUnwrap(estimate(bus(headingDeg: -90)))
        let west270 = try XCTUnwrap(estimate(bus(headingDeg: 270)))
        XCTAssertLessThan(west.lon, 34.78)
        XCTAssertEqual(west.lon, west270.lon, accuracy: 0.0000001)
        let east = try XCTUnwrap(estimate(bus(headingDeg: 450)))
        XCTAssertGreaterThan(east.lon, 34.78)
    }

    func testMovementFieldsDecodeAndOldAnswersStillWork() throws {
        let fresh = #"{"id": "v", "lat": 32.08, "lon": 34.78, "speed": 36, "delay_min": 0, "#
            + #""heading_deg": 123.4, "move_speed_mps": 9.5, "bearing": 120, "delay_known": false}"#
        let decoded = try APIClient.decoder().decode(Bus.self, from: Data(fresh.utf8))
        XCTAssertEqual(decoded.headingDeg, 123.4)
        XCTAssertEqual(decoded.moveSpeedMps, 9.5)
        XCTAssertEqual(decoded.bearing, 120)
        XCTAssertEqual(decoded.delayKnown, false)

        // Server sends explicit nulls when it cannot derive movement.
        let nulls = #"{"id": "v", "lat": 1, "lon": 2, "heading_deg": null, "move_speed_mps": null}"#
        let nullDecoded = try APIClient.decoder().decode(Bus.self, from: Data(nulls.utf8))
        XCTAssertNil(nullDecoded.headingDeg)
        XCTAssertNil(nullDecoded.moveSpeedMps)

        // Older server / disk cache: fields absent entirely.
        let old = #"{"id": "v", "lat": 1, "lon": 2, "delay_min": 0}"#
        let oldDecoded = try APIClient.decoder().decode(Bus.self, from: Data(old.utf8))
        XCTAssertNil(oldDecoded.headingDeg)
        XCTAssertNil(oldDecoded.delayKnown)
    }

    func testDelayHonesty() {
        XCTAssertEqual(BusProjection.delayState(bus(delayMin: 7, delayKnown: true)), .late(minutes: 7))
        // A measured late bus is late even if the flag says otherwise,
        // as in the web popup.
        XCTAssertEqual(BusProjection.delayState(bus(delayMin: 7, delayKnown: false)), .late(minutes: 7))
        // Explicitly unmeasured: unknown, never on time.
        XCTAssertEqual(BusProjection.delayState(bus(delayMin: 0, delayKnown: false)), .unknown)
        XCTAssertEqual(BusProjection.delayState(bus(delayMin: nil, delayKnown: false)), .unknown)
        // Older server (no flag) and small measured delays: no claim.
        XCTAssertEqual(BusProjection.delayState(bus(delayMin: 0, delayKnown: nil)), .unremarkable)
        XCTAssertEqual(BusProjection.delayState(bus(delayMin: 3, delayKnown: true)), .unremarkable)
    }

    func testEstimatedPinTreatment() {
        let estimated = busItem(bus(), now: now)
        XCTAssertTrue(estimated.estimatedRing)
        XCTAssertFalse(estimated.ring)
        XCTAssertGreaterThan(estimated.lat, 32.08)
        XCTAssertEqual(estimated.opacity, 0.8, accuracy: 0.001)
        XCTAssertTrue(estimated.subtitle.contains("estimated")
                      || estimated.subtitle.contains("משוער"), estimated.subtitle)

        // Fresh report: the real position, no ring, full opacity.
        let fresh = busItem(bus(ageSeconds: 5), now: now)
        XCTAssertFalse(fresh.estimatedRing)
        XCTAssertEqual(fresh.lat, 32.08)
        XCTAssertEqual(fresh.opacity, 1, accuracy: 0.001)
        // Subtitle names the destination and the way it is heading
        // (the fixture bus moves north); language-agnostic checks.
        XCTAssertTrue(fresh.subtitle.contains("Dest"), fresh.subtitle)
        XCTAssertEqual(fresh.heading, 0)

        // Late and estimated: both rings set, red wins in the drawing.
        let late = busItem(bus(delayMin: 9), now: now)
        XCTAssertTrue(late.ring)
        XCTAssertTrue(late.estimatedRing)
    }
}
