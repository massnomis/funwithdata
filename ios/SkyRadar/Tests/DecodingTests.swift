import XCTest
import ZiondataKit
@testable import SkyRadar

final class DecodingTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    // planes.ziondata.link side of the merged app.
    func testSkyLive() throws {
        let live: Live = try fixture("sky-live")
        XCTAssertEqual(live.planes.count, 6)
        XCTAssertEqual(live.israeliPlanes.count, 3)
        XCTAssertGreaterThan(live.summary.total, 0)
        XCTAssertEqual(live.summary.bands?.count, 6)
        XCTAssertFalse(live.schedule?.board?.isEmpty ?? true)
        XCTAssertNotNil(Format.date(live.fetchedAt))
        XCTAssertTrue(live.inbound.allSatisfy(\.isInbound))
        XCTAssertEqual(live.altitudeBands.count, 6)
        XCTAssertEqual(live.altitudeBands.map(\.count).reduce(0, +),
                       live.planes.filter { $0.onGround == true || $0.alt != nil }.count)
        let distances = live.inbound.compactMap(\.distTlv)
        XCTAssertEqual(distances, distances.sorted(), "inbound is nearest first")
    }

    func testFleets() throws {
        let empty: Fleets = try fixture("fleets")
        XCTAssertNotNil(empty.updated)
        let filled: Fleets = try fixture("fleets_filled")
        XCTAssertEqual(filled.fleets.first?.label, "El Al")
        // The live server shape: aircraft objects, not hexes. This used
        // to fail decoding and leave the fleets section empty.
        let liveShape: Fleets = try fixture("fleets_live_shape")
        XCTAssertEqual(liveShape.fleets.first?.hexes, ["738001", "738002"])
        XCTAssertEqual(liveShape.unknownShare, 2.0 / 3.0, accuracy: 0.001)
    }

    // flights.ziondata.link side of the merged app.
    func testAirlinesLive() throws {
        let live: LiveAnswer = try fixture("live")
        XCTAssertEqual(live.planes.count, 5)
        XCTAssertEqual(live.airlines.count, 3)
        XCTAssertTrue(live.airlines.allSatisfy(\.israeliAirline))
        XCTAssertNotNil(Format.date(live.fetchedAt))
    }

    func testBoard() throws {
        let board: BoardAnswer = try fixture("board")
        XCTAssertTrue(board.available)
        XCTAssertEqual(board.flights.count, 4)
        XCTAssertFalse(board.flights[0].operatorName.isEmpty)
        XCTAssertTrue(board.flights.allSatisfy { $0.direction == "arrival" || $0.direction == "departure" })
    }

    func testWorld() throws {
        let world: WorldSnapshot = try fixture("world")
        XCTAssertFalse(world.planes().isEmpty)
    }

    // Old tab names from both apps still land somewhere sensible.
    func testLaunchTabAliases() {
        XCTAssertEqual(Screen(launchValue: "map"), .map)
        XCTAssertEqual(Screen(launchValue: "world"), .map)
        XCTAssertEqual(Screen(launchValue: "airport"), .airport)
        XCTAssertEqual(Screen(launchValue: "board"), .airport)
        XCTAssertEqual(Screen(launchValue: "flights"), .airlines)
        XCTAssertEqual(Screen(launchValue: "fleet"), .airlines)
        XCTAssertEqual(Screen(launchValue: "charts"), .more)  // Numbers lives in More now
        XCTAssertNil(Screen(launchValue: "nope"))
        XCTAssertNil(Screen(launchValue: nil))
    }
}

extension DecodingTests {
    // Approach is the web KPI definition (Israeli + Inbound phase), not
    // every plane whose route ends at TLV.
    func testApproachAndSearch() throws {
        let live: Live = try fixture("sky-live")
        XCTAssertTrue(live.approach.allSatisfy(\.isApproach))
        XCTAssertLessThanOrEqual(live.approach.count, live.inbound.count)
        let plane = try XCTUnwrap(live.planes.first { $0.flight != nil })
        XCTAssertTrue(plane.matches(String(plane.flight!.prefix(3))))
        XCTAssertTrue(plane.matches(""))
        XCTAssertFalse(plane.matches("zzzz-no-such-plane"))
        XCTAssertNotNil(live.asOfDate)
    }

    func testAirlineGrouping() throws {
        let live: LiveAnswer = try fixture("live")
        let grouped = live.toTlv.count + live.fromTlv.count + live.otherRoutes.count
            + live.routeUnknown.count + live.onGroundAirlines.count
        XCTAssertEqual(grouped, live.airlines.count, "every airline flight lands in one group")
        XCTAssertNotNil(live.asOfDate)
    }

    func testFleetDetailDecoding() throws {
        let liveShape: Fleets = try fixture("fleets_live_shape")
        XCTAssertEqual(liveShape.unknownCount, 2)
        XCTAssertEqual(liveShape.totalRegistrations, 3)
        XCTAssertEqual(liveShape.fleets.first?.aircraft.first?.reg, "4X-AAA")
        let filled: Fleets = try fixture("fleets_filled")
        XCTAssertEqual(filled.fleets.first?.hexes, ["738001", "738002"])
    }
}
