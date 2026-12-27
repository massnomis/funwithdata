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
        XCTAssertEqual(Screen(launchValue: "charts"), .numbers)
        XCTAssertNil(Screen(launchValue: "nope"))
        XCTAssertNil(Screen(launchValue: nil))
    }
}
