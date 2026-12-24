import XCTest
import ZiondataKit
@testable import SkyIsrael

final class DecodingTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    func testLiveAnswer() throws {
        let live: Live = try fixture("live")
        XCTAssertEqual(live.planes.count, 6)
        XCTAssertEqual(live.israeliPlanes.count, 3)
        XCTAssertGreaterThan(live.summary.total, 0)
        XCTAssertEqual(live.summary.bands.count, 6)
        XCTAssertFalse(live.schedule?.board?.isEmpty ?? true)
        XCTAssertNotNil(Format.date(live.fetchedAt))
        XCTAssertTrue(live.inbound.allSatisfy(\.isInbound))
    }

    func testFleets() throws {
        let empty: Fleets = try fixture("fleets")
        XCTAssertNotNil(empty.updated)
        let filled: Fleets = try fixture("fleets_filled")
        XCTAssertEqual(filled.fleets.first?.label, "El Al")
    }

    func testWorld() throws {
        let world: WorldSnapshot = try fixture("world")
        XCTAssertFalse(world.planes().isEmpty)
    }
}
