import XCTest
import ZiondataKit
@testable import SkyRadar

final class DecodingTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    func testLive() throws {
        let live: LiveAnswer = try fixture("live")
        XCTAssertEqual(live.planes.count, 5)
        XCTAssertEqual(live.airlines.count, 3)
        XCTAssertNotNil(Format.date(live.fetchedAt))
    }

    func testBoard() throws {
        let board: BoardAnswer = try fixture("board")
        XCTAssertTrue(board.available)
        XCTAssertEqual(board.flights.count, 4)
        XCTAssertFalse(board.flights[0].operatorName.isEmpty)
    }

    func testWorld() throws {
        let world: WorldSnapshot = try fixture("world")
        XCTAssertFalse(world.planes().isEmpty)
    }
}
