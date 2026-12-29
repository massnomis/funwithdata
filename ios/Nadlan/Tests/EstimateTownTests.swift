import XCTest
@testable import Nadlan

final class EstimateTownTests: XCTestCase {
    func testEstimateHonoursMapSelection() throws {
        let snapshot = try Snapshot.load()
        // Tel Aviv picked on the map: Estimate opens there, not Jerusalem.
        XCTAssertEqual(
            EstimateScreen.defaultTown(snapshot: snapshot, launchCode: nil,
                                       sharedCode: 5000)?.code, 5000)
        // No map pick yet: Jerusalem (3000), as on the website.
        XCTAssertEqual(
            EstimateScreen.defaultTown(snapshot: snapshot, launchCode: nil,
                                       sharedCode: nil)?.code, 3000)
        // Screenshot launch aid still wins over the shared selection.
        XCTAssertEqual(
            EstimateScreen.defaultTown(snapshot: snapshot, launchCode: 3000,
                                       sharedCode: 5000)?.code, 3000)
        // A stale/unknown shared code falls back, never crashes.
        XCTAssertEqual(
            EstimateScreen.defaultTown(snapshot: snapshot, launchCode: nil,
                                       sharedCode: -1)?.code, 3000)
    }
}
