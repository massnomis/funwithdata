import XCTest
@testable import ZiondataKit

final class PollBackoffTests: XCTestCase {
    func testHealthyPollKeepsTheInterval() {
        XCTAssertEqual(Resource<Int>.pollDelay(interval: 15, elapsed: 2,
                                               consecutiveFailures: 0), 13)
        // A fetch slower than its interval still gets a breath.
        XCTAssertEqual(Resource<Int>.pollDelay(interval: 15, elapsed: 40,
                                               consecutiveFailures: 0), 1)
    }

    func testFailuresDoubleUpToTwoMinutes() {
        XCTAssertEqual(Resource<Int>.pollDelay(interval: 15, elapsed: 1,
                                               consecutiveFailures: 1), 30)
        XCTAssertEqual(Resource<Int>.pollDelay(interval: 15, elapsed: 1,
                                               consecutiveFailures: 2), 60)
        XCTAssertEqual(Resource<Int>.pollDelay(interval: 15, elapsed: 1,
                                               consecutiveFailures: 3), 120)
        XCTAssertEqual(Resource<Int>.pollDelay(interval: 15, elapsed: 1,
                                               consecutiveFailures: 9), 120)
    }
}
