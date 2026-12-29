import XCTest
@testable import Bus2

final class DelaySanityTests: XCTestCase {
    private func delay(lateMin: Int?) -> Delay {
        Delay(busId: "b1", lateMin: lateMin, kind: "late",
              description: "Left its first stop \(lateMin ?? 0) min late",
              lat: nil, lon: nil, lineRef: nil, operatorRef: nil,
              line: "5", at: nil)
    }

    func testOverAnHourIsLabelledNotCapped() {
        XCTAssertNotNil(delay(lateMin: 61).sanityNote)
        XCTAssertNotNil(delay(lateMin: 116).sanityNote)
        // The number itself stays: the note explains, never replaces.
        XCTAssertEqual(delay(lateMin: 116).lateMin, 116)
    }

    func testOrdinaryLatenessHasNoNote() {
        XCTAssertNil(delay(lateMin: 60).sanityNote)
        XCTAssertNil(delay(lateMin: 20).sanityNote)
        XCTAssertNil(delay(lateMin: nil).sanityNote)
    }
}
