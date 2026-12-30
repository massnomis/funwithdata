import XCTest
@testable import Nadlan

final class TaxValuationTests: XCTestCase {
    private func model() throws -> TaxValuation { try XCTUnwrap(TaxValuation.load()) }

    func testTelAvivExample() throws {
        let got = try XCTUnwrap(try model().estimate(code: 5000, size: 80, rooms: 3, built: 2000))
        XCTAssertEqual(got.mid, 4_004_000, accuracy: 40_040)
        XCTAssertEqual(got.basis, "town")
        XCTAssertEqual(got.low, got.mid * exp(-0.269), accuracy: 1)
        XCTAssertEqual(got.high, got.mid * exp(0.269), accuracy: 1)
    }

    func testSmallerTownUsesDistrictFallback() throws {
        let got = try XCTUnwrap(try model().estimate(code: 472, size: 80, rooms: 3, built: 2000))
        XCTAssertEqual(got.basis, "district")
        XCTAssertEqual(got.mid, 2_055_000, accuracy: 20_550)
    }

    func testBadInputGivesNoFigure() throws {
        let model = try model()
        XCTAssertNil(model.estimate(code: 1, size: 80, rooms: 3, built: 2000))
        XCTAssertNil(model.estimate(code: 5000, size: 0, rooms: 3, built: 2000))
        XCTAssertNil(model.estimate(code: 5000, size: 80, rooms: 3, built: 1700))
        XCTAssertEqual(model.towns.count, 982)
        XCTAssertEqual(model.towns.filter { $0.effect != nil }.count, 78)
    }
}
