import XCTest
import ZiondataKit
@testable import Bus2

final class RaceTests: XCTestCase {
    private func decode(winner: String, reason: String, margin: String) throws -> RaceResult {
        let json = """
        {"generated_at": "2026-12-28T08:00:00+00:00", "basis": "scheduled", "note": "n",
         "winner": \(winner), "reason": "\(reason)", "margin_minutes": \(margin),
         "racers": [
           {"racer": 1, "from": 10, "to": 20,
            "from_stop": {"id": 10, "name": "A", "city": "X"},
            "to_stop": {"id": 20, "name": "B", "city": "X"},
            "option": {"kind": "transfer", "depart": "2026-12-28T08:05+00:00",
                       "arrive": "2026-12-28T08:28+00:00", "minutes": 23, "wait_minutes": 5,
                       "journey_minutes": 28, "changes": 1, "change_stop": "C",
                       "lines": ["5", "18"],
                       "legs": [{"line": "5", "operator": "Dan",
                                 "depart": "2026-12-28T08:05+00:00", "arrive": "2026-12-28T08:12+00:00",
                                 "board": {"id": 10, "name": "A"}, "alight": {"id": 30, "name": "C"}}]}},
           {"racer": 2, "from": 40, "to": 20,
            "from_stop": {"id": 40, "name": "D", "city": "X"},
            "to_stop": {"id": 20, "name": "B", "city": "X"},
            "option": null}
         ]}
        """
        return try APIClient.decoder().decode(RaceResult.self, from: Data(json.utf8))
    }

    func testDecodesRacersAndOptions() throws {
        let result = try decode(winner: "1", reason: "arrives_first", margin: "7")
        XCTAssertEqual(result.winner, .racer(1))
        XCTAssertEqual(result.marginMinutes, 7)
        XCTAssertEqual(result.racers.count, 2)
        XCTAssertEqual(result.racers[0].fromStop?.name, "A")
        XCTAssertEqual(result.racers[0].option?.journeyMinutes, 28)
        XCTAssertEqual(result.racers[0].option?.changeStop, "C")
        XCTAssertEqual(result.racers[0].option?.lines, ["5", "18"])
        XCTAssertEqual(result.racers[0].option?.legs.first?.operatorName, "Dan")
        XCTAssertNil(result.racers[1].option)
    }

    func testLegGeometryGTFSOnly() throws {
        let gtfs = #"{"line":"5","geometry":"gtfs_shape","path":[[34.78,32.08],[34.79,32.09]]}"#
        let leg = try APIClient.decoder().decode(TripPlan.Leg.self, from: Data(gtfs.utf8))
        XCTAssertEqual(leg.mapPath(payload: nil).count, 2)
        // Undeclared or stop-to-stop: geometry missing, nothing drawn,
        // unless the race payload itself declares gtfs_shape.
        let bare = #"{"line":"5","path":[[34.78,32.08],[34.79,32.09]]}"#
        let bareLeg = try APIClient.decoder().decode(TripPlan.Leg.self, from: Data(bare.utf8))
        XCTAssertTrue(bareLeg.mapPath(payload: nil).isEmpty)
        XCTAssertEqual(bareLeg.mapPath(payload: "gtfs_shape").count, 2)
        XCTAssertTrue(bareLeg.mapPath(payload: "stop_to_stop").isEmpty)
    }

    func testDecodesTieAndNoWinner() throws {
        XCTAssertEqual(try decode(winner: "\"tie\"", reason: "tie", margin: "0").winner, .tie)
        XCTAssertNil(try decode(winner: "null", reason: "no_trips", margin: "null").winner)
        XCTAssertThrowsError(try decode(winner: "\"both\"", reason: "tie", margin: "0"))
    }

    // Banners are compared through the numbers they carry, so the tests
    // pass in either app language.
    func testBannerNamesWinnerAndMargin() throws {
        let banner = try decode(winner: "2", reason: "arrives_first", margin: "7").banner
        XCTAssertTrue(banner.contains("2"))
        XCTAssertTrue(banner.contains("7"))
        let only = try decode(winner: "1", reason: "only_option", margin: "null").banner
        XCTAssertTrue(only.contains("1"))
        XCTAssertFalse(only.contains("0"))
    }

    func testQueryNeedsFourStopsAndDifferentEnds() {
        XCTAssertNil(RaceScreen.query([1, 2, 3, nil]))
        XCTAssertNil(RaceScreen.query([1, 1, 3, 4]))
        XCTAssertNil(RaceScreen.query([1, 2, 3, 3]))
        // Both racers may share a destination.
        XCTAssertEqual(RaceScreen.query([1, 9, 2, 9]), ["from1": "1", "to1": "9", "from2": "2", "to2": "9"])
    }
}
