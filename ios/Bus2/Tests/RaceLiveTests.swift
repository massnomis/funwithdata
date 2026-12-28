import XCTest
import ZiondataKit
@testable import Bus2

final class RaceLiveTests: XCTestCase {
    /// Racer 1 arrives 08:28 direct, racer 2 arrives 08:35 with one change.
    private func result(arrive2: String = "2026-12-28T08:35+00:00",
                        changes2: Int = 1, option2: Bool = true) throws -> RaceResult {
        let second = option2 ? """
            {"kind": "transfer", "depart": "2026-12-28T08:02+00:00",
             "arrive": "\(arrive2)", "minutes": 33, "wait_minutes": 2,
             "journey_minutes": 35, "changes": \(changes2), "change_stop": "C",
             "lines": ["5", "18"], "legs": []}
            """ : "null"
        let json = """
        {"generated_at": "2026-12-28T08:00:00+00:00", "basis": "scheduled", "note": "n",
         "close_call": false, "winner": 1, "reason": "arrives_first", "margin_minutes": 7,
         "racers": [
           {"racer": 1, "from": 10, "to": 20,
            "from_stop": {"id": 10, "name": "A", "city": "X"},
            "to_stop": {"id": 20, "name": "B", "city": "X"},
            "option": {"kind": "direct", "depart": "2026-12-28T08:05+00:00",
                       "arrive": "2026-12-28T08:28+00:00", "minutes": 23, "wait_minutes": 5,
                       "journey_minutes": 28, "changes": 0, "change_stop": null,
                       "lines": ["5"], "legs": []}},
           {"racer": 2, "from": 40, "to": 20,
            "from_stop": {"id": 40, "name": "D", "city": "X"},
            "to_stop": {"id": 20, "name": "B", "city": "X"},
            "option": \(second)}
         ]}
        """
        return try APIClient.decoder().decode(RaceResult.self, from: Data(json.utf8))
    }

    private func at(_ text: String) -> Date { Format.date(text)! }

    func testStandingMarginConfidenceAndTyingHandicap() throws {
        let standing = RaceStanding.of(try result())
        XCTAssertEqual(standing.winner, 1)
        XCTAssertEqual(standing.marginMinutes, 7)
        XCTAssertEqual(standing.confidence, .medium)  // 7 min, and a change
        XCTAssertEqual(standing.tyingHandicapMinutes, 7)
    }

    func testHandicapCanTieAndFlip() throws {
        let race = try result()
        let tied = RaceStanding.of(race, handicapMinutes: 7)
        XCTAssertTrue(tied.isTie)
        XCTAssertNil(tied.winner)
        XCTAssertEqual(tied.confidence, .low)
        let flipped = RaceStanding.of(race, handicapMinutes: 12)
        XCTAssertEqual(flipped.winner, 2)
        XCTAssertEqual(flipped.marginMinutes, 5)
    }

    func testConfidenceRules() throws {
        // 17 min clear, no changes: high. 2 min clear: low however direct.
        XCTAssertEqual(RaceStanding.of(try result(arrive2: "2026-12-28T08:45+00:00",
                                                  changes2: 0)).confidence, .high)
        XCTAssertEqual(RaceStanding.of(try result(arrive2: "2026-12-28T08:45+00:00",
                                                  changes2: 1)).confidence, .medium)
        XCTAssertEqual(RaceStanding.of(try result(arrive2: "2026-12-28T08:30+00:00",
                                                  changes2: 0)).confidence, .low)
        let only = RaceStanding.of(try result(option2: false))
        XCTAssertEqual(only.winner, 1)
        XCTAssertNil(only.tyingHandicapMinutes)
    }

    func testPhaseCountdowns() throws {
        let option = try XCTUnwrap(try result().racers[0].option)
        XCTAssertEqual(RacePhase.of(option, now: at("2026-12-28T08:00+00:00")),
                       .waiting(departInMinutes: 5))
        guard case .enRoute(let progress, let arriveIn) =
                RacePhase.of(option, now: at("2026-12-28T08:16:30+00:00")) else {
            return XCTFail("expected en route")
        }
        XCTAssertEqual(progress, 0.5, accuracy: 0.01)
        XCTAssertEqual(arriveIn, 12)
        XCTAssertEqual(RacePhase.of(option, now: at("2026-12-28T08:28+00:00")), .finished)
        XCTAssertEqual(RacePhase.of(nil, now: Date()), .noRide)
    }

    func testShareLinksRoundTripAndRejectBad() {
        let ids = [10, 20, 40, 20]
        XCTAssertEqual(RaceLink.webURL(ids: ids)?.absoluteString,
                       "https://bus2.ziondata.link/?race=10,20,40,20")
        XCTAssertEqual(RaceLink.parse(RaceLink.webURL(ids: ids)!), ids)
        XCTAssertEqual(RaceLink.parse(RaceLink.appURL(ids: ids)!), ids)
        XCTAssertNil(RaceLink.webURL(ids: [10, 10, 40, 20]))
        XCTAssertNil(RaceLink.parse(URL(string: "https://bus2.ziondata.link/?race=10,10,40,20")!))
        XCTAssertNil(RaceLink.parse(URL(string: "bus2://race/1,2,3")!))
        XCTAssertNil(RaceLink.parse(URL(string: "https://example.com/?race=10,20,40,20x")!))
    }

    func testRematchShapes() {
        XCTAssertEqual(RaceLink.swapped([10, 20, 40, 20]), [40, 20, 10, 20])
        XCTAssertEqual(RaceLink.reversed([10, 20, 40, 30]), [20, 10, 30, 40])
    }

    func testNotificationPlanTimesAndFocus() throws {
        let now = at("2026-12-28T07:50+00:00")
        let plan = RaceNotificationPlan.plan(result: try result(), ids: [10, 20, 40, 20], now: now)
        // Leave x2 (07:57, 08:00), approaching x2 (08:23, 08:30), finish 08:35.
        XCTAssertEqual(plan.map(\.kind), [.leaveNow, .leaveNow, .approaching, .approaching, .finish])
        XCTAssertEqual(plan.first?.fireAt, at("2026-12-28T07:57+00:00"))
        XCTAssertEqual(plan.last?.fireAt, at("2026-12-28T08:35+00:00"))
        XCTAssertTrue(plan.allSatisfy { $0.id.hasPrefix(RaceNotificationPlan.idPrefix) })

        let mine = RaceNotificationPlan.plan(result: try result(), ids: [10, 20, 40, 20],
                                             now: now, focusRacer: 1)
        XCTAssertEqual(mine.map(\.kind), [.leaveNow, .approaching, .finish])
    }

    func testNotificationPlanDropsPastAndLeavesNowInsideWindow() throws {
        // 08:03: racer 2's 08:02 departure is gone, racer 1 leaves 08:05
        // (inside the 5-minute window, so alert immediately).
        let now = at("2026-12-28T08:03+00:00")
        let plan = RaceNotificationPlan.plan(result: try result(), ids: [10, 20, 40, 20], now: now)
        let leaves = plan.filter { $0.kind == .leaveNow }
        XCTAssertEqual(leaves.count, 1)
        XCTAssertEqual(leaves.first?.fireAt, now.addingTimeInterval(5))
        XCTAssertTrue(plan.allSatisfy { $0.fireAt > now })
    }

    func testLeadChangeOnlyWhenLeaderChanges() throws {
        let race = try result()
        let ahead1 = RaceStanding.of(race)
        XCTAssertNil(RaceNotificationPlan.leadChange(from: nil, to: ahead1))
        XCTAssertNil(RaceNotificationPlan.leadChange(from: ahead1, to: ahead1))
        let flipped = RaceStanding.of(race, handicapMinutes: 12)
        let change = RaceNotificationPlan.leadChange(from: ahead1, to: flipped)
        XCTAssertNotNil(change)
        XCTAssertTrue(change!.contains("2"))
        let tied = RaceStanding.of(race, handicapMinutes: 7)
        XCTAssertNotNil(RaceNotificationPlan.leadChange(from: ahead1, to: tied))
    }
}
