import XCTest
import ZiondataKit
@testable import Bus2

/// Stop-board honesty: every row is the timetable, badges are words, and
/// the trust strip names its source, age, coverage and caveat.
final class BoardTests: XCTestCase {
    private func departure(line: String = "125", inMin: Int? = 4) -> Departure {
        Departure(line: line, operatorName: "דן", lineRef: 2963, operatorRef: "5",
                  depart: "2026-12-23T14:18+00:00", inMin: inMin, to: "קריית חינוך-תל אביב יפו")
    }

    func testEveryBoardRowIsScheduledNotLive() {
        // The source is a timetable: nothing may be called live or
        // estimated on the strength of it.
        XCTAssertEqual(BoardRules.basis(for: departure()), .scheduled)
        XCTAssertEqual(BoardRules.basis(for: departure(inMin: nil)), .scheduled)
    }

    func testBadgesAreWordsWithHebrewAndNeverColourAlone() {
        for basis in DepartureBasis.allCases {
            XCTAssertFalse(basis.label.isEmpty)
            XCTAssertFalse(basis.explanation.isEmpty)
        }
        XCTAssertEqual(Set(DepartureBasis.allCases.map(\.label)).count,
                       DepartureBasis.allCases.count)
    }

    func testTrustStripNamesSourceAgeCoverageAndCaveat() {
        let text = BoardRules.trustStrip(asOf: "2026-12-23T14:15:26+00:00", feedAgeSeconds: 238)
        for part in ["Source:", "Data as of:", "Coverage:", "Caveat:"] {
            XCTAssertTrue(text.contains(part), part)
        }
        XCTAssertFalse(text.contains(tr("unknown", "לא ידוע")))
    }

    func testTrustStripSaysUnknownInsteadOfInventingAFreshTime() {
        let text = BoardRules.trustStrip(asOf: nil, feedAgeSeconds: nil)
        XCTAssertTrue(text.contains("Source:"))
        XCTAssertTrue(text.contains(tr("unknown", "לא ידוע")))
    }
}
