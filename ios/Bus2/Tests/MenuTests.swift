import XCTest
import ZiondataKit
@testable import Bus2

/// The menu revamp must not lose a screen: every destination the app
/// had before is still in the categorised menu, exactly once, with a
/// plain explanation a first-time visitor can read.
final class MenuTests: XCTestCase {
    func testMenuKeepsEveryDestinationExactlyOnce() {
        let categories = BusMenu.categories
        XCTAssertTrue(categories.menuIsWellFormed)
        XCTAssertEqual(categories.menuItemIDs, ["delays", "near", "corridors", "race", "saved-stops", "saved-lines", "cool", "website"])
    }

    func testEveryRowExplainsItself() {
        for category in BusMenu.categories {
            XCTAssertFalse(category.title.isEmpty)
            for item in category.items {
                XCTAssertFalse(item.title.isEmpty, item.id)
                XCTAssertFalse(item.detail.isEmpty, item.id)
                XCTAssertFalse(item.symbol.isEmpty, item.id)
            }
        }
    }

    func testOldTabLaunchNamesStillOpen() {
        XCTAssertEqual(Screen(launchValue: "alerts"), .more)
        XCTAssertEqual(Screen(launchValue: "more"), .more)
        XCTAssertEqual(Screen(launchValue: "corridors"), .trip)
    }
}
