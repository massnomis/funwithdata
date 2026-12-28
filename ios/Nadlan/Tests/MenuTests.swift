import XCTest
import ZiondataKit
@testable import Nadlan

/// The menu revamp must not lose a screen: every destination the app
/// had before is still in the categorised menu, exactly once, with a
/// plain explanation a first-time visitor can read.
final class MenuTests: XCTestCase {
    func testMenuKeepsEveryDestinationExactlyOnce() {
        let categories = NadlanMenu.categories
        XCTAssertTrue(categories.menuIsWellFormed)
        XCTAssertEqual(categories.menuItemIDs, ["map", "rankings", "estimate", "hot", "calculator", "comps", "yield", "momentum", "risk", "scenario", "watchlist", "cool", "about", "website"])
    }

    func testEveryRowExplainsItself() {
        for category in NadlanMenu.categories {
            XCTAssertFalse(category.title.isEmpty)
            for item in category.items {
                XCTAssertFalse(item.title.isEmpty, item.id)
                XCTAssertFalse(item.detail.isEmpty, item.id)
                XCTAssertFalse(item.symbol.isEmpty, item.id)
            }
        }
    }

    func testOldTabLaunchNamesStillOpen() {
        XCTAssertEqual(Screen(launchValue: "about"), .more)
        XCTAssertEqual(Screen(launchValue: "more"), .more)
    }

    func testHotTabLaunchName() {
        XCTAssertEqual(Screen(launchValue: "hot"), .hot)
    }
}
