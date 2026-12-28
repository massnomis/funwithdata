import XCTest
import ZiondataKit
@testable import SkyRadar

/// The menu revamp must not lose a screen: every destination the app
/// had before is still in the categorised menu, exactly once, with a
/// plain explanation a first-time visitor can read.
final class MenuTests: XCTestCase {
    func testMenuKeepsEveryDestinationExactlyOnce() {
        let categories = SkyMenu.categories
        XCTAssertTrue(categories.menuIsWellFormed)
        XCTAssertEqual(categories.menuItemIDs, ["numbers", "pause", "cool", "sources", "planes-site", "flights-site"])
    }

    func testEveryRowExplainsItself() {
        for category in SkyMenu.categories {
            XCTAssertFalse(category.title.isEmpty)
            for item in category.items {
                XCTAssertFalse(item.title.isEmpty, item.id)
                XCTAssertFalse(item.detail.isEmpty, item.id)
                XCTAssertFalse(item.symbol.isEmpty, item.id)
            }
        }
    }

    func testOldTabLaunchNamesStillOpen() {
        XCTAssertEqual(Screen(launchValue: "numbers"), .more)
        XCTAssertEqual(Screen(launchValue: "sky"), .map)
    }
}
