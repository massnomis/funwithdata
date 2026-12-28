import XCTest
import ZiondataKit
@testable import BasketMap

/// The menu revamp must not lose a screen: every destination the app
/// had before is still in the categorised menu, exactly once, with a
/// plain explanation a first-time visitor can read.
final class MenuTests: XCTestCase {
    func testMenuKeepsEveryDestinationExactlyOnce() {
        let categories = BasketMenu.categories
        XCTAssertTrue(categories.menuIsWellFormed)
        XCTAssertEqual(categories.menuItemIDs, ["season", "exotic", "meat", "wholesale", "popular", "index", "chains", "history", "assortment", "storesmap", "neighbourhoods", "directory", "cool", "pipeline", "website"])
    }

    func testEveryRowExplainsItself() {
        for category in BasketMenu.categories {
            XCTAssertFalse(category.title.isEmpty)
            for item in category.items {
                XCTAssertFalse(item.title.isEmpty, item.id)
                XCTAssertFalse(item.detail.isEmpty, item.id)
                XCTAssertFalse(item.symbol.isEmpty, item.id)
            }
        }
    }
}
