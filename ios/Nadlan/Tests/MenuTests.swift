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
        XCTAssertEqual(categories.menuItemIDs, ["calculator", "comps", "yield", "momentum", "risk", "scenario", "watchlist", "map", "rankings", "estimate", "hot", "cool", "about", "website"])
    }

    func testAnalystToolsComeBeforeTabDuplicates() {
        // More leads with Analyse / Compare / Watch; the Explore
        // rows duplicate the tab bar and render collapsed below.
        XCTAssertEqual(NadlanMenu.categories.map(\.id),
                       ["analyse", "compare", "watch", "explore", "map", "data"])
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

    func testPlainNamesMatchTheWebsiteNavigation() {
        // Same plain names as nadlan2: Map & towns, Rankings,
        // Estimate a home price, Hot streets, About the data (English kept).
        XCTAssertEqual(NadlanMenuNames.map, "Map & towns")
        XCTAssertEqual(NadlanMenuNames.rankings, "Rankings")
        XCTAssertEqual(NadlanMenuNames.estimate, "Estimate a home price")
        XCTAssertEqual(NadlanMenuNames.hot, "Hot streets")
        XCTAssertEqual(NadlanMenuNames.about, "About the data")
        let titles = NadlanMenu.categories.flatMap { $0.items }.map(\.title)
        XCTAssertTrue(titles.contains("Map & towns"))
        XCTAssertTrue(titles.contains("Estimate a home price"))
        XCTAssertTrue(titles.contains("Hot streets"))
        XCTAssertFalse(titles.contains("Price map"))
    }
}
