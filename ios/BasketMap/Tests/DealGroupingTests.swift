import XCTest
@testable import BasketMap

final class DealGroupingTests: XCTestCase {
    private func deal(code: String?, name: String = "Pumpkin",
                      price: Double, off: Double, store: String) -> Deal {
        Deal(barcode: code.map { c in try! JSONDecoder().decode(Code.self, from: Data(("\"" + c + "\"").utf8)) },
             name: name, nameEn: nil, price: price, typical: 10, off: off,
             banner: "Chain", storeName: store, cityEn: nil, unit: nil,
             storeId: store)
    }

    func testSameProductCollapsesToDeepestWithStoreCount() {
        let deals = Deals(count: 4, deals: [
            deal(code: "111", price: 6, off: 40, store: "a"),
            deal(code: "222", name: "Milk", price: 5, off: 50, store: "a"),
            deal(code: "111", price: 4, off: 60, store: "b"),
            deal(code: "111", price: 5, off: 60, store: "c"),
        ])
        let grouped = deals.grouped
        XCTAssertEqual(grouped.count, 2)
        // First-seen order kept; deepest discount wins, lowest price
        // breaks the tie; the row says how many stores it stands for.
        XCTAssertEqual(grouped[0].deal.storeId, "b")
        XCTAssertEqual(grouped[0].storeCount, 3)
        XCTAssertEqual(grouped[1].storeCount, 1)
    }

    func testNoBarcodeGroupsByNameAndEmptyStaysEmpty() {
        let deals = Deals(count: 2, deals: [
            deal(code: nil, price: 6, off: 40, store: "a"),
            deal(code: nil, price: 7, off: 30, store: "b"),
        ])
        XCTAssertEqual(deals.grouped.count, 1)
        XCTAssertEqual(deals.grouped[0].storeCount, 2)
        XCTAssertTrue(Deals(count: 0, deals: []).grouped.isEmpty)
    }
}
