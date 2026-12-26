import XCTest
import ZiondataKit
@testable import BasketMap

final class DecodingTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    func testProductAndBasket() throws {
        let product: Product = try fixture("product")
        XCTAssertEqual(product.barcode, "7290004131074")
        XCTAssertGreaterThan(product.stats.typical, 0)
        let basket: BasketAnswer = try fixture("basket")
        XCTAssertEqual(basket.items.count, 2)
        XCTAssertNotNil(basket.stores.first?.estTotal)
    }

    func testBasketRequestMatchesTheServerModel() throws {
        let body = try JSONEncoder().encode(BasketRequest(items: [BasketLine(label: "milk", qty: 2, barcodes: [7290004131074])]))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: [[String: Any]]])
        let item = try XCTUnwrap(object["items"]?.first)
        XCTAssertEqual(Set(item.keys), ["kind", "label", "qty", "barcodes"])
        XCTAssertEqual(item["kind"] as? String, "product")
        let townBody = try JSONEncoder().encode(
            BasketRequest(items: [BasketLine(label: "milk", qty: 1, barcodes: [1])], area: "tel-aviv"))
        let townObject = try XCTUnwrap(JSONSerialization.jsonObject(with: townBody) as? [String: Any])
        XCTAssertEqual(townObject["area"] as? String, "tel-aviv")
        // The server spells it "Tel-Aviv" (area r1382494), not "Tel Aviv".
        let places = [
            Place(kind: "town", areaId: "r1", hood: nil, name: "Eilat", nameHe: "אילת", townEn: nil, stores: 9, bbox: []),
            Place(kind: "town", areaId: "r1382494", hood: nil, name: "Tel-Aviv", nameHe: "תל אביב יפו", townEn: nil, stores: 40, bbox: []),
        ]
        XCTAssertEqual(BasketScreen.defaultTown(in: places)?.areaId, "r1382494")
    }

    func testDealsStoresAndPlaces() throws {
        let none: Deals = try fixture("deals")
        XCTAssertEqual(none.deals.count, none.count)
        let some: Deals = try fixture("deals_filled")
        XCTAssertEqual(some.deals.first?.barcode?.text, "7290004131074")
        let search: SearchResult = try fixture("search")
        XCTAssertEqual(search.results.first?.id, "7290004131074")
        let stores: StoreList = try fixture("stores")
        XCTAssertEqual(stores.stores.count, 4)
        let points: StorePoints = try fixture("mapstores")
        XCTAssertEqual(points.points.count, 4)
        let places: Places = try fixture("places")
        XCTAssertEqual(places.places.first?.bbox.count, 4)
        let overview: Overview = try fixture("overview")
        XCTAssertGreaterThan(overview.stores, 0)
    }

    func testIndexBrandsPipelineDecode() throws {
        let index: StaplesIndex = try fixture("index")
        XCTAssertEqual(index.rows.first?.banner, "Cheap")
        XCTAssertEqual(index.rows.first?.vsTypical, -7.5)
        let brands: Brands = try fixture("brands")
        XCTAssertEqual(brands.brands.first?.live, true)
        let pipeline: Pipeline = try fixture("pipeline")
        XCTAssertEqual(pipeline.stale.count, 1)
    }

    func testUnsavedSearchGetsAPlainMessage() {
        XCTAssertFalse(SearchScreen.friendly("Not saved yet: 'x' has not been searched").contains("Not saved"))
        XCTAssertEqual(SearchScreen.friendly("HTTP 502"), "HTTP 502")
    }

    func testBarcodeDetection() {
        XCTAssertEqual(SearchScreen.barcode(in: " 7290004131074 "), "7290004131074")
        XCTAssertNil(SearchScreen.barcode(in: "1234567"))
        XCTAssertNil(SearchScreen.barcode(in: "חלב 3%"))
    }
}
