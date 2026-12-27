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

    func testSeasonAndExoticDecode() throws {
        let season: Season = try fixture("season")
        XCTAssertTrue(season.ready)
        XCTAssertEqual(season.items?.first?.key, "grapefruit")
        XCTAssertEqual(season.items?.first?.months?.names, ["Dec", "Jan"])
        let item: SeasonDetail = try fixture("season_item")
        XCTAssertEqual(item.history.count, 2)
        XCTAssertEqual(item.map.first?.mapLat, 32.07)
        let exotic: Exotic = try fixture("exotic")
        XCTAssertEqual(exotic.lineup?.first?.months?.names, ["Nov", "Dec"])
        XCTAssertEqual(exotic.markups?.first?.markup, 55.3)
        let fruit: ExoticDetail = try fixture("exotic_item")
        XCTAssertEqual(fruit.chains.first?.median, 14.9)
        let building: Season = try fixture("not_ready")
        XCTAssertFalse(building.ready)
        XCTAssertNil(building.items)
    }

    func testWholesaleAndMeatDecode() throws {
        let wholesale: Wholesale = try fixture("wholesale")
        XCTAssertEqual(wholesale.surveyDate, "2026-12-24")
        XCTAssertEqual(wholesale.latest?.first?.productId, 637)
        let history: WholesaleHistory = try fixture("wholesale_history")
        XCTAssertEqual(history.points.last?.priceA, 3.0)
        let meat: Meat = try fixture("meat")
        XCTAssertEqual(meat.banners.first?.index, 90.4)
        XCTAssertEqual(meat.notCollected, ["אנטריקוט"])
        XCTAssertNotNil(Format.date(meat.pricesAsOf))
    }

    func testHistoryAndAssortmentDecode() throws {
        let search: ShelfSearch = try fixture("shelf_search")
        XCTAssertEqual(search.items.first?.itemCode, "7290004131074")
        let shelf: ShelfHistory = try fixture("shelf_history")
        XCTAssertEqual(shelf.promotions.first?.discountedPrice?.value, 6.0)
        XCTAssertEqual(ShelfItemScreen.points(in: shelf).count, 2)
        let staples: Staples = try fixture("staples")
        XCTAssertEqual(staples.items.count, 1)
        let staple: StapleHistory = try fixture("staple_history")
        XCTAssertEqual(staple.storesNow, 1765)
        let assortment: Assortment = try fixture("assortment")
        XCTAssertEqual(assortment.banners?.first?.strong?.values, ["Fruit"])
        XCTAssertEqual(assortment.grid?.first?.cells["Fruit"] ?? nil, -8.0)
        XCTAssertNil(assortment.grid?.first?.cells["Baby"] ?? nil)
    }

    func testPricesAsOfAndBasketSectionsDecode() throws {
        // The server dates prices by when the source answer was fetched;
        // the app must keep that date instead of showing fetch time only.
        let product: Product = try fixture("product")
        XCTAssertEqual(product.pricesAsOf, "2026-12-26T16:15:55+00:00")
        XCTAssertEqual(product.stores?.first?.price, 5.9)
        let search: SearchResult = try fixture("search")
        XCTAssertNotNil(search.pricesAsOf)
        let basket: BasketAnswer = try fixture("basket")
        XCTAssertEqual(basket.banners?.count, 3)
        XCTAssertEqual(basket.items.first?.lineTypical, 14.7)
        XCTAssertEqual(basket.missingBarcodes, [])
    }

    func testQtyText() {
        XCTAssertEqual(BasketScreen.qtyText(2), "2")
        XCTAssertEqual(BasketScreen.qtyText(0.25), "0.25")
        XCTAssertEqual(BasketScreen.qtyText(1.5), "1.5")
    }

    func testPriceAgeWording() {
        let now = PriceAge.day("2026-12-26")!.addingTimeInterval(12 * 3600)
        XCTAssertTrue(PriceAge.text(iso: nil, now: now).contains("don't know"))
        XCTAssertTrue(PriceAge.text(iso: "2026-12-24", now: now).contains("days ago"))
        XCTAssertTrue(PriceAge.text(iso: "2026-12-20", now: now).contains("over three days old"))
        XCTAssertFalse(PriceAge.text(iso: "2026-12-26T10:00:00+02:00", now: now).contains("over a day"))
    }
}

final class TownPolygonAndAddressTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    func testGeoAreasDecodePolygonAndMultiPolygon() throws {
        let geo: GeoAreas = try fixture("geoareas")
        XCTAssertEqual(geo.features.count, 2)
        XCTAssertEqual(geo.features[0].nameEn, "Haifa")
        XCTAssertEqual(geo.features[0].parts.count, 1)
        XCTAssertEqual(geo.features[0].parts[0].holes.count, 1)
        XCTAssertTrue(geo.features[1].regional)
        XCTAssertEqual(geo.features[1].parts.count, 2)
        let counts: AreaCounts = try fixture("areacounts")
        XCTAssertEqual(counts.byId["r1"], 97)
        XCTAssertEqual(counts.max, 261)
    }

    func testMapStoresCarryAddressAndPinKind() throws {
        let points: StorePoints = try fixture("mapstores")
        XCTAssertEqual(points.unplaced, 41)
        XCTAssertEqual(points.points[0].address, "הרצל 5")
        XCTAssertEqual(points.points[0].pin, "town")
        XCTAssertNil(points.points[1].address)
        XCTAssertEqual(points.points[1].pin, "street")
    }

    func testStreetAddressIsNeverInvented() {
        XCTAssertEqual(StoreAddress.street(address: "הרצל 5", city: "חיפה"), "הרצל 5")
        XCTAssertNil(StoreAddress.street(address: "", city: "חיפה"))
        XCTAssertNil(StoreAddress.street(address: nil, city: "חיפה"))
        // An address that is only the town's name is not a street.
        XCTAssertNil(StoreAddress.street(address: "חיפה", city: "חיפה"))
        XCTAssertNil(StoreAddress.line(address: nil, city: nil, cityEn: nil))
        XCTAssertNotNil(StoreAddress.line(address: nil, city: "חיפה", cityEn: "Haifa"))
    }

    func testCountShadeIsLogScaledAndUnshadedWithoutStores() {
        XCTAssertNil(TownShade.countColour(stores: 0, max: 261))
        XCTAssertEqual(TownShade.countColour(stores: 261, max: 261), TownShade.countRamp.last)
        XCTAssertEqual(TownShade.countColour(stores: 1, max: 261), TownShade.countRamp.first)
        let mid = TownShade.countColour(stores: 16, max: 261)
        XCTAssertNotNil(mid)
        XCTAssertNotEqual(mid, TownShade.countRamp.first)
        XCTAssertNotEqual(mid, TownShade.countRamp.last)
    }

    func testGapShadeAndLimitMatchTheWebsiteClamp() {
        XCTAssertEqual(TownShade.gapColour(gapPercent: -50, limit: 10), TownShade.gapRamp.first)
        XCTAssertEqual(TownShade.gapColour(gapPercent: 50, limit: 10), TownShade.gapRamp.last)
        XCTAssertEqual(TownShade.gapLimit(gaps: [1, 2]), 5)
        XCTAssertEqual(TownShade.gapLimit(gaps: [100, 100]), 30)
    }

    func testRegionalCouncilsDrawUnderTowns() {
        let town = TownArea(id: "r1", nameEn: "Haifa", nameHe: "חיפה")
        let council = TownArea(id: "r2", nameEn: "Council", nameHe: "מועצה", regional: true)
        let polygons = TownShade.polygons(areas: [town, council], colours: [:], selectedId: "r1")
        XCTAssertEqual(polygons.map(\.id), ["r2", "r1"])
        XCTAssertTrue(polygons[1].selected)
        XCTAssertFalse(polygons[0].selected)
    }
}
