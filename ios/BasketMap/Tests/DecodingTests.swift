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
        XCTAssertFalse(basket.areas?.isEmpty ?? true)
        XCTAssertNotNil(basket.areas?.first?.estTotal)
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

    func testPopularDecodes() throws {
        let popular: PopularAnswer = try fixture("popular")
        XCTAssertEqual(popular.items.first?.stores, 1800)
        XCTAssertEqual(popular.items.first?.spreadPct, 23.2)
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
        // The server's actual wording; the old check never matched it.
        XCTAssertFalse(SearchScreen.friendly("Not collected yet: nobody has collected prices for 'חלב' yet").contains("Not collected"))
        XCTAssertEqual(SearchScreen.friendly("HTTP 502"), "HTTP 502")
    }

    func testHoodJoinNeverGuessesATown() {
        let places = [
            Place(kind: "town", areaId: "r1", hood: nil, name: "Tel-Aviv", nameHe: "תל אביב", townEn: nil, stores: 40, bbox: []),
            Place(kind: "hood", areaId: "r1", hood: 7, name: "לב תל אביב", nameHe: "לב תל אביב", townEn: "Tel-Aviv", stores: 37, bbox: []),
            Place(kind: "hood", areaId: "r1", hood: 8, name: "ריקה", nameHe: "ריקה", townEn: "Tel-Aviv", stores: 0, bbox: []),
            Place(kind: "hood", areaId: nil, hood: 9, name: "לא ממוקמת", nameHe: "לא ממוקמת", townEn: nil, stores: 3, bbox: []),
            Place(kind: "hood", areaId: "r2", hood: 10, name: "אחרת", nameHe: "אחרת", townEn: nil, stores: 5, bbox: []),
        ]
        XCTAssertEqual(Hoods.inTown(places, areaId: "r1").map(\.hood), [7, 8])
        // Hoods with no store stay unshaded; unplaced hoods are not assigned.
        XCTAssertEqual(Hoods.countValues(places, areaId: "r1"), ["h:7": 37])
        XCTAssertEqual(Hoods.hoodId(fromPolygonId: "h:7"), 7)
        XCTAssertNil(Hoods.hoodId(fromPolygonId: "r1382494"))
    }

    func testOverviewCheapestChainPick() {
        let rows = [
            StaplesIndex.Row(banner: "Dear", brand: nil, items: 16, stores: 20, index: 108, vsTypical: 8),
            StaplesIndex.Row(banner: "Cheap", brand: nil, items: 16, stores: 24, index: 84.5, vsTypical: -15.5),
            StaplesIndex.Row(banner: "Unknown", brand: nil, items: nil, stores: nil, index: nil, vsTypical: nil),
        ]
        XCTAssertEqual(OverviewScreen.cheapestChains(rows).map(\.banner), ["Cheap", "Dear"])
        XCTAssertEqual(OverviewScreen.pills.count, 8)
    }

    func testCatalogueSearchAnswerDecodes() throws {
        let json = """
        {"query":"milk","searched_as":"חלב","count":1,"offset":0,"source":"catalogue",
         "note":"Showing the most-sold products already collected for this word.",
         "results":[{"barcode":"7290004131074","name":"חלב טרי 3%","manufacturer":null,
                      "feeds":null,"stores":1803,"typical":7.35,"min":5.9}],
         "prices_as_of":"2026-12-27T10:00:00+00:00"}
        """
        let search = try APIClient.decoder().decode(SearchResult.self, from: Data(json.utf8))
        XCTAssertEqual(search.source, "catalogue")
        XCTAssertEqual(search.results.first?.typical, 7.35)
        XCTAssertEqual(search.results.first?.stores, 1803)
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

    func testBasketHoodsAndStorePriceDecode() throws {
        let json = """
        {"items":[],"typical_total":38.9,"stores":[],"pairs":[],
         "hoods":[{"hood":1870,"area_id":"r1382494","banner":"Yohananof","store_name":"x","city_en":"Tel-Aviv","est_total":32.3,"carried":3,"stores":2,"hood_name":"Yad Eliyahu"}],
         "all_hoods":[],"hood":1870,"hood_stores":[]}
        """
        let answer = try APIClient.decoder().decode(BasketAnswer.self, from: Data(json.utf8))
        XCTAssertEqual(answer.hoods?.first?.hoodName, "Yad Eliyahu")
        XCTAssertEqual(answer.hood, 1870)
        let body = try JSONEncoder().encode(BasketRequest(
            items: [BasketLine(label: "milk", qty: 1, barcodes: [1])], area: "r1382494", hood: 1870))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: Any])
        XCTAssertEqual(object["hood"] as? Int, 1870)
        let price = try APIClient.decoder().decode(StorePrice.self, from: Data(
            #"{"found":true,"barcode":"7290004131074","price":7.2,"typical":7.35,"rank":26,"of":1803}"#.utf8))
        XCTAssertEqual(price.price, 7.2)
        XCTAssertEqual(price.rank, 26)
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

    func testTownShapesDecodeAndShade() throws {
        let json = """
        {"type":"FeatureCollection","features":[
          {"type":"Feature","properties":{"area_id":"r1","name_he":"א","name_en":"A"},
           "geometry":{"type":"Polygon","coordinates":[[[34.7,32.0],[34.9,32.0],[34.9,32.2],[34.7,32.0]]]}},
          {"type":"Feature","properties":{"area_id":"r2","name_he":"ב","name_en":"B"},
           "geometry":{"type":"MultiPolygon","coordinates":[[[[35.0,31.0],[35.2,31.0],[35.2,31.2],[35.0,31.0]]]]}}
        ]}
        """
        let shapes = try APIClient.decoder().decode(TownShapes.self, from: Data(json.utf8))
        XCTAssertEqual(shapes.features.count, 2)
        let polygons = shapes.polygons(values: ["r1": 10, "r2": 20], selected: "r2", colour: priceColour)
        XCTAssertEqual(polygons.count, 2)
        XCTAssertEqual(polygons.first?.style.fill, 0x0F7A45)  // cheapest is green
        XCTAssertEqual(polygons.last?.style.fill, 0xD63B3B)  // dearest is red
        XCTAssertEqual(polygons.last?.selected, true)
        // Solid shading: no half-transparent fills.
        XCTAssertTrue(polygons.allSatisfy { $0.style.fillAlpha == 1.0 })
        // A town with no value is solid no-data grey, drawn and
        // labelled in the legend — never unshaded, never average.
        let partial = shapes.polygons(values: ["r1": 10], selected: nil, colour: priceColour)
        XCTAssertEqual(partial.count, 2)
        XCTAssertEqual(partial.last?.style.fill, HeatRamp.noData)
        XCTAssertEqual(partial.last?.style.fillAlpha, 1.0)
        // Canonical ramp: price cheap green → dear red; store
        // count few red → many green.
        XCTAssertEqual(priceColour(0), 0x0F7A45)
        XCTAssertEqual(priceColour(0.5), 0xF2C14E)
        XCTAssertEqual(priceColour(1), 0xD63B3B)
        XCTAssertEqual(countColour(0), 0xD63B3B)  // fewest stores
        XCTAssertEqual(countColour(1), 0x0F7A45)  // most stores
        XCTAssertEqual(countLegendRamp.first, 0xD63B3B)
        XCTAssertEqual(countLegendRamp.last, 0x0F7A45)
        XCTAssertEqual(priceLegendRamp.first, 0x0F7A45)
        XCTAssertEqual(priceLegendRamp.last, 0xD63B3B)
        // Hood scope: onlyIDs keeps the nationwide hood file from
        // greying the whole country over one town.
        let scoped = shapes.polygons(values: ["r1": 10], selected: nil,
                                     onlyIDs: ["r1"], colour: priceColour)
        XCTAssertEqual(scoped.map(\.id), ["r1"])
    }
}

final class StoreAddressTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    func testMapStoresCarryAddressAndPinKind() throws {
        let points: StorePoints = try fixture("mapstores")
        XCTAssertEqual(points.unplaced, 41)
        XCTAssertEqual(points.points[0].address, "הרצל 5")
        XCTAssertEqual(points.points[0].pin, "town")
        XCTAssertEqual(points.points[0].place.pin, "town")
        XCTAssertNil(points.points[1].address)
        XCTAssertEqual(points.points[1].pin, "street")
        // Older points without the new fields still decode, as town pins.
        XCTAssertNil(points.points[2].address)
        XCTAssertEqual(points.points[2].place.pin, "town")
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

    func testDuplicateAreaIdsDoNotCrash() throws {
        let json = #"{"max":9,"areas":[{"area_id":"r1","stores":9},{"area_id":"r1","stores":3}]}"#
        let counts = try APIClient.decoder().decode(AreaCounts.self, from: Data(json.utf8))
        XCTAssertEqual(counts.byId["r1"], 9)  // first wins, no crash
    }
}
