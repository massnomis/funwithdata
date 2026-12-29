import Foundation

struct Overview: Decodable, Sendable {
    let chains: Int
    let liveChains: Int
    let stores: Int
    let towns: Int
    let pipelineStatus: String
    let staleFeeds: Int
}

struct SearchItem: Decodable, Sendable, Identifiable {
    let barcode: String
    let name: String
    let manufacturer: String?
    let feeds: Int?
    /// Present on catalogue-fallback answers: how many stores list it and
    /// its typical / cheapest collected price.
    let stores: Int?
    let typical: Double?
    let min: Double?
    var id: String { barcode }
}

struct SearchResult: Decodable, Sendable {
    /// "collecting" while the server collects this word on demand; the
    /// screen polls until real results replace the collecting answer.
    let state: String?
    let count: Int
    let results: [SearchItem]
    /// "search" for a collected full search, "catalogue" for the most-sold
    /// subset shown until that word's full search is collected.
    let source: String?
    let note: String?
    let searchedAs: String?
    /// When this product list was collected. A list is not prices, so this
    /// never dates the prices a product page shows.
    let resultsAsOf: String?
    /// When the typical prices copied into this list were collected (the
    /// catalogue build), or nil when the list shows no prices. Older
    /// servers sent the list time under this name; SearchScreen reads it
    /// that way when resultsAsOf is absent.
    let pricesAsOf: String?
}

struct Product: Decodable, Sendable {
    struct Stats: Decodable, Sendable {
        let typical: Double
        let min: Double?
        let max: Double?
        let stores: Int
        let banners: Int
    }
    struct Cheapest: Decodable, Sendable {
        let banner: String
        let store: String
        let city: String
        let price: Double?
    }
    struct Banner: Decodable, Sendable, Identifiable {
        let banner: String
        let stores: Int
        let min: Double?
        let median: Double?
        let max: Double?
        var id: String { banner }
    }
    struct Store: Decodable, Sendable, Identifiable {
        let storeId: String
        let banner: String
        let storeName: String?
        let cityEn: String?
        let cityKey: String?
        let price: Double?
        var id: String { storeId }
    }
    let barcode: String
    /// "collecting" while prices are collected on demand; name/stats/
    /// cheapest/banners are absent until they land.
    let state: String?
    let name: String?
    let manufacturer: String?
    let pricesAsOf: String?
    let stats: Stats?
    let cheapest: Cheapest?
    let banners: [Banner]?
    /// Every store's price, cheapest first. Optional so older saved answers
    /// without the field still decode.
    let stores: [Store]?
    /// "catalogue" when only the collected summary is available yet.
    let source: String?
    let note: String?
}

/// `/api/stores/{id}/price`: one product's price at one store.
struct StorePrice: Decodable, Sendable {
    struct TownCheapest: Decodable, Sendable {
        let banner: String?
        let store: String?
    }
    let found: Bool
    let barcode: String
    let price: Double?
    let typical: Double?
    let rank: Int?
    let of: Int?
    let townCheapest: Double?
    let townCheapestStore: TownCheapest?
    let source: String?
    let note: String?
    let pricesAsOf: String?
}

/// A line of the basket, kept on the phone and sent to `/api/basket`.
struct BasketLine: Codable, Sendable, Identifiable, Equatable {
    var kind = "product"
    var label: String
    var qty: Double
    var barcodes: [Int]
    var id: String { barcodes.map(String.init).joined(separator: ",") + "|" + label }
}

struct BasketRequest: Encodable, Sendable {
    let items: [BasketLine]
    /// Town area id from `/api/places`; nil prices anywhere in the country.
    var area: String? = nil
    /// Neighbourhood id inside that town, when one is picked on the map.
    var hood: Int? = nil
}

struct BasketAnswer: Decodable, Sendable {
    struct Item: Decodable, Sendable, Identifiable {
        let id: Int
        let label: String
        let qty: Double
        let unit: String?
        let typical: Double?
        let lineTypical: Double?
        let cheapestBanner: String?
        let cheapestPrice: Double?
        let stores: Int?
    }
    struct Banner: Decodable, Sendable, Identifiable {
        let banner: String
        let stores: Int?
        let min: Double?
        let median: Double?
        let max: Double?
        let vsTypical: Double?
        var id: String { banner }
    }
    struct Store: Decodable, Sendable, Identifiable {
        let storeId: String
        let storeName: String
        let banner: String
        let cityEn: String?
        let city: String?
        let address: String?
        let total: Double?
        let estTotal: Double?
        let carried: Int?
        let missing: String?
        let lat: Double?
        let lon: Double?
        let dotLat: Double?
        let dotLon: Double?
        var id: String { storeId }
    }
    struct Pair: Decodable, Sendable, Identifiable {
        let city: String
        let total: Double
        let save: Double
        let storeA: String
        let storeB: String
        let listA: String?
        let listB: String?
        var id: String { city + storeA + storeB }
    }
    /// One town's cheapest eligible store, for shading the town polygons.
    struct Area: Decodable, Sendable, Identifiable {
        let areaId: String
        let cityEn: String?
        let city: String?
        let banner: String?
        let storeName: String?
        let address: String?
        let estTotal: Double?
        let carried: Int?
        let stores: Int?
        var id: String { areaId }
    }
    /// One neighbourhood's cheapest eligible store, for shading the
    /// neighbourhood polygons inside the picked town (OG basket map).
    struct Hood: Decodable, Sendable, Identifiable {
        let hood: Int
        let areaId: String?
        let banner: String?
        let storeName: String?
        let cityEn: String?
        let estTotal: Double?
        let carried: Int?
        let stores: Int?
        let hoodName: String?
        var id: Int { hood }
    }
    let items: [Item]
    let typicalTotal: Double
    let missingBarcodes: [Int]?
    let stores: [Store]
    let banners: [Banner]?
    let pairs: [Pair]
    /// Cheapest stores inside the requested town, when one was requested.
    let areaStores: [Store]?
    /// Cheapest eligible store per town (older servers may not send it).
    let areas: [Area]?
    /// How many stores were compared, and how many carry most of the list.
    let comparedStores: Int?
    let eligibleStores: Int?
    /// Oldest collection time behind the totals (ISO), when the server knows it.
    let pricesAsOf: String?
    let undatedBarcodes: Int?
    /// Cheapest eligible store per neighbourhood of the picked town,
    /// plus the countrywide rows and the picked neighbourhood echo.
    /// Older servers send none of these.
    let hoods: [Hood]?
    let allHoods: [Hood]?
    let hood: Int?
    /// Stores inside the picked neighbourhood, cheapest first.
    let hoodStores: [Store]?
}

/// A barcode the server may send as a number or as text.
struct Code: Decodable, Sendable, Equatable {
    let text: String
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let number = try? container.decode(Int.self) { text = String(number) }
        else { text = try container.decode(String.self) }
    }
}

struct Deal: Decodable, Sendable, Identifiable {
    let barcode: Code?
    let name: String
    let nameEn: String?
    let price: Double
    let typical: Double?
    let off: Double
    let banner: String
    let storeName: String?
    let cityEn: String?
    let unit: String?
    let storeId: String?
    var id: String { "\(barcode?.text ?? name)|\(storeId ?? storeName ?? banner)|\(price)" }
}

struct Deals: Decodable, Sendable {
    let count: Int
    let deals: [Deal]
}

/// One row per product in the deals list: the same barcode at five
/// stores is one bargain with five places to get it, not five rows.
/// The deepest discount (then lowest price) is the row shown, and
/// `storeCount` says how many of the returned rows it stands for.
struct DealGroup: Identifiable, Sendable {
    let deal: Deal
    let storeCount: Int
    var id: String { deal.barcode?.text ?? deal.name }
}

extension Deals {
    var grouped: [DealGroup] {
        var order: [String] = []
        var best: [String: Deal] = [:]
        var counts: [String: Int] = [:]
        for deal in deals {
            let key = deal.barcode?.text ?? deal.name
            if best[key] == nil { order.append(key) }
            counts[key, default: 0] += 1
            if let current = best[key] {
                if deal.off > current.off
                    || (deal.off == current.off && deal.price < current.price) {
                    best[key] = deal
                }
            } else {
                best[key] = deal
            }
        }
        return order.compactMap { key in
            best[key].map { DealGroup(deal: $0, storeCount: counts[key] ?? 1) }
        }
    }
}

struct StorePoint: Decodable, Sendable, Identifiable {
    let id: String
    let lat: Double
    let lon: Double
    let banner: String
    /// The chain feed's own store name, street address and town.
    /// Optional so older saved answers still decode; nil or blank
    /// means the feed does not give it — shown as unknown, not guessed.
    let storeName: String?
    let address: String?
    let city: String?
    let cityEn: String?
    let areaId: String?
    /// "street": pin geocoded from the street address. "town": only
    /// the town is known and the pin is fanned around its centre.
    let pin: String?

    var place: StorePlace {
        StorePlace(id: id, banner: banner, storeName: storeName, address: address,
                   city: city, cityEn: cityEn, pin: pin ?? "town", locationHow: nil)  // older servers: every pin is a town dot
    }
}

struct StorePoints: Decodable, Sendable {
    let count: Int
    /// Live stores with no placeable town: counted, never pinned.
    let unplaced: Int?
    let points: [StorePoint]
}

struct StoreRow: Decodable, Sendable, Identifiable {
    let storeId: String
    let banner: String
    let storeName: String
    let address: String?
    let city: String?
    let cityEn: String?
    let areaId: String?
    let locationHow: String?
    let lat: Double?
    let lon: Double?
    var id: String { storeId }

    var place: StorePlace {
        // Directory lat/lon are the town centre, not the shop, so a
        // placed store is a "town" pin here; no coords means no pin.
        StorePlace(id: storeId, banner: banner, storeName: storeName, address: address,
                   city: city, cityEn: cityEn, pin: lat == nil ? nil : "town",
                   locationHow: locationHow)
    }
}

struct StoreList: Decodable, Sendable {
    struct Town: Decodable, Sendable {
        let city: String
        let cityEn: String?
        let count: Int
    }
    let count: Int
    let townOptions: [Town]
    let stores: [StoreRow]
}

struct Place: Decodable, Sendable, Identifiable {
    let kind: String
    let areaId: String?
    let hood: Int?
    let name: String
    let nameHe: String?
    let townEn: String?
    let stores: Int
    /// [west, south, east, north]
    let bbox: [Double]
    var id: String { "\(kind)|\(areaId ?? "")|\(hood ?? -1)|\(name)" }
}

struct Places: Decodable, Sendable {
    let places: [Place]
}

/// `/api/index`: staples index per banner, as the supermarket2 website.
struct StaplesIndex: Decodable, Sendable {
    struct Row: Decodable, Sendable, Identifiable {
        let banner: String
        let brand: String?
        let items: Int?
        let stores: Int?
        let index: Double?
        let vsTypical: Double?
        var id: String { banner }
    }
    let count: Int
    let rows: [Row]
}

/// `/api/brands` and `/api/brands/{brand}`.
struct Brands: Decodable, Sendable {
    struct Brand: Decodable, Sendable, Identifiable {
        let brand: String
        let stores: Int?
        let banners: Int?
        let cities: Int?
        let perStore: Double?
        let lastUpdate: String?
        let live: Bool?
        var id: String { brand }
    }
    let count: Int
    let liveDays: Int?
    let brands: [Brand]
}

struct BrandDetail: Decodable, Sendable {
    struct Banner: Decodable, Sendable, Identifiable {
        let banner: String
        let stores: Int?
        let listings: Int?
        let status: String?
        let hours: Double?
        var id: String { banner }
    }
    struct Town: Decodable, Sendable, Identifiable {
        let area: String?
        let stores: Int?
        var id: String { area ?? "" }
    }
    let brand: String
    let stores: Int
    let bannersCount: Int
    let townsCount: Int
    let perStore: Double?
    let lastUpdate: String?
    let live: Bool?
    let banners: [Banner]
    let towns: [Town]
    let staplesIndex: [StaplesIndex.Row]
    let warnings: [String]?
}

/// `/api/pipeline`: feed freshness, the website's Data page.
struct Pipeline: Decodable, Sendable {
    struct Feed: Decodable, Sendable, Identifiable {
        let banner: String?
        let status: String?
        let hours: Double?
        let stores: Int?
        var id: String { banner ?? status ?? "" }
    }
    let status: String
    let totalChains: Int?
    let liveDays: Int?
    let feeds: [Feed]
    let stale: [Feed]
    let timelineErrors: [String]?
}

/// A list the server may send as an array or as one string.
struct FlexList: Decodable, Sendable, Equatable {
    let values: [String]
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let list = try? container.decode([String].self) { values = list }
        else if let one = try? container.decode(String.self) { values = one.isEmpty ? [] : [one] }
        else { values = [] }
    }
}

/// A number the server may send as a number or as text.
struct FlexDouble: Decodable, Sendable, Equatable {
    let value: Double?
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let number = try? container.decode(Double.self) { value = number }
        else if let text = try? container.decode(String.self) { value = Double(text) }
        else { value = nil }
    }
}

/// Months as names ("Jan") on the season page, as numbers on the exotic page.
struct FlexMonths: Decodable, Sendable, Equatable {
    let names: [String]
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let list = try? container.decode([String].self) { names = list }
        else if let numbers = try? container.decode([Int].self) {
            let all = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            names = numbers.filter { (1...12).contains($0) }.map { all[$0 - 1] }
        } else { names = [] }
    }
}

/// One produce item, shared by `/api/season` and `/api/exotic`.
struct ProduceItem: Decodable, Sendable, Identifiable {
    let key: String
    let item: String
    let he: String?
    let emoji: String?
    let kind: String?
    let basis: String?
    let typical: Double?
    let cheapestBrand: String?
    let cheapestBrandPrice: Double?
    let dearestBrand: String?
    let dearestBrandPrice: Double?
    let min: Double?
    let cheapestStore: String?
    let cheapestStoreBanner: String?
    let cheapestStoreCity: String?
    let stores: Int?
    let chains: Int?
    let netMove: Double?
    let cuts21d: Int?
    let rises21d: Int?
    let inSeason: Bool?
    let yearRound: Bool?
    let months: FlexMonths?
    let priced: Bool?
    var id: String { key }
    var title: String { [emoji, item].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " ") }
}

struct StorePricePoint: Decodable, Sendable, Identifiable {
    let storeId: String
    let banner: String?
    let storeName: String?
    let cityEn: String?
    let price: Double?
    let dotLat: Double?
    let dotLon: Double?
    let lat: Double?
    let lon: Double?
    var id: String { storeId }
    var mapLat: Double? { dotLat ?? lat }
    var mapLon: Double? { dotLon ?? lon }
}

/// `/api/season` and `/api/season/{key}`. No price date is sent, so the
/// screens say that instead of implying the prices are fresh.
struct Season: Decodable, Sendable {
    struct Cheapest: Decodable, Sendable {
        let key: String
        let item: String
        let emoji: String?
        let typical: Double?
        let cheapestBrand: String?
    }
    struct Drop: Decodable, Sendable {
        let key: String
        let item: String
        let emoji: String?
        let netMove: Double?
        let cuts21d: Int?
    }
    let ready: Bool
    let building: Bool?
    let message: String?
    let month: String?
    let kind: String?
    let cheapestKg: Cheapest?
    let biggestDrop: Drop?
    let fallingCount: Int?
    let items: [ProduceItem]?
}

struct SeasonDetail: Decodable, Sendable {
    struct Point: Decodable, Sendable {
        let date: String
        let typical: Double?
        let cheapestChain: Double?
        let stores: Int?
    }
    struct Brand: Decodable, Sendable, Identifiable {
        let brand: String
        let price: Double?
        let stores: Int?
        let typical: Double?
        let vsTypical: Double?
        var id: String { brand }
    }
    struct Variety: Decodable, Sendable {
        let name: String
        let brand: String?
        let basis: String?
        let organic: Bool?
        let price: Double?
        let low: Double?
        let stores: Int?
    }
    let item: ProduceItem
    let history: [Point]
    let brands: [Brand]
    let varieties: [Variety]
    let map: [StorePricePoint]
}

/// `/api/exotic` and `/api/exotic/{key}`.
struct Exotic: Decodable, Sendable {
    struct NotPriced: Decodable, Sendable, Identifiable {
        let item: String
        var id: String { item }
    }
    struct Markup: Decodable, Sendable, Identifiable {
        let key: String
        let market: String?
        let basis: String?
        let wholesale: Double?
        let shelf: Double?
        let markup: Double?
        let stores: Int?
        var id: String { key }
    }
    struct Carrier: Decodable, Sendable, Identifiable {
        let brand: String
        let fruits: Int?
        let avgShare: Double?
        let of: Int?
        var id: String { brand }
    }
    let ready: Bool
    let message: String?
    let fruitsPriced: Int?
    let fruitsTotal: Int?
    let notPriced: [NotPriced]?
    let storesSelling: Int?
    let lineup: [ProduceItem]?
    let markups: [Markup]?
    let chains: [Carrier]?
}

struct ExoticDetail: Decodable, Sendable {
    struct Chain: Decodable, Sendable, Identifiable {
        let brand: String
        let stores: Int?
        let min: Double?
        let median: Double?
        let max: Double?
        let store: String?
        let banner: String?
        let city: String?
        let vs: Double?
        var id: String { brand }
    }
    struct Store: Decodable, Sendable, Identifiable {
        let storeId: String
        let banner: String?
        let storeName: String?
        let cityEn: String?
        let price: Double?
        var id: String { storeId }
    }
    let key: String
    let chains: [Chain]
    let stores: [Store]
    let map: [StorePricePoint]
}

/// `/api/wholesale` and one item's monthly history. `surveyDate` is the
/// price date; the screens show its age, not the fetch time, as the age.
struct Wholesale: Decodable, Sendable {
    struct Item: Decodable, Sendable, Identifiable {
        let productId: Int
        let name: String?
        let item: String?
        let variety: String?
        let key: String?
        let category: String?
        let basis: String?
        let grade: String?
        let price: Double?
        let priceA: Double?
        let priceM: Double?
        let change: Double?
        let week: Double?
        let month: Double?
        let year: Double?
        let vsMonth: Double?
        let vsYear: Double?
        var id: String { "\(productId)|\(grade ?? "")" }
    }
    struct IndexPoint: Decodable, Sendable {
        let date: String
        let index: Double?
        let products: Int?
    }
    struct Markup: Decodable, Sendable, Identifiable {
        let key: String
        let item: String?
        let kind: String?
        let basis: String?
        let wholesale: Double?
        let shelf: Double?
        let markup: Double?
        let stores: Int?
        var id: String { key }
    }
    let ready: Bool
    let message: String?
    let surveyDate: String?
    let items: Int?
    let up: Int?
    let down: Int?
    let latest: [Item]?
    let moversUp: [Item]?
    let moversDown: [Item]?
    let index: [IndexPoint]?
    let markup: [Markup]?
}

struct WholesaleHistory: Decodable, Sendable {
    struct Point: Decodable, Sendable {
        let date: String
        let priceA: Double?
        let priceM: Double?
    }
    let productId: Int
    let period: String?
    let points: [Point]
}

/// `/api/meat`: beef and cheese per kilo. `pricesAsOf` dates the oldest
/// source price the answer was built from.
struct Meat: Decodable, Sendable {
    struct Aisle: Decodable, Sendable, Identifiable {
        let key: String
        let label: String
        var id: String { key }
    }
    struct Banner: Decodable, Sendable, Identifiable {
        let banner: String
        let brand: String?
        let index: Double?
        let vsTypical: Double?
        let products: Int?
        let stores: Int?
        var id: String { banner }
    }
    struct ProductRow: Decodable, Sendable, Identifiable {
        let product: String
        let typicalKg: Double?
        let cheapestKg: Double?
        let cheapestBanner: String?
        let cheapestStore: String?
        let stores: Int?
        var id: String { product }
    }
    struct Town: Decodable, Sendable, Identifiable {
        let cityEn: String?
        let vs: Double?
        let stores: Int?
        let lat: Double?
        let lon: Double?
        var id: String { cityEn ?? "" }
    }
    let aisle: String
    let aisles: [Aisle]
    let notCollected: [String]?
    let productsCount: Int
    let minProducts: Int?
    let banners: [Banner]
    let products: [ProductRow]
    let towns: [Town]
    let generatedAt: String?
    let partial: Bool?
    let refreshing: Bool?
    let pricesAsOf: String?
}

/// `/api/history/...`: shelf timelines and the staples series.
struct ShelfSearch: Decodable, Sendable {
    struct Item: Decodable, Sendable, Identifiable {
        let itemCode: String
        let names: [String]?
        let manufacturer: String?
        var id: String { itemCode }
    }
    let query: String
    let items: [Item]
}

struct ShelfHistory: Decodable, Sendable {
    struct Current: Decodable, Sendable, Identifiable {
        let chainName: String?
        let stores: Int?
        let min: Double?
        let median: Double?
        let max: Double?
        var id: String { chainName ?? "" }
    }
    struct Step: Decodable, Sendable {
        let chain: String
        let date: String
        let price: Double?
        let band: String?
    }
    struct Promotion: Decodable, Sendable {
        let chain: String?
        let chainName: String?
        let description: String?
        let discountedPrice: FlexDouble?
        let startDate: String?
        let endDate: String?
    }
    let itemCode: String
    let truncated: Bool?
    let current: [Current]
    let steps: [Step]
    let recordStart: String?
    let promotions: [Promotion]
}

struct Staples: Decodable, Sendable {
    struct Item: Decodable, Sendable, Identifiable {
        let barcode: String
        let label: String
        let emoji: String?
        var id: String { barcode }
    }
    let items: [Item]
}

struct StapleHistory: Decodable, Sendable {
    struct Point: Decodable, Sendable {
        let date: String
        let typical: Double?
        let stores: Int?
        let lowCoverage: Bool?
    }
    let barcode: String
    let points: [Point]
    let storesNow: Int?
    let error: String?
}

/// `/api/assortment`: who sells what. No price date is sent.
struct Assortment: Decodable, Sendable {
    struct TierRules: Decodable, Sendable {
        let discountAt: Double?
        let premiumAt: Double?
    }
    struct Banner: Decodable, Sendable, Identifiable {
        let banner: String
        let brand: String?
        let stores: Int?
        let sold: Int?
        let breadth: Double?
        let level: Double?
        let tier: String?
        let range: String?
        let strong: FlexList?
        let thin: FlexList?
        let cheapAisles: FlexList?
        let dearAisles: FlexList?
        let ranked: Bool?
        let summary: String?
        var id: String { banner }
    }
    struct GridRow: Decodable, Sendable, Identifiable {
        let banner: String
        let cells: [String: Double?]
        var id: String { banner }
    }
    struct Store: Decodable, Sendable, Identifiable {
        let storeId: String
        let banner: String?
        let storeName: String?
        let cityEn: String?
        let level: Double?
        let vsBanner: Double?
        let tier: String?
        let summary: String?
        var id: String { storeId }
    }
    struct MapStore: Decodable, Sendable, Identifiable {
        let storeId: String
        let banner: String?
        let storeName: String?
        let tier: String?
        let level: Double?
        let dotLat: Double?
        let dotLon: Double?
        let lat: Double?
        let lon: Double?
        var id: String { storeId }
        var mapLat: Double? { dotLat ?? lat }
        var mapLon: Double? { dotLon ?? lon }
    }
    let ready: Bool
    let message: String?
    let itemsCompared: Int?
    let bannersProfiled: Int?
    let storesProfiled: Int?
    let minProfileStores: Int?
    let tiers: [String: Int]?
    let tierRules: TierRules?
    let hasStorePrices: Bool?
    let differences: [String]?
    let banners: [Banner]?
    let aisles: [String]?
    let grid: [GridRow]?
    let stores: [Store]?
    let map: [MapStore]?
}
