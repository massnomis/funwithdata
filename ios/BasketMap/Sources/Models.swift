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
    var id: String { barcode }
}

struct SearchResult: Decodable, Sendable {
    let count: Int
    let results: [SearchItem]
}

struct Product: Decodable, Sendable {
    struct Stats: Decodable, Sendable {
        let typical: Double
        let min: Double
        let max: Double
        let stores: Int
        let banners: Int
    }
    struct Cheapest: Decodable, Sendable {
        let banner: String
        let store: String
        let city: String
        let price: Double
    }
    struct Banner: Decodable, Sendable, Identifiable {
        let banner: String
        let stores: Int
        let min: Double?
        let median: Double?
        let max: Double?
        var id: String { banner }
    }
    let barcode: String
    let name: String
    let manufacturer: String?
    let stats: Stats
    let cheapest: Cheapest
    let banners: [Banner]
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
}

struct BasketAnswer: Decodable, Sendable {
    struct Item: Decodable, Sendable, Identifiable {
        let id: Int
        let label: String
        let qty: Double
        let typical: Double?
        let cheapestBanner: String?
        let cheapestPrice: Double?
    }
    struct Store: Decodable, Sendable, Identifiable {
        let storeId: String
        let storeName: String
        let banner: String
        let cityEn: String?
        let city: String?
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
    let items: [Item]
    let typicalTotal: Double
    let stores: [Store]
    let pairs: [Pair]
    /// Cheapest stores inside the requested town, when one was requested.
    let areaStores: [Store]?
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

struct StorePoint: Decodable, Sendable, Identifiable {
    let id: String
    let lat: Double
    let lon: Double
    let banner: String
}

struct StorePoints: Decodable, Sendable {
    let count: Int
    let points: [StorePoint]
}

struct StoreRow: Decodable, Sendable, Identifiable {
    let storeId: String
    let banner: String
    let storeName: String
    let address: String?
    let city: String?
    let cityEn: String?
    var id: String { storeId }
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
