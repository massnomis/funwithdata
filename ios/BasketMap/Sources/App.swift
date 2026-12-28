import SwiftUI
import ZiondataKit

enum Screen: String {
    case overview, basket, search, deals, stores, more
}

@MainActor @Observable
final class Shop {
    let api = APIClient(baseURL: URL(string: "https://supermarket2.ziondata.link")!)
    let basket = SavedList<BasketLine>(key: "basket")
    /// The selected tab. Overview is home, as on the OG site; the stores
    /// map lives one tap from Overview (and in More), because five tabs
    /// is what fits a phone without an overflow tab hiding one of them.
    var screen: Screen = .overview
    /// A search handed over from Overview's pills / search box.
    var searchTerm: String?
    /// Overview navigation (screenshot aid: -tab stores opens the map).
    var overviewPath: [String] = []

    init() {
        // "home" is the tab's name now; "overview" still opens it.
        let tab = Launch.value("tab") == "home" ? "overview" : Launch.value("tab")
        switch Screen(rawValue: tab ?? "") {
        case .stores:
            screen = .overview
            overviewPath = ["stores"]
        case let tab?:
            screen = tab
        case nil:
            screen = .overview
        }
        // Screenshot aid: -demo 1 puts real products in an empty basket.
        if Launch.value("demo") == "1", basket.items.isEmpty {
            basket.replaceAll([
                BasketLine(label: "חלב טרי 3% קרטון 1 ל' תנובה", qty: 2, barcodes: [7290004131074]),
                BasketLine(label: "במבה אסם", qty: 3, barcodes: [7290000066318]),
                BasketLine(label: "קוטג' 5% תנובה", qty: 1, barcodes: [7290004127329]),
            ])
        }
    }

    func add(_ product: Product) {
        guard let barcode = Int(product.barcode) else { return }
        if var line = basket.items.first(where: { $0.barcodes == [barcode] }) {
            line.qty = min(50, line.qty + 1)
            basket.upsert(line)
        } else {
            basket.upsert(BasketLine(label: String((product.name ?? product.barcode).prefix(120)), qty: 1, barcodes: [barcode]))
        }
    }

    func add(barcode: String, label: String) {
        guard let bc = Int(barcode) else { return }
        if var line = basket.items.first(where: { $0.barcodes == [bc] }) {
            line.qty = min(50, line.qty + 1)
            basket.upsert(line)
        } else {
            basket.upsert(BasketLine(label: String(label.prefix(120)), qty: 1, barcodes: [bc]))
        }
    }

    /// Open Search with a term already typed (Overview pills).
    func search(_ term: String) {
        searchTerm = term
        screen = .search
    }
}

@main
struct BasketMapApp: App {
    @State private var shop = Shop()

    var body: some Scene {
        WindowGroup {
            TabView(selection: $shop.screen) {
                OverviewScreen()
                    .tabItem { Label(tr("Home", "בית"), systemImage: "house") }.tag(Screen.overview)
                BasketScreen()
                    .tabItem { Label(tr("Basket", "סל"), systemImage: "basket") }
                    .badge(shop.basket.items.count).tag(Screen.basket)
                SearchScreen()
                    .tabItem { Label(tr("Search", "חיפוש"), systemImage: "magnifyingglass") }.tag(Screen.search)
                DealsScreen()
                    .tabItem { Label(tr("Deals", "מבצעים"), systemImage: "tag") }.tag(Screen.deals)
                MoreScreen()
                    .tabItem { Label(tr("More", "עוד"), systemImage: "ellipsis.circle") }.tag(Screen.more)
            }
            .environment(shop)
            .ziondataStyle(accent: Theme.amber)
        }
    }
}
