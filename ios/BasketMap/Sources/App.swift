import SwiftUI
import ZiondataKit

enum Screen: String {
    case basket, search, deals, stores, more
}

@MainActor @Observable
final class Shop {
    let api = APIClient(baseURL: URL(string: "https://supermarket2.ziondata.link")!)
    let basket = SavedList<BasketLine>(key: "basket")

    init() {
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
            basket.upsert(BasketLine(label: String(product.name.prefix(120)), qty: 1, barcodes: [barcode]))
        }
    }
}

@main
struct BasketMapApp: App {
    @State private var shop = Shop()
    @State private var screen = Screen(rawValue: Launch.value("tab") ?? "") ?? .basket

    var body: some Scene {
        WindowGroup {
            TabView(selection: $screen) {
                BasketScreen()
                    .tabItem { Label(tr("Basket", "סל"), systemImage: "basket") }
                    .badge(shop.basket.items.count).tag(Screen.basket)
                SearchScreen()
                    .tabItem { Label(tr("Search", "חיפוש"), systemImage: "magnifyingglass") }.tag(Screen.search)
                DealsScreen()
                    .tabItem { Label(tr("Deals", "מבצעים"), systemImage: "tag") }.tag(Screen.deals)
                StoresScreen()
                    .tabItem { Label(tr("Stores", "חנויות"), systemImage: "map") }.tag(Screen.stores)
                MoreScreen()
                    .tabItem { Label(tr("More", "עוד"), systemImage: "ellipsis.circle") }.tag(Screen.more)
            }
            .environment(shop)
            .ziondataStyle(accent: Theme.amber)
        }
    }
}
