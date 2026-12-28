import SwiftUI
import AVFoundation
import VisionKit
import ZiondataKit

struct SearchScreen: View {
    @Environment(Shop.self) private var shop
    @State private var query = Launch.value("q") ?? ""
    @State private var results = Resource<SearchResult>()
    @State private var path: [String] = Launch.value("barcode").map { [$0] } ?? []
    @State private var scanning = Launch.value("scan") == "1"

    /// 8 to 14 digits is a barcode: the server wants those opened directly.
    static func barcode(in text: String) -> String? {
        let digits = text.trimmingCharacters(in: .whitespaces)
        return (8...14).contains(digits.count) && digits.allSatisfy { ("0"..."9").contains($0) } ? digits : nil
    }

    /// A word nobody has collected yet gets a plain reason, not the
    /// server's internal wording. (The server says "Not collected yet";
    /// this used to check for "Not saved yet" and never matched.)
    static func friendly(_ error: String) -> String {
        guard error.hasPrefix("Not collected yet") || error.hasPrefix("Not saved yet") else { return error }
        return tr("Collecting prices for this word now — they will appear here by themselves, usually within a minute.",
                  "אוספים עכשיו מחירים למילה הזו — הם יופיעו כאן מעצמם, בדרך כלל בתוך דקה.")
    }

    /// The OG site's common-product pills. Everyday Hebrew and English
    /// words answer from the collected catalogue until their full search
    /// is collected; the answer says which it is.
    static let suggestions: [(term: String, label: String)] = OverviewScreen.pills

    var body: some View {
        NavigationStack(path: $path) {
            List {
                Section {
                    Button { scanning = true } label: {
                        Label(tr("Scan a barcode", "סריקת ברקוד"), systemImage: "barcode.viewfinder")
                    }
                    if let code = Self.barcode(in: query) {
                        NavigationLink(tr("Open barcode \(code)", "פתיחת ברקוד \(code)"), value: code)
                    }
                }
                if let error = results.error {
                    Section { Text(Self.friendly(error)).foregroundStyle(Theme.amber) }
                } else if results.value == nil && query.isEmpty {
                    Text(tr("Search by product name or type a barcode.", "חפשו לפי שם מוצר או הקלידו ברקוד.")).foregroundStyle(Theme.ink2)
                    // The OG site's common-product pills. Hebrew terms, because
                    // the server only answers saved Hebrew searches.
                    ForEach(Self.suggestions, id: \.term) { suggestion in
                        Button { query = suggestion.term } label: {
                            Text(AppLanguage.isHebrew ? suggestion.term : "\(suggestion.label) · \(suggestion.term)")
                        }
                    }
                }
                if let value = results.value, value.state == "collecting", value.results.isEmpty {
                    Section {
                        HStack { ProgressView(); Text(tr("Collecting prices now — usually within a minute.", "אוספים מחירים עכשיו — בדרך כלל בתוך דקה.")) }
                    }
                } else if let value = results.value {
                    Section {
                        // The list and any typical prices in it were collected at
                        // different times; each line dates only what it names. An
                        // older server sent the list time as pricesAsOf.
                        if let resultsAsOf = value.resultsAsOf {
                            Text(PriceAge.listText(iso: resultsAsOf)).font(.caption).foregroundStyle(Theme.amber)
                            if let pricesAsOf = value.pricesAsOf, pricesAsOf != resultsAsOf {
                                Text(PriceAge.text(iso: pricesAsOf)).font(.caption).foregroundStyle(Theme.amber)
                            }
                        } else if value.source == "catalogue" {
                            Text(PriceAge.text(iso: value.pricesAsOf)).font(.caption).foregroundStyle(Theme.amber)
                        } else {
                            Text(PriceAge.listText(iso: value.pricesAsOf)).font(.caption).foregroundStyle(Theme.amber)
                        }
                        if value.source == "catalogue" {
                            Text(tr("Most-sold products already collected for this word. A full search for it has not been collected yet.",
                                    "המוצרים הנמכרים ביותר שכבר נאספו למילה הזו. חיפוש מלא טרם נאסף."))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                    Section(tr("\(value.count) products", "\(value.count) מוצרים")) {
                        ForEach(value.results) { item in
                            NavigationLink(value: item.barcode) {
                                VStack(alignment: .leading) {
                                    Text(item.name)
                                    Text([item.manufacturer, item.barcode,
                                          item.typical.map { tr("typical \(Format.shekels($0))", "טיפוסי \(Format.shekels($0))") },
                                          item.stores.map { tr("\($0) stores", "\($0) חנויות") }]
                                        .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                        }
                    }
                }
                if results.isLoading { ProgressView() }
            }
            .ziondataList()
            .navigationTitle(tr("Search", "חיפוש"))
            .navigationDestination(for: String.self) { ProductScreen(barcode: $0) }
            .searchable(text: $query, prompt: tr("Product name or barcode", "שם מוצר או ברקוד"))
            .task(id: query) {
                let term = query.trimmingCharacters(in: .whitespaces)
                guard term.count >= 2, Self.barcode(in: term) == nil else { results.clear(); return }
                try? await Task.sleep(for: .milliseconds(450))
                if Task.isCancelled { return }
                results.clear()
                // A word nobody collected yet answers "collecting" while
                // the server collects it; poll until results land.
                for _ in 0..<36 {
                    await results.load { try await shop.api.get("api/search", query: ["q": term, "limit": "60"]) }
                    if results.value?.state != "collecting" || Task.isCancelled { break }
                    try? await Task.sleep(for: .seconds(5))
                }
            }
            .onChange(of: shop.searchTerm) { _, term in
                if let term { query = term }
            }
            .task {
                if let term = shop.searchTerm { query = term }
            }
            .sheet(isPresented: $scanning) {
                ScannerSheet { code in
                    scanning = false
                    path = [code]
                }
            }
        }
    }
}

struct ProductScreen: View {
    @Environment(Shop.self) private var shop
    let barcode: String
    @State private var product = Resource<Product>()
    @State private var added = false

    var body: some View {
        ResourceView(product, retry: { Task { await load() } }) { value in
            List {
                if value.state == "collecting" {
                    Section {
                        HStack { ProgressView(); Text(tr("Collecting every store's price now — usually within a minute.", "אוספים עכשיו את המחיר בכל חנות — בדרך כלל בתוך דקה.")) }
                    }
                }
                Section {
                    Text(value.name ?? value.barcode).font(.title3.weight(.bold))
                    HStack {
                        StatTile(Format.shekels(value.stats?.min), tr("cheapest", "הזול ביותר"), tint: Theme.green)
                        StatTile(Format.shekels(value.stats?.typical), tr("typical", "טיפוסי"))
                        StatTile(Format.shekels(value.stats?.max), tr("priciest", "היקר ביותר"), tint: Theme.red)
                    }
                    .listRowInsets(EdgeInsets())
                    Text(PriceAge.text(iso: value.pricesAsOf)).font(.caption).foregroundStyle(Theme.amber)
                    if let cheapest = value.stats?.min, let typical = value.stats?.typical,
                       typical > 0, cheapest < typical {
                        Text(tr("Cheapest is \(Int(((1 - cheapest / typical) * 100).rounded()))% under the typical price.",
                                "הזול ביותר נמוך ב־\(Int(((1 - cheapest / typical) * 100).rounded()))% מהמחיר הטיפוסי."))
                            .font(.caption).foregroundStyle(Theme.green)
                    }
                    if value.source == "catalogue" {
                        Text(tr("Collected summary only: the full store-by-store prices for this product have not been collected yet.",
                                "תקציר שנאסף בלבד: המחירים המלאים לפי חנות טרם נאספו למוצר זה."))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                    Button {
                        shop.add(value)
                        added = true
                    } label: {
                        Label(added ? tr("Added to basket", "נוסף לסל") : tr("Add to basket", "הוספה לסל"),
                              systemImage: added ? "checkmark" : "plus")
                    }
                }
                if let cheapest = value.cheapest {
                    Section(tr("Cheapest now", "הכי זול עכשיו")) {
                        LabeledContent([cheapest.banner, cheapest.city].filter { !$0.isEmpty }.joined(separator: " · "),
                                       value: Format.shekels(cheapest.price))
                        Text(cheapest.store).font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
                if let stores = value.stores, !stores.isEmpty {
                    Section(tr("Cheapest stores", "החנויות הזולות")) {
                        ForEach(stores.prefix(20)) { store in
                            LabeledContent {
                                Text(Format.shekels(store.price)).monospacedDigit().foregroundStyle(Theme.green)
                            } label: {
                                Text(store.banner)
                                Text([store.storeName, AppLanguage.isHebrew ? store.cityKey : store.cityEn]
                                    .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                                    .font(.caption).lineLimit(2)
                            }
                        }
                    }
                }
                Section(tr("By chain (\(value.stats?.stores ?? 0) stores)", "לפי רשת (\(value.stats?.stores ?? 0) חנויות)")) {
                    ForEach((value.banners ?? []).sorted { ($0.median ?? .infinity) < ($1.median ?? .infinity) }) { banner in
                        LabeledContent {
                            Text(Format.shekels(banner.median)).monospacedDigit()
                        } label: {
                            Text(banner.banner)
                            Text("\(Format.shekels(banner.min))–\(Format.shekels(banner.max)) · " + (banner.stores == 1 ? tr("1 store", "חנות אחת") : tr("\(banner.stores) stores", "\(banner.stores) חנויות"))).font(.caption)
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: product.asOf, cached: product.isCached) }
        }
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
    }

    private func load() async {
        // A barcode nobody collected yet answers "collecting" while the
        // server collects it; poll until prices land (or a proven
        // not-found arrives as an error).
        for _ in 0..<36 {
            await product.load { try await shop.api.get("api/products/\(barcode)") }
            if product.value?.state != "collecting" || Task.isCancelled { break }
            try? await Task.sleep(for: .seconds(5))
        }
    }
}

/// Apple's live barcode reader; falls back to typing where there is no camera (the simulator).
struct ScannerSheet: View {
    let found: (String) -> Void
    @State private var typed = ""
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Group {
                if DataScannerViewController.isSupported && DataScannerViewController.isAvailable {
                    BarcodeScanner(found: found).ignoresSafeArea()
                } else {
                    Form {
                        Text(tr("The camera is not available. Type the barcode instead. If you turned camera access off, turn it on in Settings.",
                                "המצלמה לא זמינה. אפשר להקליד את הברקוד. אם ביטלתם את הגישה למצלמה, הפעילו אותה בהגדרות."))
                        TextField(tr("Barcode", "ברקוד"), text: $typed).keyboardType(.numberPad)
                        Button(tr("Open product", "פתיחת מוצר")) {
                            if let code = SearchScreen.barcode(in: typed) { found(code) }
                        }
                        .disabled(SearchScreen.barcode(in: typed) == nil)
                    }
                }
            }
            .navigationTitle(tr("Scan", "סריקה"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button(tr("Close", "סגירה")) { dismiss() } }
        }
        .task {
            // DataScanner reports itself unavailable until camera access is granted.
            if DataScannerViewController.isSupported { _ = await AVCaptureDevice.requestAccess(for: .video) }
        }
    }
}

struct BarcodeScanner: UIViewControllerRepresentable {
    let found: (String) -> Void

    func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.ean13, .ean8, .upce])],
                                                isHighlightingEnabled: true)
        scanner.delegate = context.coordinator
        try? scanner.startScanning()
        return scanner
    }

    func updateUIViewController(_ controller: DataScannerViewController, context: Context) {}

    static func dismantleUIViewController(_ controller: DataScannerViewController, coordinator: Coordinator) {
        controller.stopScanning()
    }

    func makeCoordinator() -> Coordinator { Coordinator(found) }

    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let found: (String) -> Void
        private var done = false
        init(_ found: @escaping (String) -> Void) { self.found = found }

        func dataScanner(_ scanner: DataScannerViewController, didAdd items: [RecognizedItem], allItems: [RecognizedItem]) {
            for case let .barcode(code) in items where !done {
                if let text = code.payloadStringValue, let barcode = SearchScreen.barcode(in: text) {
                    done = true
                    found(barcode)
                }
            }
        }
    }
}
