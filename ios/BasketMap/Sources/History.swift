import SwiftUI
import ZiondataKit

/// Price history and who sells what: the supermarket2 website pages,
/// same API. History points carry their own dates; who-sells-what sends
/// no price date, and the screen says so.

struct HistoryScreen: View {
    @State private var source = Launch.value("source") ?? "shelf"

    var body: some View {
        List {
            Section {
                Picker(tr("Source", "מקור"), selection: $source) {
                    Text(tr("Supermarket shelf", "מדף הסופרמרקט")).tag("shelf")
                    Text(tr("Staples", "מצרכי יסוד")).tag("staples")
                }
                .pickerStyle(.segmented)
                Text(tr("Shelf prices over time from the files every food chain publishes, as collected by over.org.il, plus longer-term staple series. Wholesale history is on the Wholesale screen.",
                        "מחירי מדף לאורך זמן מהקבצים שכל רשת מזון מפרסמת, כפי שנאספו ב־over.org.il, ועוד סדרות ארוכות של מצרכי יסוד. היסטוריה סיטונאית נמצאת במסך הסיטונאי."))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            if source == "shelf" {
                ShelfHistorySection()
            } else {
                StaplesHistorySection()
            }
        }
        .ziondataList()
        .navigationTitle(tr("Price history", "היסטוריית מחירים"))
    }
}

private struct ShelfHistorySection: View {
    @Environment(Shop.self) private var shop
    @State private var query = ""
    @State private var results = Resource<ShelfSearch>()

    var body: some View {
        Section {
            TextField(tr("Hebrew or English name, or a barcode", "שם בעברית או באנגלית, או ברקוד"), text: $query)
                .autocorrectionDisabled()
            if results.isLoading {
                HStack {
                    ProgressView()
                    Text(tr("Searching the history records…", "מחפשים ברשומות ההיסטוריה…"))
                        .font(.caption).foregroundStyle(Theme.ink2)
                }
            }
            if let error = results.error {
                Text(error).foregroundStyle(Theme.amber)
            }
            if let value = results.value, value.items.isEmpty {
                Text(tr("No product with that name in the history records.",
                        "אין מוצר בשם הזה ברשומות ההיסטוריה."))
                    .foregroundStyle(Theme.ink2)
            }
            ForEach(Array((results.value?.items ?? []).prefix(12))) { item in
                NavigationLink {
                    ShelfItemScreen(code: item.itemCode, title: item.names?.first ?? item.itemCode)
                } label: {
                    VStack(alignment: .leading) {
                        Text(item.names?.first ?? item.itemCode)
                        Text([item.manufacturer, item.itemCode].compactMap { $0 }
                            .filter { !$0.isEmpty }.joined(separator: " · "))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
            }
        } header: {
            Text(tr("Find a product", "חיפוש מוצר"))
        }
        .task(id: query) {
            let term = query.trimmingCharacters(in: .whitespaces)
            guard term.count >= 2 else { results.clear(); return }
            try? await Task.sleep(for: .milliseconds(450))
            if Task.isCancelled { return }
            await results.load {
                try await shop.api.get("api/history/shelf/search", query: ["q": term], timeout: 180)
            }
        }
    }
}

struct ShelfItemScreen: View {
    @Environment(Shop.self) private var shop
    let code: String
    let title: String
    @State private var history = Resource<ShelfHistory>()

    var body: some View {
        Group {
            if let value = history.value {
                List {
                    Section {
                        if value.truncated == true {
                            Text(tr("over.org.il returned a partial history for this product.",
                                    "over.org.il החזיר היסטוריה חלקית למוצר הזה."))
                                .font(.caption).foregroundStyle(Theme.amber)
                        }
                        if let start = value.recordStart {
                            Text(tr("Record starts \(start).", "הרשומה מתחילה ב־\(start)."))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                        Text(tr("Current prices below are the latest in the record, not a live shelf check.",
                                "המחירים הנוכחיים למטה הם האחרונים ברשומה, לא בדיקת מדף חיה."))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                    Section(tr("Current shelf price by chain", "מחיר מדף נוכחי לפי רשת")) {
                        ForEach(value.current) { chain in
                            LabeledContent {
                                Text(Format.shekels(chain.median)).monospacedDigit()
                            } label: {
                                Text(chain.chainName ?? "–")
                                Text(tr("\(Format.shekels(chain.min))–\(Format.shekels(chain.max)) · \(chain.stores ?? 0) stores",
                                        "\(Format.shekels(chain.min))–\(Format.shekels(chain.max)) · \(chain.stores ?? 0) חנויות"))
                                    .font(.caption)
                            }
                        }
                    }
                    let points = Self.points(in: value)
                    if !points.isEmpty {
                        Section {
                            PriceLine(points: points)
                        } header: {
                            Text(tr("Price over time", "מחיר לאורך זמן"))
                        } footer: {
                            Text(tr("Each chain's cheapest store price, step by step. First four chains in the record.",
                                    "מחיר החנות הזולה של כל רשת, צעד אחר צעד. ארבע הרשתות הראשונות ברשומה."))
                        }
                    }
                    if !value.promotions.isEmpty {
                        Section(tr("Promotions", "מבצעים")) {
                            ForEach(Array(value.promotions.prefix(25).enumerated()), id: \.offset) { _, promo in
                                LabeledContent {
                                    Text(Format.shekels(promo.discountedPrice?.value)).monospacedDigit()
                                } label: {
                                    Text(promo.description ?? promo.chainName ?? promo.chain ?? "–")
                                    Text([promo.chainName ?? promo.chain, promo.endDate]
                                        .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                                        .font(.caption)
                                }
                            }
                        }
                    }
                }
                .ziondataList()
                .safeAreaInset(edge: .bottom) { AsOfBar(asOf: history.asOf, cached: history.isCached) }
            } else if let error = history.error {
                EmptyState(tr("Could not load", "הטעינה נכשלה"), symbol: "wifi.exclamationmark",
                           message: error, retry: { Task { await load() } })
            } else {
                ProgressView(tr("Loading every chain's price history. The first look can take a minute…",
                                "טוענים את היסטוריית המחירים של כל רשת. המבט הראשון יכול לקחת דקה…"))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
    }

    /// Cheapest-store steps for the first four chains, as on the website.
    static func points(in value: ShelfHistory) -> [DatedPrice] {
        var chains: [String] = []
        for step in value.steps where !chains.contains(step.chain) {
            chains.append(step.chain)
            if chains.count == 4 { break }
        }
        return value.steps.compactMap { step in
            guard chains.contains(step.chain), step.band == "min_price",
                  let date = PriceAge.day(step.date), let price = step.price else { return nil }
            return DatedPrice(date: date, price: price, series: step.chain)
        }
    }

    private func load() async {
        await history.load { try await shop.api.get("api/history/shelf/\(code)", timeout: 240) }
    }
}

private struct StaplesHistorySection: View {
    @Environment(Shop.self) private var shop
    @State private var staples = Resource<Staples>()
    @State private var picked = Launch.value("staple") ?? ""
    @State private var series = Resource<StapleHistory>()

    private var barcode: String { picked.isEmpty ? (staples.value?.items.first?.barcode ?? "") : picked }

    var body: some View {
        Section {
            if let error = staples.error {
                Text(error).foregroundStyle(Theme.amber)
            }
            Picker(tr("Staple", "מצרך יסוד"), selection: $picked) {
                ForEach(staples.value?.items ?? []) { item in
                    Text("\(item.emoji ?? "") \(item.label)").tag(item.barcode)
                }
            }
            if series.isLoading, series.value == nil { ProgressView() }
            if let error = series.error { Text(error).foregroundStyle(Theme.amber) }
            if let value = series.value {
                HStack {
                    StatTile("\(value.storesNow ?? 0)", tr("stores now", "חנויות עכשיו"))
                    StatTile("\(value.points.count)", tr("months shown", "חודשים מוצגים"))
                    if let last = value.points.last {
                        StatTile(Format.shekels(last.typical),
                                 tr("typical, \(String(last.date.prefix(7)))", "טיפוסי, \(String(last.date.prefix(7)))"))
                    }
                }
                .listRowInsets(EdgeInsets())
                PriceLine(points: value.points.compactMap { point in
                    guard let date = PriceAge.day(point.date), let price = point.typical else { return nil }
                    return DatedPrice(date: date, price: price, series: tr("Typical", "טיפוסי"))
                })
            }
        } header: {
            Text(tr("Staples", "מצרכי יסוד"))
        } footer: {
            Text(tr("Older months use the stores' current prices and the day each last changed. Thin months are left out.",
                    "חודשים ישנים משתמשים במחירים הנוכחיים של החנויות וביום שבו כל אחד השתנה לאחרונה. חודשים דלים מושמטים."))
        }
        .task {
            await staples.load { try await shop.api.get("api/history/staples", timeout: 120) }
            if picked.isEmpty { picked = staples.value?.items.first?.barcode ?? "" }
        }
        .task(id: barcode) {
            guard !barcode.isEmpty else { return }
            await series.load { try await shop.api.get("api/history/staples/\(barcode)", timeout: 180) }
        }
    }
}

struct AssortmentScreen: View {
    @Environment(Shop.self) private var shop
    @State private var assortment = Resource<Assortment>()
    @State private var query = ""

    var body: some View {
        ResourceView(assortment, retry: { Task { await load() } }) { value in
            List {
                Section {
                    Text(tr("Which banners sell which products, and what that says about each one: how its prices compare with the typical price, how wide its range is, and which aisles it is strong, thin, cheap or dear in.",
                            "אילו מותגים מוכרים אילו מוצרים, ומה זה אומר על כל אחד: איך המחירים שלו מול המחיר הטיפוסי, כמה רחב המבחר, ובאילו מחלקות הוא חזק, דל, זול או יקר."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                    Text(PriceAge.text(iso: nil)).font(.caption).foregroundStyle(Theme.amber)
                }
                if !value.ready {
                    Text(value.message ?? tr("The product catalogue and produce prices are still being built. Try again later.",
                                             "קטלוג המוצרים ומחירי התוצרת עדיין נבנים. נסו שוב מאוחר יותר."))
                        .foregroundStyle(Theme.amber)
                } else {
                    Section {
                        HStack {
                            StatTile(Format.number(value.itemsCompared), tr("items compared", "פריטים בהשוואה"))
                            StatTile("\(value.bannersProfiled ?? 0)", tr("banners profiled", "מותגים בפרופיל"))
                            StatTile(Format.number(value.storesProfiled), tr("stores profiled", "חנויות בפרופיל"))
                        }
                        .listRowInsets(EdgeInsets())
                        if let tiers = value.tiers {
                            LabeledContent(tr("Discount · mid · premium", "מוזל · ביניים · פרימיום"),
                                           value: "\(tiers["Discount"] ?? 0) · \(tiers["Mid-priced"] ?? 0) · \(tiers["Premium"] ?? 0)")
                        }
                        if value.hasStorePrices == false {
                            Text(tr("Store-by-store catalogue prices arrive with the next catalogue build; until then store profiles use fruit and vegetable prices only.",
                                    "מחירי קטלוג לפי חנות יגיעו עם בניית הקטלוג הבאה; עד אז פרופילי החנויות משתמשים רק במחירי פירות וירקות."))
                                .font(.caption).foregroundStyle(Theme.amber)
                        }
                    }
                    if let lines = value.differences, !lines.isEmpty {
                        Section(tr("How the chains differ", "איך הרשתות שונות")) {
                            ForEach(lines, id: \.self) { Text($0) }
                        }
                    }
                    Section {
                        ForEach((value.banners ?? []).filter {
                            query.isEmpty || $0.banner.localizedCaseInsensitiveContains(query)
                        }) { banner in
                            VStack(alignment: .leading, spacing: 2) {
                                HStack {
                                    Text(banner.banner).font(.headline)
                                    if banner.ranked == false {
                                        Text(tr("few stores", "מעט חנויות")).font(.caption2)
                                            .foregroundStyle(Theme.ink2)
                                    }
                                    Spacer()
                                    Text(pctText(banner.level)).font(.headline).monospacedDigit()
                                        .foregroundStyle((banner.level ?? 0) < 0 ? Theme.green : Theme.red)
                                }
                                Text([[banner.tier, banner.range].compactMap { $0 }.joined(separator: " · "),
                                      banner.stores.map { tr("\($0) stores", "\($0) חנויות") },
                                      banner.breadth.map { tr("\(Int(($0 * 100).rounded()))% of catalogue",
                                                               "\(Int(($0 * 100).rounded()))% מהקטלוג") }]
                                    .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                                    .font(.caption).foregroundStyle(Theme.ink2)
                                if let strong = banner.strong?.values, !strong.isEmpty {
                                    Text(tr("Strong in \(strong.joined(separator: ", "))",
                                            "חזק ב־\(strong.joined(separator: ", "))"))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                                if let thin = banner.thin?.values, !thin.isEmpty {
                                    Text(tr("Thin in \(thin.joined(separator: ", "))",
                                            "דל ב־\(thin.joined(separator: ", "))"))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                            .accessibilityElement(children: .combine)
                        }
                    } header: {
                        Text(tr("Banner profiles", "פרופילי מותגים"))
                    } footer: {
                        Text(tr("Level is the banner's average gap to the typical price. Breadth is how much of the catalogue it sells. Banners with at least \(value.minProfileStores ?? 0) pricing stores are ranked.",
                                "הרמה היא הפער הממוצע של המותג מהמחיר הטיפוסי. הרוחב הוא כמה מהקטלוג הוא מוכר. מותגים עם לפחות \(value.minProfileStores ?? 0) חנויות מתמחרות מדורגים."))
                    }
                    if let grid = value.grid, let aisles = value.aisles, !grid.isEmpty {
                        Section {
                            ForEach(grid) { row in
                                DisclosureGroup(row.banner) {
                                    ForEach(aisles, id: \.self) { aisle in
                                        LabeledContent(aisle, value: pctText(row.cells[aisle] ?? nil))
                                    }
                                }
                            }
                        } header: {
                            Text(tr("Aisle profile", "פרופיל מחלקות"))
                        } footer: {
                            Text(tr("Each cell is the banner's gap to the typical price in that aisle. Negative is cheaper.",
                                    "כל תא הוא הפער של המותג מהמחיר הטיפוסי במחלקה הזו. שלילי הוא זול יותר."))
                        }
                    }
                    if let map = value.map, !map.isEmpty {
                        Section {
                            ZiondataMap(items: map.compactMap { store in
                                guard let lat = store.mapLat, let lon = store.mapLon else { return nil }
                                return MapItem(id: store.storeId, lat: lat, lon: lon,
                                               title: "\(store.banner ?? "") · \(store.storeName ?? "")",
                                               subtitle: store.tier ?? "",
                                               color: store.tier == "Discount" ? 0x4CCB7A
                                                   : store.tier == "Premium" ? 0xE5484D : 0x8A8A8A,
                                               clusters: true)
                            })
                            .frame(height: 280)
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                            .listRowInsets(EdgeInsets(top: 8, leading: 16, bottom: 8, trailing: 16))
                        } header: {
                            Text(tr("On the map", "על המפה"))
                        } footer: {
                            Text(tr("Each dot is a store, coloured by its tier: green discount, grey mid-priced, red premium.",
                                    "כל נקודה היא חנות, בצבע לפי הרמה שלה: ירוק מוזל, אפור ביניים, אדום פרימיום."))
                        }
                    }
                    if let stores = value.stores, !stores.isEmpty {
                        Section {
                            ForEach(stores.filter {
                                query.isEmpty
                                    || "\($0.banner ?? "") \($0.storeName ?? "") \($0.cityEn ?? "")"
                                        .localizedCaseInsensitiveContains(query)
                            }) { store in
                                LabeledContent {
                                    Text(pctText(store.level)).monospacedDigit()
                                        .foregroundStyle((store.level ?? 0) < 0 ? Theme.green : Theme.red)
                                } label: {
                                    Text([store.banner, store.storeName].compactMap { $0 }
                                        .joined(separator: " · "))
                                    Text([store.cityEn, store.tier].compactMap { $0 }
                                        .joined(separator: " · ")).font(.caption)
                                }
                            }
                        } header: {
                            Text(tr("Stores", "חנויות"))
                        } footer: {
                            Text(tr("Each store against its own banner's average. First \(stores.count) stores from the server; search filters banners and these stores.",
                                    "כל חנות מול הממוצע של המותג שלה. \(stores.count) החנויות הראשונות מהשרת; החיפוש מסנן מותגים ואת החנויות האלה."))
                        }
                    }
                }
            }
            .ziondataList()
            .searchable(text: $query, prompt: tr("Banner, store or town", "מותג, חנות או יישוב"))
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: assortment.asOf, cached: assortment.isCached) }
        }
        .navigationTitle(tr("Who sells what", "מי מוכר מה"))
        .task { await load() }
    }

    private func load() async {
        await assortment.load {
            try await shop.api.get("api/assortment", query: ["store_limit": "300"], timeout: 180)
        }
    }
}
