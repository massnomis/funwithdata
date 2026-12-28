import Charts
import SwiftUI
import ZiondataKit

/// In season and exotic fruit: the supermarket2 website pages, same API.
/// The server sends no collection date for produce, so these screens say
/// so plainly; the bar at the bottom is only when the answer was fetched.

/// How old a dated price is, in the website's words. An unknown date is
/// said out loud: silence would read as fresh.
enum PriceAge {
    /// When a search's product list was collected, in words that never
    /// claim the list time is a price time.
    static func listText(iso: String?, now: Date = Date()) -> String {
        guard let at = Format.date(iso) ?? day(iso) else {
            return tr("We don't know when this product list was collected. Open a product to see its prices and when they were collected.",
                      "לא ידוע מתי רשימת המוצרים הזו נאספה. פתחו מוצר כדי לראות את המחירים שלו ומתי הם נאספו.")
        }
        let hours = max(0, now.timeIntervalSince(at) / 3600)
        let ago: String
        if hours < 1 {
            ago = tr("under an hour ago", "לפני פחות משעה")
        } else if hours < 48 {
            let rounded = Int(hours.rounded())
            ago = tr("\(rounded) hour\(rounded == 1 ? "" : "s") ago", "לפני \(rounded) שעות")
        } else {
            ago = tr("\(Int((hours / 24).rounded())) days ago",
                     "לפני \(Int((hours / 24).rounded())) ימים")
        }
        let formatter = DateFormatter()
        formatter.locale = AppLanguage.locale
        formatter.timeZone = Format.israel
        formatter.dateStyle = .medium
        formatter.timeStyle = .short
        return tr("Product list collected \(formatter.string(from: at)) (\(ago)). Open a product to see its prices and when they were collected.",
                  "רשימת המוצרים נאספה \(formatter.string(from: at)) (\(ago)). פתחו מוצר כדי לראות את המחירים שלו ומתי הם נאספו.")
    }

    static func text(iso: String?, now: Date = Date()) -> String {
        guard let at = Format.date(iso) ?? day(iso) else {
            return tr("We don't know when these prices were collected.",
                      "לא ידוע מתי המחירים האלה נאספו.")
        }
        let hours = max(0, now.timeIntervalSince(at) / 3600)
        let ago: String
        if hours < 1 {
            ago = tr("under an hour ago", "לפני פחות משעה")
        } else if hours < 48 {
            let rounded = Int(hours.rounded())
            ago = tr("\(rounded) hour\(rounded == 1 ? "" : "s") ago", "לפני \(rounded) שעות")
        } else {
            ago = tr("\(Int((hours / 24).rounded())) days ago",
                     "לפני \(Int((hours / 24).rounded())) ימים")
        }
        let stale: String
        if hours > 72 {
            stale = tr(" These prices are over three days old and may have changed.",
                       " המחירים האלה בני יותר משלושה ימים וייתכן שהשתנו.")
        } else if hours > 24 {
            stale = tr(" These prices are over a day old, so treat them as a guide.",
                       " המחירים האלה בני יותר מיום, אז כדאי להתייחס אליהם כהכוונה.")
        } else {
            stale = ""
        }
        let formatter = DateFormatter()
        formatter.locale = AppLanguage.locale
        formatter.timeZone = Format.israel
        formatter.dateStyle = .medium
        formatter.timeStyle = iso?.contains("T") == true && !(iso?.hasSuffix("T00:00:00") ?? false) ? .short : .none
        return tr("Prices as of \(formatter.string(from: at)) (\(ago)).",
                  "מחירים נכון ל־\(formatter.string(from: at)) (\(ago)).") + stale
    }

    /// "2026-12-24" or "2026-12-24T00:00:00", as a day in Israel.
    static func day(_ text: String?) -> Date? {
        guard let text, text.count >= 10 else { return nil }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = Format.israel
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.date(from: String(text.prefix(10)))
    }
}

func pctText(_ value: Double?) -> String {
    guard let value, value.isFinite else { return "–" }
    return String(format: "%+.1f%%", value)
}

func basisText(_ basis: String?) -> String {
    switch basis {
    case "kg": return tr("/kg", "/ק״ג")
    case "unit": return tr(" each", " ליחידה")
    case let other? where !other.isEmpty: return "/\(other)"
    default: return ""
    }
}

struct DatedPrice: Identifiable {
    let date: Date
    let price: Double
    let series: String
    var id: String { "\(series)|\(date.timeIntervalSince1970)|\(price)" }
}

/// One or more price lines over time, as on the website.
struct PriceLine: View {
    let points: [DatedPrice]
    var money: Bool = true

    var body: some View {
        if points.count < 2 {
            Text(tr("Not enough history to draw a line yet.", "אין עדיין מספיק היסטוריה כדי לצייר קו."))
                .font(.caption).foregroundStyle(Theme.ink2)
        } else {
            Chart(points) { point in
                LineMark(x: .value(tr("Date", "תאריך"), point.date),
                         y: .value(tr("Price", "מחיר"), point.price))
                .foregroundStyle(by: .value(tr("Series", "סדרה"), point.series))
                .interpolationMethod(.stepEnd)
            }
            .chartLegend(points.contains { $0.series != points.first?.series } ? .visible : .hidden)
            .chartYAxis {
                AxisMarks { value in
                    AxisGridLine()
                    AxisValueLabel {
                        if let number = value.as(Double.self) {
                            Text(money ? Format.shekels(number) : String(format: "%.0f", number))
                        }
                    }
                }
            }
            .frame(height: 190)
            .accessibilityLabel(tr("Price over time", "מחיר לאורך זמן"))
        }
    }
}

/// Stores on the map, green cheap to red dear, as on the website.
struct PriceMap: View {
    let rows: [StorePricePoint]

    var body: some View {
        let priced = rows.compactMap { row -> (StorePricePoint, Double, Double, Double)? in
            guard let lat = row.mapLat, let lon = row.mapLon, let price = row.price else { return nil }
            return (row, lat, lon, price)
        }
        if !priced.isEmpty {
            let prices = priced.map(\.3)
            let low = prices.min() ?? 0
            let span = (prices.max() ?? low) - low
            VStack(alignment: .leading, spacing: 4) {
                ZiondataMap(items: priced.map { row, lat, lon, price in
                    let share = span > 0 ? (price - low) / span : 0
                    return MapItem(id: row.storeId, lat: lat, lon: lon,
                                   title: "\(row.banner ?? "") · \(row.storeName ?? "")",
                                   subtitle: Format.shekels(price),
                                   color: share < 0.34 ? 0x4CCB7A : share < 0.67 ? 0x8A8A8A : 0xE5484D,
                                   clusters: true)
                })
                .frame(height: 260)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                Text(tr("Green \(Format.shekels(low)), red \(Format.shekels(prices.max())).",
                        "ירוק \(Format.shekels(low)), אדום \(Format.shekels(prices.max()))."))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            .listRowInsets(EdgeInsets(top: 8, leading: 16, bottom: 8, trailing: 16))
        }
    }
}

struct ProduceRow: View {
    let item: ProduceItem

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(AppLanguage.isHebrew ? (item.he ?? item.item) : item.title)
                if item.inSeason == true, item.yearRound != true {
                    Text(tr("in season", "בעונה")).font(.caption2.weight(.bold))
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Theme.green.opacity(0.25), in: Capsule())
                }
                Spacer()
                if item.priced == false {
                    Text("–").foregroundStyle(Theme.ink2)
                } else {
                    Text(Format.shekels(item.typical) + basisText(item.basis))
                        .font(.headline).monospacedDigit()
                }
            }
            Text([item.cheapestBrand.map { tr("cheapest at \($0)", "הכי זול ב־\($0)") },
                  item.cheapestBrandPrice.map { Format.shekels($0) },
                  item.stores.map { tr("\($0) stores", "\($0) חנויות") },
                  item.yearRound == true ? tr("all year", "כל השנה")
                      : item.months.map { $0.names.joined(separator: " ") }]
                .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                .font(.caption).foregroundStyle(Theme.ink2).lineLimit(2)
        }
        .accessibilityElement(children: .combine)
    }
}

struct SeasonScreen: View {
    @Environment(Shop.self) private var shop
    @State private var kind = Launch.value("kind") ?? "fruit"
    @State private var season = Resource<Season>()

    var body: some View {
        ResourceView(season, retry: { Task { await load() } }) { value in
            List {
                Section {
                    Picker(tr("Show", "להציג"), selection: $kind) {
                        Text(tr("Fruit", "פירות")).tag("fruit")
                        Text(tr("Vegetables", "ירקות")).tag("veg")
                        Text(tr("Both", "שניהם")).tag("both")
                    }
                    .pickerStyle(.segmented)
                    Text(tr("What's cheap in the produce aisle right now. Typical price is the median across stores.",
                            "מה זול עכשיו במחלקת הירקות והפירות. המחיר הטיפוסי הוא החציון בין החנויות."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                    Text(PriceAge.text(iso: nil)).font(.caption).foregroundStyle(Theme.amber)
                }
                if !value.ready {
                    Text(value.message ?? tr("Produce prices are still being built. Try again shortly.",
                                             "מחירי התוצרת עדיין נבנים. נסו שוב בקרוב."))
                        .foregroundStyle(Theme.amber)
                } else {
                    Section {
                        HStack {
                            if let cheapest = value.cheapestKg {
                                StatTile(Format.shekels(cheapest.typical) + "/kg",
                                         tr("cheapest per kg this \(value.month ?? ""): \(cheapest.item)",
                                            "הכי זול לק״ג החודש: \(cheapest.item)"),
                                         tint: Theme.green)
                            }
                            StatTile("\(value.fallingCount ?? 0)",
                                     tr("falling sharply", "יורדים בחדות"))
                            StatTile("\(value.items?.count ?? 0)", tr("items listed", "פריטים ברשימה"))
                        }
                        .listRowInsets(EdgeInsets())
                        if let drop = value.biggestDrop, let cuts = drop.cuts21d {
                            LabeledContent(tr("Most price cuts, last 3 weeks", "הכי הרבה הוזלות, 3 שבועות"),
                                           value: "\(drop.emoji ?? "") \(drop.item) · \(cuts)")
                        }
                    }
                    Section(tr("Items", "פריטים")) {
                        ForEach(value.items ?? []) { item in
                            NavigationLink { SeasonItemScreen(key: item.key, title: item.title) } label: {
                                ProduceRow(item: item)
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: season.asOf, cached: season.isCached) }
        }
        .navigationTitle(tr("In season", "בעונה"))
        .task(id: kind) { await load() }
    }

    private func load() async {
        await season.load { try await shop.api.get("api/season", query: ["kind": kind], timeout: 120) }
    }
}

struct SeasonItemScreen: View {
    @Environment(Shop.self) private var shop
    let key: String
    let title: String
    @State private var detail = Resource<SeasonDetail>()

    var body: some View {
        ResourceView(detail, retry: { Task { await load() } }) { value in
            List {
                Section {
                    HStack {
                        StatTile(Format.shekels(value.item.min), tr("cheapest store", "החנות הזולה"), tint: Theme.green)
                        StatTile(Format.shekels(value.item.typical) + basisText(value.item.basis),
                                 tr("typical", "טיפוסי"))
                        StatTile("\(value.item.stores ?? 0)", tr("stores", "חנויות"))
                    }
                    .listRowInsets(EdgeInsets())
                    if let brand = value.item.cheapestBrand {
                        LabeledContent(tr("Cheapest brand", "המותג הזול"),
                                       value: "\(brand) · \(Format.shekels(value.item.cheapestBrandPrice))")
                    }
                    Text(PriceAge.text(iso: nil)).font(.caption).foregroundStyle(Theme.amber)
                }
                Section(tr("Typical price history", "היסטוריית המחיר הטיפוסי")) {
                    PriceLine(points: value.history.compactMap { point in
                        guard let date = PriceAge.day(point.date), let price = point.typical else { return nil }
                        return DatedPrice(date: date, price: price, series: value.item.item)
                    })
                }
                if !value.map.isEmpty {
                    Section(tr("Stores by price", "חנויות לפי מחיר")) { PriceMap(rows: value.map) }
                }
                Section(tr("By brand", "לפי מותג")) {
                    ForEach(value.brands) { brand in
                        LabeledContent {
                            Text("\(Format.shekels(brand.price)) · \(pctText(brand.vsTypical))")
                                .monospacedDigit()
                                .foregroundStyle((brand.vsTypical ?? 0) < 0 ? Theme.green : Theme.red)
                        } label: {
                            Text(brand.brand)
                            Text(tr("\(brand.stores ?? 0) stores", "\(brand.stores ?? 0) חנויות")).font(.caption)
                        }
                    }
                }
                if !value.varieties.isEmpty {
                    Section(tr("Varieties", "זנים")) {
                        ForEach(Array(value.varieties.enumerated()), id: \.offset) { _, variety in
                            LabeledContent {
                                Text(Format.shekels(variety.price) + basisText(variety.basis)).monospacedDigit()
                            } label: {
                                Text(variety.name)
                                Text([variety.brand, variety.stores.map { tr("\($0) stores", "\($0) חנויות") }]
                                    .compactMap { $0 }.joined(separator: " · ")).font(.caption)
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: detail.asOf, cached: detail.isCached) }
        }
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
    }

    private func load() async {
        await detail.load { try await shop.api.get("api/season/\(key)", timeout: 120) }
    }
}

struct ExoticScreen: View {
    @Environment(Shop.self) private var shop
    @State private var exotic = Resource<Exotic>()

    var body: some View {
        ResourceView(exotic, retry: { Task { await load() } }) { value in
            List {
                Section {
                    Text(tr("Dragon fruit, mango, passion fruit, lychee and the rest: prices, the wholesale market price and the markup, and who carries what.",
                            "פיטאיה, מנגו, פסיפלורה, ליצ'י ועוד: מחירים, מחיר השוק הסיטונאי והמרווח, ומי מוכר מה."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                    Text(PriceAge.text(iso: nil)).font(.caption).foregroundStyle(Theme.amber)
                }
                if !value.ready {
                    Text(value.message ?? tr("Fruit prices are still being collected. Check back soon.",
                                             "מחירי הפירות עדיין נאספים. חזרו בקרוב."))
                        .foregroundStyle(Theme.amber)
                } else {
                    Section {
                        HStack {
                            StatTile("\(value.fruitsPriced ?? 0) / \(value.fruitsTotal ?? 0)",
                                     tr("fruits priced", "פירות עם מחיר"))
                            StatTile(Format.number(value.storesSelling), tr("stores selling any", "חנויות שמוכרות"))
                            if let top = value.markups?.first {
                                StatTile(pctText(top.markup), tr("biggest markup: \(top.key)", "המרווח הגדול: \(top.key)"),
                                         tint: Theme.red)
                            }
                        }
                        .listRowInsets(EdgeInsets())
                        if let missing = value.notPriced, !missing.isEmpty {
                            Text(tr("Not in today's files: \(missing.map(\.item).joined(separator: ", ")).",
                                    "לא בקבצים של היום: \(missing.map(\.item).joined(separator: ", "))."))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                    Section(tr("Prices", "מחירים")) {
                        ForEach(value.lineup ?? []) { fruit in
                            NavigationLink { ExoticItemScreen(key: fruit.key, title: fruit.title) } label: {
                                ProduceRow(item: fruit)
                            }
                            .disabled(fruit.priced == false)
                        }
                    }
                    if let markups = value.markups, !markups.isEmpty {
                        Section {
                            ForEach(markups) { markup in
                                LabeledContent {
                                    Text(pctText(markup.markup)).monospacedDigit().foregroundStyle(Theme.red)
                                } label: {
                                    Text(markup.key)
                                    Text(tr("wholesale \(Format.shekels(markup.wholesale))\(basisText(markup.basis)) · shelf \(Format.shekels(markup.shelf))",
                                            "סיטונאי \(Format.shekels(markup.wholesale))\(basisText(markup.basis)) · מדף \(Format.shekels(markup.shelf))"))
                                        .font(.caption)
                                }
                            }
                        } header: {
                            Text(tr("Market to shelf", "מהשוק למדף"))
                        } footer: {
                            Text(tr("Tzrifin wholesale price against the typical shelf price.",
                                    "מחיר סיטונאי בצריפין מול מחיר המדף הטיפוסי."))
                        }
                    }
                    if let chains = value.chains, !chains.isEmpty {
                        Section {
                            ForEach(chains) { chain in
                                LabeledContent(chain.brand,
                                               value: tr("\(chain.fruits ?? 0) of \(chain.of ?? 0) · \(pctText((chain.avgShare ?? 0) > 1 ? chain.avgShare : (chain.avgShare ?? 0) * 100))",
                                                         "\(chain.fruits ?? 0) מתוך \(chain.of ?? 0) · \(pctText((chain.avgShare ?? 0) > 1 ? chain.avgShare : (chain.avgShare ?? 0) * 100))"))
                            }
                        } header: {
                            Text(tr("Who carries what", "מי מוכר מה"))
                        } footer: {
                            Text(tr("Share of exotic fruits each chain sells fresh.",
                                    "חלק הפירות האקזוטיים שכל רשת מוכרת טריים."))
                        }
                    }
                }
            }
            .ziondataList()
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: exotic.asOf, cached: exotic.isCached) }
        }
        .navigationTitle(tr("Exotic fruit", "פירות אקזוטיים"))
        .task { await load() }
    }

    private func load() async {
        await exotic.load { try await shop.api.get("api/exotic", timeout: 120) }
    }
}

struct ExoticItemScreen: View {
    @Environment(Shop.self) private var shop
    let key: String
    let title: String
    @State private var detail = Resource<ExoticDetail>()

    var body: some View {
        ResourceView(detail, retry: { Task { await load() } }) { value in
            List {
                Section { Text(PriceAge.text(iso: nil)).font(.caption).foregroundStyle(Theme.amber) }
                if !value.map.isEmpty {
                    Section(tr("Stores by price", "חנויות לפי מחיר")) { PriceMap(rows: value.map) }
                }
                Section(tr("By chain", "לפי רשת")) {
                    ForEach(value.chains) { chain in
                        LabeledContent {
                            Text(Format.shekels(chain.median)).monospacedDigit()
                        } label: {
                            Text(chain.brand)
                            Text(tr("\(Format.shekels(chain.min))–\(Format.shekels(chain.max)) · \(chain.stores ?? 0) stores",
                                    "\(Format.shekels(chain.min))–\(Format.shekels(chain.max)) · \(chain.stores ?? 0) חנויות"))
                                .font(.caption)
                        }
                    }
                }
                Section(tr("Cheapest stores", "החנויות הזולות")) {
                    ForEach(Array(value.stores.sorted { ($0.price ?? .infinity) < ($1.price ?? .infinity) }.prefix(30))) { store in
                        LabeledContent {
                            Text(Format.shekels(store.price)).monospacedDigit().foregroundStyle(Theme.green)
                        } label: {
                            Text([store.banner, store.storeName].compactMap { $0 }.joined(separator: " · "))
                            if let city = store.cityEn { Text(city).font(.caption) }
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: detail.asOf, cached: detail.isCached) }
        }
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
    }

    private func load() async {
        await detail.load { try await shop.api.get("api/exotic/\(key)", timeout: 120) }
    }
}
