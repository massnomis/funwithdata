import SwiftUI
import ZiondataKit

/// Wholesale (Tzrifin) and meat & cheese: the supermarket2 website pages,
/// same API. Wholesale prices carry their survey date and meat prices
/// their collection date, and both screens show that age.

struct WholesaleScreen: View {
    @Environment(Shop.self) private var shop
    @State private var wholesale = Resource<Wholesale>()
    @State private var query = ""

    var body: some View {
        ResourceView(wholesale, retry: { Task { await load() } }) { value in
            List {
                Section {
                    Text(tr("What greengrocers and supermarkets pay at Tzrifin, Israel's main wholesale market, and how far the shelf sits above it.",
                            "מה ירקנים וסופרמרקטים משלמים בצריפין, השוק הסיטונאי המרכזי, וכמה המדף מעליו."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                    if value.ready {
                        Text(PriceAge.text(iso: value.surveyDate))
                            .font(.caption)
                            .foregroundStyle(PriceAge.day(value.surveyDate).map {
                                Date().timeIntervalSince($0) > 72 * 3600 ? Theme.amber : Theme.ink2
                            } ?? Theme.amber)
                    }
                }
                if !value.ready {
                    Text(value.message ?? tr("The first wholesale survey is still downloading. Try again shortly.",
                                             "הסקר הסיטונאי הראשון עדיין יורד. נסו שוב בקרוב."))
                        .foregroundStyle(Theme.amber)
                } else {
                    Section {
                        HStack {
                            StatTile(value.surveyDate ?? "–", tr("latest survey, Tzrifin", "הסקר האחרון, צריפין"))
                            StatTile("\(value.items ?? 0)", tr("items priced", "פריטים עם מחיר"))
                            StatTile("\(value.up ?? 0) ▲ · \(value.down ?? 0) ▼",
                                     tr("up · down since last survey", "עלו · ירדו מהסקר הקודם"))
                        }
                        .listRowInsets(EdgeInsets())
                    }
                    if let index = value.index, !index.isEmpty {
                        Section {
                            PriceLine(points: index.compactMap { point in
                                guard let date = PriceAge.day(point.date), let level = point.index else { return nil }
                                return DatedPrice(date: date, price: level, series: tr("Index", "מדד"))
                            }, money: false)
                        } header: {
                            Text(tr("Index", "מדד"))
                        } footer: {
                            Text(tr("Average of all items against their long-run average. 100 is the average.",
                                    "ממוצע כל הפריטים מול הממוצע ארוך הטווח שלהם. 100 הוא הממוצע."))
                        }
                    }
                    if let up = value.moversUp, let down = value.moversDown, !up.isEmpty || !down.isEmpty {
                        Section(tr("Biggest movers since the last survey", "התנועות הגדולות מהסקר הקודם")) {
                            ForEach(up) { moverRow($0) }
                            ForEach(down) { moverRow($0) }
                        }
                    }
                    if let markup = value.markup, !markup.isEmpty {
                        Section {
                            ForEach(markup) { row in
                                LabeledContent {
                                    Text(pctText(row.markup)).monospacedDigit().foregroundStyle(Theme.red)
                                } label: {
                                    Text(row.item ?? row.key)
                                    Text(tr("wholesale \(Format.shekels(row.wholesale))\(basisText(row.basis)) · shelf \(Format.shekels(row.shelf)) · \(row.stores ?? 0) stores",
                                            "סיטונאי \(Format.shekels(row.wholesale))\(basisText(row.basis)) · מדף \(Format.shekels(row.shelf)) · \(row.stores ?? 0) חנויות"))
                                        .font(.caption)
                                }
                            }
                        } header: {
                            Text(tr("Shelf markup", "מרווח המדף"))
                        } footer: {
                            Text(tr("Median supermarket price over the wholesale price, for items sold both ways.",
                                    "מחיר החציון בסופרמרקט מעל המחיר הסיטונאי, לפריטים שנמכרים בשתי הדרכים."))
                        }
                    }
                    Section(tr("All items", "כל הפריטים")) {
                        ForEach((value.latest ?? []).filter {
                            query.isEmpty
                                || "\($0.item ?? "") \($0.name ?? "") \($0.variety ?? "")"
                                    .localizedCaseInsensitiveContains(query)
                        }) { item in
                            NavigationLink {
                                WholesaleItemScreen(item: item)
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack {
                                        Text(item.item ?? item.name ?? "")
                                        Spacer()
                                        Text(Format.shekels(item.price) + basisText(item.basis))
                                            .font(.headline).monospacedDigit()
                                    }
                                    Text([[item.variety, item.grade].compactMap { $0 }.filter { !$0.isEmpty }
                                            .joined(separator: " · "),
                                          item.change.map { tr("\(pctText($0)) since last survey", "\(pctText($0)) מהסקר הקודם") },
                                          item.vsYear.map { tr("\(pctText($0)) vs last year", "\(pctText($0)) מול שנה שעברה") }]
                                        .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .searchable(text: $query, prompt: tr("Item or variety", "פריט או זן"))
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: wholesale.asOf, cached: wholesale.isCached) }
        }
        .navigationTitle(tr("Wholesale", "סיטונאי"))
        .task { await load() }
    }

    private func moverRow(_ item: Wholesale.Item) -> some View {
        HStack {
            Text([item.item, item.variety].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                .lineLimit(1)
            Spacer()
            Text(pctText(item.change)).monospacedDigit()
                .foregroundStyle((item.change ?? 0) > 0 ? Theme.red : Theme.green)
        }
    }

    private func load() async {
        await wholesale.load { try await shop.api.get("api/wholesale", timeout: 120) }
    }
}

struct WholesaleItemScreen: View {
    @Environment(Shop.self) private var shop
    let item: Wholesale.Item
    @State private var history = Resource<WholesaleHistory>()

    var body: some View {
        List {
            Section {
                HStack {
                    StatTile(Format.shekels(item.price) + basisText(item.basis), tr("latest survey", "הסקר האחרון"))
                    StatTile(pctText(item.change), tr("since last survey", "מהסקר הקודם"),
                             tint: (item.change ?? 0) > 0 ? Theme.red : Theme.green)
                    StatTile(pctText(item.vsYear), tr("vs last year", "מול שנה שעברה"))
                }
                .listRowInsets(EdgeInsets())
                if let name = item.name, !name.isEmpty {
                    Text(name).font(.caption).foregroundStyle(Theme.ink2)
                }
            }
            Section(tr("Monthly wholesale price, Tzrifin", "מחיר סיטונאי חודשי, צריפין")) {
                if let error = history.error {
                    Text(error).foregroundStyle(Theme.amber)
                } else if let value = history.value {
                    PriceLine(points: value.points.compactMap { point in
                        guard let date = PriceAge.day(point.date),
                              let price = point.priceA ?? point.priceM else { return nil }
                        return DatedPrice(date: date, price: price, series: item.item ?? "")
                    })
                } else {
                    ProgressView()
                }
            }
        }
        .ziondataList()
        .navigationTitle([item.item, item.variety].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
        .navigationBarTitleDisplayMode(.inline)
        .task {
            await history.load {
                try await shop.api.get("api/wholesale/\(item.productId)/history",
                                       query: ["period": "monthly"], timeout: 120)
            }
        }
    }
}

struct MeatScreen: View {
    @Environment(Shop.self) private var shop
    @State private var aisle = Launch.value("aisle") ?? "beef"
    @State private var meat = Resource<Meat>()
    @State private var query = ""

    var body: some View {
        List {
            Section {
                Picker(tr("Aisle", "מחלקה"), selection: $aisle) {
                    ForEach(meat.value?.aisles ?? [Meat.Aisle(key: "beef", label: "Beef"),
                                                    Meat.Aisle(key: "cheese", label: "Cheese")]) { option in
                        Text(option.label).tag(option.key)
                    }
                }
                .pickerStyle(.segmented)
                Text(tr("Priced per kilo at every banner. 100 is the national typical price per kilo; 95 means 5% cheaper on average. Includes Eilat, which is VAT-free (about 15% lower).",
                        "מחיר לקילו בכל מותג. 100 הוא המחיר הטיפוסי הארצי לקילו; 95 פירושו 5% זול יותר בממוצע. כולל אילת, שבה אין מע״מ (כ־15% פחות)."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                if meat.isLoading, meat.value == nil {
                    HStack {
                        ProgressView()
                        Text(tr("Collecting prices per kilo. A first load can take several minutes.",
                                "אוספים מחירים לקילו. טעינה ראשונה יכולה לקחת כמה דקות."))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
                if let error = meat.error, meat.value == nil {
                    Text(error).foregroundStyle(Theme.amber)
                    Button(tr("Try again", "לנסות שוב")) { Task { await load() } }
                }
            }
            if let value = meat.value {
                Section {
                    Text(PriceAge.text(iso: value.pricesAsOf ?? value.generatedAt))
                        .font(.caption)
                        .foregroundStyle(Format.date(value.pricesAsOf ?? value.generatedAt).map {
                            Date().timeIntervalSince($0) > 24 * 3600 ? Theme.amber : Theme.ink2
                        } ?? Theme.amber)
                    if let missing = value.notCollected, !missing.isEmpty {
                        Text(tr("Not collected yet: \(missing.joined(separator: ", ")). This page covers only the searches already collected.",
                                "טרם נאסף: \(missing.joined(separator: ", ")). העמוד מכסה רק חיפושים שכבר נאספו."))
                            .font(.caption).foregroundStyle(Theme.amber)
                    } else if value.partial == true {
                        Text(tr("Some products could not be priced, so this comparison is incomplete.",
                                "חלק מהמוצרים לא תומחרו, אז ההשוואה הזו חלקית."))
                            .font(.caption).foregroundStyle(Theme.amber)
                    } else if value.refreshing == true {
                        Text(tr("Newer prices are being collected.", "מחירים חדשים יותר נאספים."))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
                if value.banners.isEmpty {
                    Text(tr("No banner carries at least \(value.minProducts ?? 0) of these products right now. Try again later.",
                            "אין כרגע מותג שמוכר לפחות \(value.minProducts ?? 0) מהמוצרים האלה. נסו שוב מאוחר יותר."))
                        .foregroundStyle(Theme.amber)
                } else {
                    Section {
                        HStack {
                            StatTile("\(value.productsCount)", tr("products compared", "מוצרים בהשוואה"))
                            StatTile("\(value.banners.count)", tr("banners ranked", "מותגים בדירוג"))
                            if let best = value.banners.first, let index = best.index {
                                StatTile(String(format: "%.1f", index),
                                         tr("cheapest: \(best.banner)", "הזול ביותר: \(best.banner)"),
                                         tint: Theme.green)
                            }
                        }
                        .listRowInsets(EdgeInsets())
                    }
                    Section {
                        ForEach(value.banners) { banner in
                            LabeledContent {
                                Text(banner.index.map { String(format: "%.1f", $0) } ?? "–")
                                    .font(.headline).monospacedDigit()
                                    .foregroundStyle((banner.vsTypical ?? 0) < 0 ? Theme.green : Theme.red)
                            } label: {
                                Text(banner.banner)
                                Text(tr("\(pctText(banner.vsTypical)) vs typical · \(banner.products ?? 0) products · \(banner.stores ?? 0) stores",
                                        "\(pctText(banner.vsTypical)) מול טיפוסי · \(banner.products ?? 0) מוצרים · \(banner.stores ?? 0) חנויות"))
                                    .font(.caption)
                            }
                        }
                    } header: {
                        Text(tr("Index by banner", "מדד לפי מותג"))
                    } footer: {
                        Text(tr("Each banner is compared only on the products it sells, so check the product count.",
                                "כל מותג מושווה רק על המוצרים שהוא מוכר, אז בדקו את מספר המוצרים."))
                    }
                    Section(tr("Products", "מוצרים")) {
                        ForEach(value.products.filter {
                            query.isEmpty || $0.product.localizedCaseInsensitiveContains(query)
                        }) { product in
                            VStack(alignment: .leading, spacing: 2) {
                                HStack {
                                    Text(product.product)
                                    Spacer()
                                    Text(Format.shekels(product.typicalKg) + tr("/kg", "/ק״ג"))
                                        .font(.headline).monospacedDigit()
                                }
                                Text(tr("cheapest \(Format.shekels(product.cheapestKg))/kg at \(product.cheapestBanner ?? ""), \(product.cheapestStore ?? "") · \(product.stores ?? 0) stores",
                                        "הכי זול \(Format.shekels(product.cheapestKg))/ק״ג ב־\(product.cheapestBanner ?? ""), \(product.cheapestStore ?? "") · \(product.stores ?? 0) חנויות"))
                                    .font(.caption).foregroundStyle(Theme.ink2).lineLimit(2)
                            }
                        }
                    }
                    if !value.towns.isEmpty {
                        Section {
                            townMap(value.towns)
                            ForEach(Array(value.towns.prefix(40))) { town in
                                LabeledContent(town.cityEn ?? "–",
                                               value: tr("\(pctText(town.vs)) · \(town.stores ?? 0) stores",
                                                         "\(pctText(town.vs)) · \(town.stores ?? 0) חנויות"))
                            }
                        } header: {
                            Text(tr("Price by town", "מחיר לפי יישוב"))
                        } footer: {
                            Text(tr("Each town's average gap to the national typical price per kilo. Green cheaper, red dearer.",
                                    "הפער הממוצע של כל יישוב מהמחיר הטיפוסי הארצי לקילו. ירוק זול יותר, אדום יקר יותר."))
                        }
                    }
                }
            }
        }
        .ziondataList()
        .searchable(text: $query, prompt: tr("Product", "מוצר"))
        .refreshable { await load() }
        .safeAreaInset(edge: .bottom) { AsOfBar(asOf: meat.asOf, cached: meat.isCached) }
        .navigationTitle(tr("Meat & cheese", "בשר וגבינה"))
        .task(id: aisle) { await load() }
    }

    private func townMap(_ towns: [Meat.Town]) -> some View {
        ZiondataMap(items: towns.compactMap { town in
            guard let lat = town.lat, let lon = town.lon else { return nil }
            let vs = town.vs ?? 0
            return MapItem(id: town.id, lat: lat, lon: lon, title: town.cityEn ?? "",
                           subtitle: tr("\(pctText(vs)) vs typical", "\(pctText(vs)) מול טיפוסי"),
                           color: vs < -2 ? 0x4CCB7A : vs > 2 ? 0xE5484D : 0x8A8A8A,
                           clusters: true)
        })
        .frame(height: 260)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .listRowInsets(EdgeInsets(top: 8, leading: 16, bottom: 8, trailing: 16))
    }

    private func load() async {
        await meat.load { try await shop.api.get("api/meat", query: ["aisle": aisle], timeout: 240) }
    }
}
