import SwiftUI
import ZiondataKit

/// Overview home, as the OG site opens: what groceries cost today, the
/// cheapest chain, common products one tap away, today's bargains, and
/// where the stores are. Every number is the same API the other tabs use.
struct OverviewScreen: View {
    @Environment(Shop.self) private var shop
    @State private var overview = Resource<Overview>()
    @State private var index = Resource<StaplesIndex>()
    @State private var deals = Resource<Deals>()
    @State private var query = ""

    /// The OG site's common-product pills (config.SEARCH_SUGGESTIONS).
    static let pills: [(term: String, label: String)] = [
        ("קוטג'", "Cottage cheese"), ("במבה", "Bamba"), ("חומוס", "Hummus"),
        ("נוטלה", "Nutella"), ("קפה עלית", "Elite coffee"), ("חיתולים", "Diapers"),
        ("שוקולד פרה", "Para chocolate"), ("מים מינרליים", "Mineral water"),
    ]

    /// Cheapest chain first, as the index answer ranks them; runners-up
    /// are the next rows. Pure so the pick is unit-testable.
    static func cheapestChains(_ rows: [StaplesIndex.Row]) -> [StaplesIndex.Row] {
        rows.filter { $0.index != nil }.sorted { ($0.index ?? .infinity) < ($1.index ?? .infinity) }
    }

    var body: some View {
        @Bindable var shop = shop
        NavigationStack(path: $shop.overviewPath) {
            List {
                Section {
                    Text(tr("What do groceries cost today?", "כמה עולים מצרכים היום?"))
                        .font(.title2.weight(.bold))
                    Text(tr("Shelf prices from the chains' own files, before club and coupon discounts. Feeds silent for over 7 days are left out of comparisons.",
                            "מחירי מדף מקבצי הרשתות עצמן, לפני הנחות מועדון וקופונים. קבצים שלא התעדכנו מעל 7 ימים אינם נכללים בהשוואות."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                    if let value = overview.value {
                        HStack {
                            StatTile(Format.number(value.stores), tr("stores", "חנויות"))
                            StatTile(Format.number(value.towns), tr("towns", "יישובים"))
                            StatTile("\(value.liveChains)/\(value.chains)", tr("chains reporting", "רשתות מדווחות"))
                        }
                        .listRowInsets(EdgeInsets())
                        if value.staleFeeds > 0 {
                            Text(tr("\(value.staleFeeds) feeds are behind and left out until they publish again.",
                                    "\(value.staleFeeds) קבצים מתעכבים ואינם נכללים עד שיתפרסמו שוב."))
                                .font(.caption).foregroundStyle(Theme.amber)
                        }
                    } else if let error = overview.error {
                        Text(error).foregroundStyle(Theme.amber)
                    }
                }
                Section(tr("Find a product", "חיפוש מוצר")) {
                    HStack {
                        TextField(tr("Product name or barcode", "שם מוצר או ברקוד"), text: $query)
                            .onSubmit { if !query.isEmpty { shop.search(query) } }
                        Button(tr("Compare", "השוואה")) { shop.search(query) }
                            .disabled(query.trimmingCharacters(in: .whitespaces).count < 2)
                    }
                    ForEach(Self.pills, id: \.term) { pill in
                        Button { shop.search(pill.term) } label: {
                            Text(AppLanguage.isHebrew ? pill.term : "\(pill.label) · \(pill.term)")
                        }
                    }
                }
                if let rows = index.value?.rows, let cheapest = Self.cheapestChains(rows).first {
                    Section(tr("Cheapest chain for everyday staples", "הרשת הזולה למצרכי יסוד")) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(cheapest.banner).font(.headline)
                                Spacer()
                                if let vs = cheapest.vsTypical {
                                    Text(tr("\(String(format: "%.0f", abs(vs)))% \(vs < 0 ? "below" : "above") typical",
                                            "\(String(format: "%.0f", abs(vs)))% \(vs < 0 ? "מתחת" : "מעל") לטיפוסי"))
                                        .font(.headline).foregroundStyle(vs < 0 ? Theme.green : Theme.red)
                                }
                            }
                            Text(tr("16 staples, chains with 5+ stores. 100 is the national typical price.",
                                    "16 מצרכי יסוד, רשתות עם 5+ חנויות. 100 הוא המחיר הטיפוסי הארצי."))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                        ForEach(Self.cheapestChains(rows).dropFirst().prefix(4)) { row in
                            LabeledContent(row.banner, value: row.index.map { String(format: "%.1f", $0) } ?? "—")
                        }
                    }
                } else if let error = index.error {
                    Section { Text(error).foregroundStyle(Theme.amber) }
                }
                if let value = deals.value, !value.deals.isEmpty {
                    Section(tr("Today's biggest bargains", "המבצעים הגדולים של היום")) {
                        ForEach(value.deals.prefix(4)) { deal in
                            NavigationLink {
                                if let code = deal.barcode?.text { ProductScreen(barcode: code) }
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(AppLanguage.isHebrew ? deal.name : (deal.nameEn?.isEmpty == false ? deal.nameEn! : deal.name))
                                        .lineLimit(2)
                                    HStack {
                                        Text(Format.shekels(deal.price)).font(.headline).foregroundStyle(Theme.green)
                                        Text(Format.shekels(deal.typical)).strikethrough().font(.caption).foregroundStyle(Theme.ink2)
                                        Spacer()
                                        Text("−\(Int(deal.off.rounded()))%").font(.headline).foregroundStyle(Theme.amber)
                                    }
                                    Text([deal.banner, deal.cityEn].compactMap { $0 }.joined(separator: " · "))
                                        .font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                                }
                            }
                            .disabled(deal.barcode == nil)
                        }
                        Button(tr("All deals", "כל המבצעים")) { shop.screen = .deals }
                    }
                }
                Section(tr("Where the stores are", "איפה החנויות")) {
                    NavigationLink(value: "stores") {
                        Label(tr("Stores map: towns and neighbourhoods shaded by store count",
                                 "מפת חנויות: יישובים ושכונות צבועים לפי מספר החנויות"),
                              systemImage: "map")
                    }
                    Button { shop.screen = .basket } label: {
                        Label(shop.basket.items.isEmpty
                                ? tr("Price a basket", "תמחור סל")
                                : tr("Your basket (\(shop.basket.items.count))", "הסל שלך (\(shop.basket.items.count))"),
                              systemImage: "basket")
                    }
                }
            }
            .ziondataList()
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: overview.asOf, cached: overview.isCached) }
            .navigationTitle(tr("Overview", "סקירה"))
            .navigationDestination(for: String.self) { screen in
                if screen == "stores" { StoresScreen() }
            }
        }
        .task { await load() }
    }

    private func load() async {
        await overview.load { try await shop.api.get("api/overview") }
        await index.load { try await shop.api.get("api/index", query: ["min_stores": "5"], timeout: 120) }
        await deals.load { try await shop.api.get("api/deals", query: ["min_off": "35", "limit": "4"]) }
    }
}
