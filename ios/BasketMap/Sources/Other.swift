import SwiftUI
import ZiondataKit

struct DealsScreen: View {
    @Environment(Shop.self) private var shop
    @State private var deals = Resource<Deals>()
    @State private var minOff = 30  // the OG site's default

    var body: some View {
        NavigationStack {
            ResourceView(deals, retry: { Task { await load() } }) { value in
                List {
                    Picker(tr("At least", "לפחות"), selection: $minOff) {
                        ForEach([15, 30, 50, 70], id: \.self) { Text("\($0)%").tag($0) }
                    }
                    .pickerStyle(.segmented)
                    if value.deals.isEmpty {
                        Text(tr("The server has no deals at this level right now.", "אין כרגע בשרת מבצעים ברמה הזו.")).foregroundStyle(Theme.ink2)
                    }
                    ForEach(value.deals) { deal in
                        NavigationLink {
                            if let code = deal.barcode?.text { ProductScreen(barcode: code) }
                        } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(AppLanguage.isHebrew ? deal.name : (deal.nameEn?.isEmpty == false ? deal.nameEn! : deal.name))
                            HStack {
                                Text(Format.shekels(deal.price)).font(.headline).foregroundStyle(Theme.green)
                                Text(Format.shekels(deal.typical)).strikethrough().font(.caption).foregroundStyle(Theme.ink2)
                                Spacer()
                                Text("−\(Int(deal.off.rounded()))%").font(.headline).foregroundStyle(Theme.amber)
                            }
                            Text([deal.banner, deal.storeName, deal.cityEn].compactMap { $0 }.joined(separator: " · "))
                                .font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                        }
                        }
                        .disabled(deal.barcode == nil)
                    }
                }
                .ziondataList()
                .refreshable { await load() }
                .safeAreaInset(edge: .bottom) { AsOfBar(asOf: deals.asOf, cached: deals.isCached) }
            }
            .navigationTitle(tr("Deals", "מבצעים"))
        }
        .task(id: minOff) { await load() }
    }

    private func load() async {
        await deals.load { try await shop.api.get("api/deals", query: ["min_off": "\(minOff)", "limit": "200"]) }
    }
}

struct StoresScreen: View {
    @Environment(Shop.self) private var shop
    @State private var points = Resource<StorePoints>()
    @State private var places = Resource<Places>()
    @State private var focus: MapArea?
    @State private var picking = false
    @State private var cool = CoolMapToggle.initial

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: (points.value?.points ?? []).map {
                MapItem(id: $0.id, lat: $0.lat, lon: $0.lon, title: $0.banner, symbol: "cart.circle.fill", color: 0xE0AB48, clusters: true)
            }, initial: .israel, focus: focus, cool: cool)
            .ignoresSafeArea(edges: .top)
            VStack(spacing: 8) {
                Button { picking = true } label: { Label(tr("Go to a town", "מעבר ליישוב"), systemImage: "mappin.and.ellipse") }
                    .buttonStyle(.borderedProminent)
                AsOfBar(asOf: points.asOf, cached: points.isCached, note: points.value.map { tr("\($0.count) stores", "\($0.count) חנויות") })
                if let error = points.error { Text(error).font(.footnote).foregroundStyle(Theme.amber) }
                if points.isLoading { ProgressView() }
            }
            VStack { Spacer(); HStack { Spacer(); CoolMapToggle(cool: $cool) } }
                .padding()
        }
        .sheet(isPresented: $picking) {
            PlacePicker(places: places.value?.places ?? []) { place in
                picking = false
                if place.bbox.count == 4 {
                    focus = MapArea(lat: (place.bbox[1] + place.bbox[3]) / 2, lon: (place.bbox[0] + place.bbox[2]) / 2,
                                    latSpan: place.bbox[3] - place.bbox[1], lonSpan: place.bbox[2] - place.bbox[0])
                }
            }
        }
        .task {
            await points.load { try await shop.api.get("api/map/stores") }
            await places.load { try await shop.api.get("api/places") }
        }
    }
}

struct PlacePicker: View {
    let places: [Place]
    let pick: (Place) -> Void
    @State private var query = ""

    var body: some View {
        NavigationStack {
            List(places.filter { query.isEmpty || $0.name.localizedCaseInsensitiveContains(query) || ($0.nameHe ?? "").contains(query) }
                .sorted { $0.stores > $1.stores }) { place in
                Button { pick(place) } label: {
                    LabeledContent {
                        Text("\(place.stores)")
                    } label: {
                        Text(AppLanguage.isHebrew ? (place.nameHe ?? place.name) : place.name)
                        if let town = place.townEn, !town.isEmpty { Text(town).font(.caption) }
                    }
                }
            }
            .ziondataList()
            .searchable(text: $query)
            .navigationTitle(tr("Towns", "יישובים"))
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

struct MoreScreen: View {
    @Environment(Shop.self) private var shop
    @State private var overview = Resource<Overview>()
    // Screenshot aid: -screen season opens that page straight away.
    @State private var path: [String] = Launch.value("screen").map { [$0] } ?? []

    var body: some View {
        NavigationStack(path: $path) {
            List {
                if let value = overview.value {
                    Section(tr("The data", "הנתונים")) {
                        LabeledContent(tr("Stores", "חנויות"), value: Format.number(value.stores))
                        LabeledContent(tr("Towns", "יישובים"), value: Format.number(value.towns))
                        LabeledContent(tr("Chains reporting", "רשתות מדווחות"), value: "\(value.liveChains)/\(value.chains)")
                        LabeledContent(tr("Feeds behind", "קבצים מתעכבים"), value: "\(value.staleFeeds)")
                    }
                } else if let error = overview.error {
                    Text(error).foregroundStyle(Theme.amber)
                }
                Section(tr("Prices", "מחירים")) {
                    NavigationLink(tr("In season: fruit and vegetables", "בעונה: פירות וירקות"), value: "season")
                    NavigationLink(tr("Exotic fruit", "פירות אקזוטיים"), value: "exotic")
                    NavigationLink(tr("Meat & cheese per kilo", "בשר וגבינה לקילו"), value: "meat")
                    NavigationLink(tr("Wholesale: Tzrifin market", "סיטונאי: שוק צריפין"), value: "wholesale")
                    NavigationLink(tr("Price history", "היסטוריית מחירים"), value: "history")
                    NavigationLink(tr("Who sells what", "מי מוכר מה"), value: "assortment")
                    NavigationLink(tr("Staples index: cheapest chains", "מדד מצרכי יסוד: הרשתות הזולות"), value: "index")
                    NavigationLink(tr("Chains", "רשתות"), value: "chains")
                }
                Section(tr("Shops", "חנויות")) {
                    NavigationLink(tr("Store directory", "רשימת החנויות"), value: "directory")
                }
                Section(tr("Data", "נתונים")) {
                    NavigationLink(tr("Pipeline: feed freshness", "צנרת: טריות הקבצים"), value: "pipeline")
                }
                Link(tr("Open the website", "פתיחת האתר"), destination: URL(string: "https://supermarket2.ziondata.link")!)
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: overview.asOf, cached: overview.isCached) }
            .navigationTitle(tr("More", "עוד"))
            .navigationDestination(for: String.self) { screen in
                switch screen {
                case "season": SeasonScreen()
                case "exotic": ExoticScreen()
                case "meat": MeatScreen()
                case "wholesale": WholesaleScreen()
                case "history": HistoryScreen()
                case "assortment": AssortmentScreen()
                case "index": StaplesScreen()
                case "chains": ChainsScreen()
                case "directory": DirectoryScreen()
                default: PipelineScreen()
                }
            }
        }
        .task { await overview.load { try await shop.api.get("api/overview") } }
    }
}

struct DirectoryScreen: View {
    @Environment(Shop.self) private var shop
    @State private var list = Resource<StoreList>()
    @State private var query = ""

    var body: some View {
        ResourceView(list, retry: { Task { await load() } }) { value in
            List {
                Section(tr("\(value.count) stores", "\(value.count) חנויות")) {
                    ForEach(value.stores.filter { query.isEmpty || "\($0.banner) \($0.storeName) \($0.city ?? "") \($0.cityEn ?? "")".localizedCaseInsensitiveContains(query) }) { store in
                        VStack(alignment: .leading) {
                            Text(store.banner).font(.headline)
                            Text([store.storeName, store.address, store.city].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · "))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: list.asOf, cached: list.isCached) }
        }
        .searchable(text: $query, prompt: tr("Chain, store or town", "רשת, חנות או יישוב"))
        .navigationTitle(tr("Stores", "חנויות"))
        .task { await load() }
    }

    private func load() async {
        await list.load { try await shop.api.get("api/stores") }
    }
}
