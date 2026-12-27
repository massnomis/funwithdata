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
    @State private var shapes: TownShapes?
    @State private var counts: AreaCounts?
    @State private var pickedTown: String?
    @State private var selectedStore: StorePlace?

    /// Pins for the tapped town only; all pins when none is picked.
    /// Older servers send no area_id on points; filtering then would
    /// hide every pin, so only filter when the data can answer.
    private var visiblePoints: [StorePoint] {
        let all = points.value?.points ?? []
        guard let pickedTown, all.contains(where: { $0.areaId != nil }) else { return all }
        return all.filter { $0.areaId == pickedTown }
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: visiblePoints.map {
                MapItem(id: $0.id, lat: $0.lat, lon: $0.lon, title: $0.banner,
                        subtitle: StoreAddress.line(address: $0.address, city: $0.city, cityEn: $0.cityEn)
                            ?? tr("Address unknown", "הכתובת אינה ידועה"),
                        symbol: "cart.circle.fill", color: 0xE0AB48, clusters: true)
            }, polygons: townPolygons(), initial: .israel, focus: focus, cool: cool,
            onSelect: { id in
                selectedStore = points.value?.points.first { $0.id == id }?.place
            },
            onSelectPolygon: { areaId in
                pickedTown = areaId
                if let place = places.value?.places.first(where: { $0.kind == "town" && $0.areaId == areaId }),
                   place.bbox.count == 4 {
                    focus = MapArea(lat: (place.bbox[1] + place.bbox[3]) / 2, lon: (place.bbox[0] + place.bbox[2]) / 2,
                                    latSpan: place.bbox[3] - place.bbox[1], lonSpan: place.bbox[2] - place.bbox[0])
                }
            })
            .ignoresSafeArea(edges: .top)
            VStack(spacing: 8) {
                Button { picking = true } label: { Label(tr("Go to a town", "מעבר ליישוב"), systemImage: "mappin.and.ellipse") }
                    .buttonStyle(.borderedProminent)
                AsOfBar(asOf: points.asOf, cached: points.isCached, note: points.value.map { value in
                    var note = tr("\(value.count) stores on the map", "\(value.count) חנויות במפה")
                    if let unplaced = value.unplaced, unplaced > 0 {
                        note += tr(" · \(unplaced) with no known town, not pinned",
                                   " · \(unplaced) ללא יישוב ידוע, ללא סיכה")
                    }
                    return note
                })
                if let error = points.error { Text(error).font(.footnote).foregroundStyle(Theme.amber) }
                if let pickedTown, let shapes {
                    HStack(spacing: 8) {
                        Text(pickedLabel(pickedTown, shapes: shapes)).font(.footnote)
                        Button(tr("All towns", "כל היישובים")) {
                            self.pickedTown = nil
                            focus = .israel
                        }
                        .font(.footnote)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: Capsule())
                }
                Text(tr("Towns shaded by store count. Tap a town to go there.",
                        "היישובים צבועים לפי מספר החנויות. הקישו על יישוב למעבר אליו."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.ultraThinMaterial, in: Capsule())
                if points.isLoading { ProgressView() }
            }
            VStack {
                Spacer()
                HStack(alignment: .bottom) {
                    TownLegend(lowLabel: tr("Fewer stores", "פחות חנויות"),
                               highLabel: tr("More", "יותר"),
                               ramp: countLegendRamp,
                               unshadedLabel: tr("unshaded: no stores", "ללא הצללה: אין חנויות"))
                    Spacer()
                    CoolMapToggle(cool: $cool)
                }
            }
            .padding()
        }
        .sheet(isPresented: $picking) {
            PlacePicker(places: places.value?.places ?? []) { place in
                picking = false
                pickedTown = place.areaId
                if place.bbox.count == 4 {
                    focus = MapArea(lat: (place.bbox[1] + place.bbox[3]) / 2, lon: (place.bbox[0] + place.bbox[2]) / 2,
                                    latSpan: place.bbox[3] - place.bbox[1], lonSpan: place.bbox[2] - place.bbox[0])
                }
            }
        }
        .sheet(item: $selectedStore) { place in
            StoreDetailView(place: place)
                .presentationDetents([.medium, .large])
        }
        .task {
            await points.load { try await shop.api.get("api/map/stores") }
            await places.load { try await shop.api.get("api/places") }
            if shapes == nil, let loaded = try? await shop.api.get("api/geo/areas") as Loaded<TownShapes> {
                shapes = loaded.value
            }
            if counts == nil, let loaded = try? await shop.api.get("api/map/areas") as Loaded<AreaCounts> {
                counts = loaded.value
            }
        }
    }
}

extension StoresScreen {
    func townPolygons() -> [MapPolygon] {
        guard let shapes, let counts else { return [] }
        let values = counts.byId.mapValues(Double.init)
        return shapes.polygons(values: values, selected: pickedTown, colour: countColour)
    }

    func pickedLabel(_ areaId: String, shapes: TownShapes) -> String {
        let name = shapes.names[areaId] ?? areaId
        let n = counts?.areas.first { $0.areaId == areaId }?.stores
        return n.map { tr("\(name) · \($0) stores", "\(name) · \($0) חנויות") } ?? name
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
    @State private var selectedStore: StorePlace?

    var body: some View {
        ResourceView(list, retry: { Task { await load() } }) { value in
            List {
                Section(tr("\(value.count) stores", "\(value.count) חנויות")) {
                    ForEach(value.stores.filter { query.isEmpty || "\($0.banner) \($0.storeName) \($0.address ?? "") \($0.city ?? "") \($0.cityEn ?? "")".localizedCaseInsensitiveContains(query) }) { store in
                        Button { selectedStore = store.place } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(store.banner).font(.headline).foregroundStyle(Theme.ink)
                                Text(store.storeName).font(.subheadline).foregroundStyle(Theme.ink2)
                                if let line = StoreAddress.line(address: store.address, city: store.city, cityEn: store.cityEn),
                                   StoreAddress.street(address: store.address, city: store.city, cityEn: store.cityEn) != nil {
                                    Text(line).font(.caption).foregroundStyle(Theme.ink2)
                                } else if let town = store.place.town {
                                    Text(tr("\(town) · street address unknown",
                                            "\(town) · כתובת הרחוב אינה ידועה"))
                                        .font(.caption).foregroundStyle(Theme.amber)
                                } else {
                                    Text(tr("Address and town unknown", "הכתובת והיישוב אינם ידועים"))
                                        .font(.caption).foregroundStyle(Theme.amber)
                                }
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: list.asOf, cached: list.isCached) }
        }
        .searchable(text: $query, prompt: tr("Chain, store, street or town", "רשת, חנות, רחוב או יישוב"))
        .sheet(item: $selectedStore) { place in
            StoreDetailView(place: place)
                .presentationDetents([.medium, .large])
        }
        .navigationTitle(tr("Stores", "חנויות"))
        .task { await load() }
    }

    private func load() async {
        await list.load { try await shop.api.get("api/stores") }
    }
}
