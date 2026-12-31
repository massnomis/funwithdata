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
                    Section(tr("Minimum discount", "הנחה מינימלית")) {
                        Picker(tr("At least", "לפחות"), selection: $minOff) {
                            ForEach([15, 30, 50, 70], id: \.self) { Text("\($0)%").tag($0) }
                        }
                        .pickerStyle(.segmented)
                        .accessibilityLabel(tr("Minimum discount", "הנחה מינימלית"))
                        Text(tr("\(value.count) bargains at least \(minOff)% under typical\(value.count > value.deals.count ? "; showing the deepest \(value.deals.count)" : ""). Shelf prices, before club or coupon discounts.",
                                "\(value.count) מבצעים לפחות \(minOff)% מתחת לטיפוסי. מחירי מדף, לפני הנחות מועדון או קופון."))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                    if value.deals.isEmpty {
                        Text(tr("The server has no deals at this level right now.", "אין כרגע בשרת מבצעים ברמה הזו.")).foregroundStyle(Theme.ink2)
                    }
                    ForEach(value.grouped) { group in
                        let deal = group.deal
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
                            if group.storeCount > 1 {
                                Text(tr("Deepest of \(group.storeCount) stores with this deal",
                                        "העמוק מבין \(group.storeCount) חנויות עם המבצע הזה"))
                                    .font(.caption).foregroundStyle(Theme.ink2)
                            }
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
    @AppStorage("coolMap") private var cool = CoolMapToggle.initial
    @State private var shapes: TownShapes?
    @State private var hoodShapes: TownShapes?
    @State private var counts: AreaCounts?
    // Screenshot aid: -town r1382494 opens on that town (hoods shaded).
    @State private var pickedTown: String? = Launch.value("town")
    @State private var pickedHood: Place?
    @State private var hoodStoreIds: Set<String>?
    @State private var selectedStore: StorePlace?

    /// Pins for the picked neighbourhood, else the tapped town, else all.
    /// Older servers send no area_id on points; filtering then would
    /// hide every pin, so only filter when the data can answer.
    private var visiblePoints: [StorePoint] {
        let all = points.value?.points ?? []
        if let hoodStoreIds { return all.filter { hoodStoreIds.contains($0.id) } }
        guard let pickedTown, all.contains(where: { $0.areaId != nil }) else { return all }
        return all.filter { $0.areaId == pickedTown }
    }

    /// Neighbourhood outlines for the picked town, when the server serves
    /// them (`available: true`) and the town has hoods with stores.
    private var hoodPolygons: [MapPolygon] {
        guard let pickedTown, let hoodShapes, hoodShapes.available == true,
              let places = places.value?.places else { return [] }
        let values = Hoods.countValues(places, areaId: pickedTown)
        guard !values.isEmpty else { return [] }
        // Scope to this town's hoods: the hood file is nationwide,
        // and hoods with no store shade solid grey.
        let townHoodIDs = Set(Hoods.inTown(places, areaId: pickedTown)
            .compactMap { $0.hood.map { "h:\($0)" } })
        return hoodShapes.polygons(values: values,
                                   selected: pickedHood?.hood.map { "h:\($0)" },
                                   onlyIDs: townHoodIDs,
                                   colour: countColour)
    }

    var body: some View {
        ZStack(alignment: .top) {
            ZiondataMap(items: visiblePoints.map {
                MapItem(id: $0.id, lat: $0.lat, lon: $0.lon, title: $0.banner,
                        subtitle: StoreAddress.line(address: $0.address, city: $0.city, cityEn: $0.cityEn)
                            ?? tr("Address unknown", "הכתובת אינה ידועה"),
                        symbol: "cart.circle.fill", color: 0xE0AB48, clusters: true)
            }, polygons: hoodPolygons.isEmpty ? townPolygons() : hoodPolygons,
            initial: .israel, focus: focus, cool: cool,
            onSelect: { id in
                selectedStore = points.value?.points.first { $0.id == id }?.place
            },
            onSelectPolygon: { areaId in
                if let hoodId = Hoods.hoodId(fromPolygonId: areaId) {
                    pickHood(hoodId)
                    return
                }
                pickedTown = areaId
                pickedHood = nil
                hoodStoreIds = nil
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
                            self.pickedHood = nil
                            self.hoodStoreIds = nil
                            focus = .israel
                        }
                        .font(.footnote)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: Capsule())
                }
                if let pickedHood {
                    HStack(spacing: 8) {
                        Text(tr("\(pickedHood.nameHe ?? pickedHood.name) · \(pickedHood.stores) stores",
                                "\(pickedHood.nameHe ?? pickedHood.name) · \(pickedHood.stores) חנויות")).font(.footnote)
                        Button(tr("All neighbourhoods", "כל השכונות")) {
                            self.pickedHood = nil
                            self.hoodStoreIds = nil
                        }
                        .font(.footnote)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: Capsule())
                }
                Text(hoodPolygons.isEmpty
                        ? tr("Towns shaded by store count. Tap a town to go there.",
                             "היישובים צבועים לפי מספר החנויות. הקישו על יישוב למעבר אליו.")
                        : tr("Neighbourhoods shaded by store count. Tap one to see its stores; grey hoods are no data: none there.",
                             "השכונות צבועות לפי מספר החנויות. הקישו על שכונה לראות את חנויותיה; שכונות אפורות הן אין נתונים: אין בהן חנויות."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .padding(.horizontal, 12)
                if points.isLoading { ProgressView() }
            }
            VStack {
                Spacer()
                // Legend and Cool toggle stack when they cannot
                // sit side by side (accessibility sizes), instead
                // of overlapping each other and the map legal line.
                ViewThatFits(in: .horizontal) {
                HStack(alignment: .bottom) {
                    TownLegend(lowLabel: tr("Fewer stores", "פחות חנויות"),
                               highLabel: tr("More", "יותר"),
                               ramp: countLegendRamp,
                               noDataLabel: hoodPolygons.isEmpty
                                   ? tr("grey: no data — no stores", "אפור: אין נתונים — אין חנויות")
                                   : tr("grey hood: no data — no stores", "שכונה אפורה: אין נתונים — אין חנויות"))
                    Spacer()
                    CoolMapToggle(cool: $cool)
                }
                VStack(alignment: .leading, spacing: 8) {
                    TownLegend(lowLabel: tr("Fewer stores", "פחות חנויות"),
                               highLabel: tr("More", "יותר"),
                               ramp: countLegendRamp,
                               noDataLabel: hoodPolygons.isEmpty
                                   ? tr("grey: no data — no stores", "אפור: אין נתונים — אין חנויות")
                                   : tr("grey hood: no data — no stores", "שכונה אפורה: אין נתונים — אין חנויות"))
                    CoolMapToggle(cool: $cool)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding()
        }
        .sheet(isPresented: $picking) {
            // Towns with stores only: picking a hood filtered nothing,
            // and a town with no stores filters to an empty map.
            PlacePicker(places: (places.value?.places ?? []).filter { $0.kind == "town" && $0.stores > 0 }) { place in
                picking = false
                pickedTown = place.areaId
                pickedHood = nil
                hoodStoreIds = nil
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
            if focus == nil, let pickedTown,
               let place = places.value?.places.first(where: { $0.kind == "town" && $0.areaId == pickedTown }),
               place.bbox.count == 4 {
                focus = MapArea(lat: (place.bbox[1] + place.bbox[3]) / 2, lon: (place.bbox[0] + place.bbox[2]) / 2,
                                latSpan: place.bbox[3] - place.bbox[1], lonSpan: place.bbox[2] - place.bbox[0])
            }
            if shapes == nil, let loaded = try? await shop.api.get("api/geo/areas") as Loaded<TownShapes> {
                shapes = loaded.value
            }
            if counts == nil, let loaded = try? await shop.api.get("api/map/areas") as Loaded<AreaCounts> {
                counts = loaded.value
            }
        }
        .task(id: pickedTown) {
            // Hood outlines are ~2.5 MB: fetch once, only when a town is
            // picked, and keep them for the next town.
            guard pickedTown != nil, hoodShapes == nil else { return }
            if let loaded = try? await shop.api.get("api/geo/hoods") as Loaded<TownShapes> {
                hoodShapes = loaded.value
            }
        }
    }

    private func pickHood(_ hoodId: Int) {
        guard let place = places.value?.places.first(where: { $0.kind == "hood" && $0.hood == hoodId })
        else { return }
        pickedHood = place
        if place.bbox.count == 4 {
            focus = MapArea(lat: (place.bbox[1] + place.bbox[3]) / 2, lon: (place.bbox[0] + place.bbox[2]) / 2,
                            latSpan: max(place.bbox[3] - place.bbox[1], 0.01),
                            lonSpan: max(place.bbox[2] - place.bbox[0], 0.01))
        }
        Task {
            if let loaded = try? await shop.api.get("api/map/stores", query: ["hood": "\(hoodId)"]) as Loaded<StorePoints> {
                hoodStoreIds = Set(loaded.value.points.map(\.id))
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
        if let n { return tr("\(name) · \(n) stores", "\(name) · \(n) חנויות") }
        // A grey town tapped on the map: say why it is grey.
        return counts == nil ? name
            : tr("\(name) · no stores — grey, no data", "\(name) · אין חנויות — אפור, אין נתונים")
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
                ForEach(BasketMenu.categories) { category in
                    MenuSection(category) {
                        if category.id == "data" { countsRows }
                        ForEach(category.items) { item in
                            row(item)
                        }
                    }
                }
                Section { BuildStampFooter() }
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
                case "popular": PopularScreen()
                case "neighbourhoods": NeighbourhoodsScreen()
                case "index": StaplesScreen()
                case "chains": ChainsScreen()
                case "storesmap": StoresScreen()
                case "directory": DirectoryScreen()
                default: PipelineScreen()
                }
            }
        }
        .task { await overview.load { try await shop.api.get("api/overview") } }
    }

    @ViewBuilder
    private func row(_ item: MenuItem) -> some View {
        switch item.id {
        case "cool":
            CoolMapMenuToggle()
        case "website":
            Link(destination: URL(string: "https://supermarket2.ziondata.link")!) { MenuRow(item) }
                .accessibilityHint(tr("Opens the website in Safari", "פותח את האתר בספארי"))
        default:
            NavigationLink(value: item.id) { MenuRow(item) }
        }
    }

    /// How much data stands behind the prices, in the Data category
    /// instead of a second section also called data.
    @ViewBuilder
    private var countsRows: some View {
        if let value = overview.value {
            LabeledContent(tr("Stores", "חנויות"), value: Format.number(value.stores))
            LabeledContent(tr("Towns", "יישובים"), value: Format.number(value.towns))
            LabeledContent(tr("Chains reporting", "רשתות מדווחות"), value: "\(value.liveChains)/\(value.chains)")
            LabeledContent(tr("Feeds behind", "קבצים מתעכבים"), value: "\(value.staleFeeds)")
        } else if let error = overview.error {
            Text(error).foregroundStyle(Theme.amber)
        }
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
