import SwiftUI
import ZiondataKit

struct BasketScreen: View {
    @Environment(Shop.self) private var shop
    @State private var answer = Resource<BasketAnswer>()
    @State private var places: [Place] = []
    /// Default town, as on the website. Without one, Eilat's VAT-free
    /// stores win every basket for shoppers who do not live there.
    @State private var town: Place?
    @State private var anywhere = false
    @State private var picking = false
    @State private var placesLoaded = false
    @State private var geo = Resource<GeoAreas>()
    /// Cheapest-towns shading, rebuilt when the answer or town changes.
    @State private var townPolygons: [MapPolygon] = []

    /// Quantity as the OG editor shows it: 0.25 steps, no trailing zeros.
    static func qtyText(_ qty: Double) -> String {
        qty == qty.rounded() ? String(Int(qty)) : String(format: "%g", qty)
    }

    /// Tel Aviv-Yafo, as the server spells it ("Tel-Aviv", area r1382494).
    static func defaultTown(in places: [Place]) -> Place? {
        places.first { $0.kind == "town" && $0.areaId == "r1382494" }
            ?? places.first {
                $0.kind == "town"
                    && $0.name.replacingOccurrences(of: "-", with: " ")
                        .localizedCaseInsensitiveContains("Tel Aviv")
            }
    }

    var body: some View {
        NavigationStack {
            Group {
                if shop.basket.items.isEmpty {
                    EmptyState(tr("Your basket is empty", "הסל ריק"), symbol: "basket",
                               message: tr("Add products from Search, then see where the whole list is cheapest.",
                                           "הוסיפו מוצרים מהחיפוש, ואז ראו איפה כל הרשימה הכי זולה."))
                } else {
                    list
                }
            }
            .navigationTitle(tr("Basket", "סל"))
        }
        .sheet(isPresented: $picking) {
            PlacePicker(places: places.filter { $0.kind == "town" && $0.stores > 0 }) { place in
                picking = false
                town = place
                anywhere = false
            }
        }
        .task {
            if let loaded = try? await shop.api.get("api/places") as Loaded<Places> {
                places = loaded.value.places
                if town == nil && !anywhere { town = Self.defaultTown(in: places) }
            }
            placesLoaded = true
            await geo.load { try await shop.api.get("api/geo/areas") }
            rebuildTownPolygons()
        }
        .task(id: "\(shop.basket.items)|\(town?.areaId ?? "")|\(anywhere)|\(placesLoaded)") {
            guard placesLoaded else { return }
            await price()
        }
    }

    private var list: some View {
        List {
            Section {
                HStack {
                    Button {
                        picking = true
                    } label: {
                        Label(anywhere ? tr("Anywhere in Israel", "בכל הארץ")
                                       : (AppLanguage.isHebrew ? (town?.nameHe ?? town?.name) : town?.name)
                                         ?? tr("Choose a town", "בחירת יישוב"),
                              systemImage: "mappin.and.ellipse")
                    }
                    Spacer()
                    if !anywhere {
                        Button(tr("Anywhere", "בכל הארץ")) { anywhere = true; town = nil }
                            .font(.footnote)
                    }
                }
                if anywhere {
                    Text(tr("Cheapest anywhere — Eilat stores often win because they charge no VAT.",
                            "הזול ביותר בכל הארץ — חנויות באילת מנצחות לרוב כי אין שם מע״מ."))
                        .font(.caption).foregroundStyle(Theme.amber)
                }
            }
            Section(tr("Your list", "הרשימה שלך")) {
                ForEach(shop.basket.items) { line in
                    Stepper(value: Binding(get: { line.qty }, set: { qty in
                        var changed = line
                        changed.qty = qty
                        shop.basket.upsert(changed)
                    }), in: 0.25...50, step: 0.25) {
                        VStack(alignment: .leading) {
                            Text(line.label).lineLimit(2)
                            Text("× \(Self.qtyText(line.qty))").font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                }
                .onDelete { offsets in offsets.map { shop.basket.items[$0].id }.forEach(shop.basket.remove) }
                Button(tr("Clear basket", "ניקוי הסל"), role: .destructive) {
                    shop.basket.replaceAll([])
                }
            }
            if let value = answer.value {
                results(value)
            } else if let error = answer.error {
                Section { Text(error).foregroundStyle(Theme.amber) }
            }
            if answer.isLoading {
                HStack { ProgressView(); Text(tr("Pricing your basket in every store…", "מתמחר את הסל בכל החנויות…")) }
            }
        }
        .ziondataList()
        .refreshable { await price() }
        .safeAreaInset(edge: .bottom) { AsOfBar(asOf: answer.asOf, cached: answer.isCached) }
    }

    @ViewBuilder private func results(_ value: BasketAnswer) -> some View {
        let inTown = !anywhere && value.areaStores?.isEmpty == false
        let stores = inTown ? value.areaStores! : value.stores
        Section(inTown ? tr("Cheapest stores in town for the whole list", "החנויות הזולות ביישוב לכל הרשימה")
                       : tr("Cheapest stores anywhere for the whole list", "החנויות הזולות בכל הארץ לכל הרשימה")) {
            if !anywhere && !inTown {
                Text(tr("No compared stores in this town yet, so these are the cheapest anywhere — Eilat stores often win because they charge no VAT.",
                        "אין עדיין חנויות מושוות ביישוב הזה, אז אלה הזולות בכל הארץ — חנויות באילת מנצחות לרוב כי אין שם מע״מ."))
                    .font(.caption).foregroundStyle(Theme.amber)
            }
            HStack {
                Text(tr("Typical total", "מחיר טיפוסי"))
                Spacer()
                Text(Format.shekels(value.typicalTotal)).monospacedDigit()
            }
            .foregroundStyle(Theme.ink2)
            ForEach(stores.prefix(10)) { store in
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text(store.banner).font(.headline)
                        Spacer()
                        Text(Format.shekels(store.estTotal ?? store.total)).font(.headline).monospacedDigit().foregroundStyle(Theme.green)
                    }
                    Text([store.storeName, AppLanguage.isHebrew ? store.city : store.cityEn].compactMap { $0 }.joined(separator: " · "))
                        .font(.caption).foregroundStyle(Theme.ink2).lineLimit(2)
                    if let line = StoreAddress.line(address: store.address, city: store.city, cityEn: store.cityEn),
                       StoreAddress.street(address: store.address, city: store.city, cityEn: store.cityEn) != nil {
                        Text(line).font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                    } else {
                        Text(tr("Street address unknown", "כתובת הרחוב אינה ידועה"))
                            .font(.caption).foregroundStyle(Theme.amber)
                    }
                    if let missing = store.missing, !missing.isEmpty {
                        Text(tr("Missing: \(missing) (estimated)", "חסר: \(missing) (הערכה)")).font(.caption).foregroundStyle(Theme.amber)
                    }
                    if let carried = store.carried {
                        Text(tr("Lists \(carried) of \(value.items.count) items", "מופיעים \(carried) מתוך \(value.items.count) פריטים"))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
        if !stores.isEmpty {
            Section {
                let points = stores.prefix(10).compactMap { store -> MapItem? in
                    guard let lat = store.dotLat ?? store.lat, let lon = store.dotLon ?? store.lon else { return nil }
                    return MapItem(id: store.storeId, lat: lat, lon: lon, title: "\(store.banner) \(Format.shekels(store.estTotal))",
                                   symbol: "cart.circle.fill", color: 0xE0AB48)
                }
                ZiondataMap(items: points, initial: MapArea.fitting(points.map(\.coordinate)) ?? .israel)
                    .frame(height: 220)
                    .listRowInsets(EdgeInsets())
            }
        }
        if !townPolygons.isEmpty, let areas = value.areas, !areas.isEmpty {
            Section(tr("Cheapest towns for this list", "היישובים הזולים לרשימה הזו")) {
                ZiondataMap(items: [], polygons: townPolygons, initial: .israel,
                            onSelectPolygon: { areaId in
                                if let place = places.first(where: { $0.kind == "town" && $0.areaId == areaId }) {
                                    town = place
                                    anywhere = false
                                }
                            })
                    .frame(height: 300)
                    .listRowInsets(EdgeInsets())
                TownLegend(lowLabel: tr("Cheaper", "זול יותר"), highLabel: tr("Dearer", "יקר יותר"),
                           ramp: TownShade.gapRamp)
                Text(tr("Each town is shaded by its cheapest store carrying most of the list, against the typical total. Tap a town to shop there. Unshaded towns had no compared store.",
                        "כל יישוב מוצלל לפי החנות הזולה בו שמחזיקה את רוב הרשימה, מול המחיר הטיפוסי. הקישו על יישוב כדי לקנות שם. ביישובים ללא הצללה לא הושוותה חנות."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                ForEach(areas.prefix(5)) { area in
                    HStack {
                        Text([AppLanguage.isHebrew ? area.city : area.cityEn, area.banner]
                            .compactMap { $0 }.joined(separator: " · ")).lineLimit(1)
                        Spacer()
                        Text(Format.shekels(area.estTotal)).monospacedDigit()
                    }
                    .font(.subheadline)
                }
            }
        }
        if let missing = value.missingBarcodes, !missing.isEmpty {
            Section {
                Text(tr("No current prices for \(missing.count) item(s) in your list. They are left out of the totals.",
                        "אין מחירים עדכניים ל־\(missing.count) פריטים ברשימה. הם לא נכללים בסכומים."))
                    .font(.caption).foregroundStyle(Theme.amber)
            }
        }
        if !value.items.isEmpty {
            Section(tr("Item by item", "פריט אחרי פריט")) {
                ForEach(value.items) { item in
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(item.label).lineLimit(2)
                            Spacer()
                            Text(Format.shekels(item.lineTypical ?? item.typical)).monospacedDigit()
                        }
                        Text([tr("typical \(Format.shekels(item.typical)) × \(Self.qtyText(item.qty))",
                                 "טיפוסי \(Format.shekels(item.typical)) × \(Self.qtyText(item.qty))"),
                              item.cheapestBanner.map { tr("cheapest at \($0) \(Format.shekels(item.cheapestPrice))",
                                                           "הכי זול ב־\($0) \(Format.shekels(item.cheapestPrice))") },
                              item.stores.map { tr("\($0) stores", "\($0) חנויות") }]
                            .compactMap { $0 }.joined(separator: " · "))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
        if let banners = value.banners, !banners.isEmpty {
            Section(tr("Basket total by chain", "סך הסל לפי רשת")) {
                ForEach(banners.prefix(15)) { banner in
                    LabeledContent {
                        Text(Format.shekels(banner.median)).monospacedDigit()
                    } label: {
                        Text(banner.banner)
                        Text([banner.vsTypical.map { pctText($0) + tr(" vs typical", " מול טיפוסי") },
                              banner.stores.map { tr("\($0) stores", "\($0) חנויות") }]
                            .compactMap { $0 }.joined(separator: " · ")).font(.caption)
                    }
                }
            }
        }
        if !value.pairs.isEmpty {  // pairs are computed nationwide, as on the website
            Section(tr("Split between two stores (nationwide)", "פיצול בין שתי חנויות (בכל הארץ)")) {
                ForEach(value.pairs.prefix(5)) { pair in
                    VStack(alignment: .leading, spacing: 4) {
                        Text("\(pair.city): \(Format.shekels(pair.total))").font(.headline)
                        Text(tr("Saves \(Format.shekels(pair.save)) on the cheapest single store there",
                                "חוסך \(Format.shekels(pair.save)) לעומת החנות הבודדת הזולה שם"))
                            .font(.caption).foregroundStyle(Theme.green)
                        Text("\(pair.storeA): \(pair.listA ?? "")").font(.caption)
                        Text("\(pair.storeB): \(pair.listB ?? "")").font(.caption)
                    }
                }
            }
        }
    }

    /// Towns shaded by their cheapest eligible basket against the
    /// typical total (OG "Map of the cheapest towns"): green cheaper,
    /// red dearer, unshaded where no store was compared.
    private func rebuildTownPolygons() {
        guard let value = answer.value, let areas = value.areas, !areas.isEmpty,
              value.typicalTotal > 0 else {
            townPolygons = []
            return
        }
        var gaps: [String: Double] = [:]
        for area in areas {
            if let total = area.estTotal {
                gaps[area.areaId] = (total / value.typicalTotal - 1) * 100
            }
        }
        let limit = TownShade.gapLimit(gaps: Array(gaps.values))
        var colours: [String: UInt32?] = [:]
        for (areaId, gap) in gaps {
            colours[areaId] = TownShade.gapColour(gapPercent: gap, limit: limit)
        }
        townPolygons = TownShade.polygons(areas: geo.value?.features ?? [], colours: colours,
                                          selectedId: anywhere ? nil : town?.areaId)
    }

    private func price() async {
        let items = shop.basket.items
        guard !items.isEmpty else { answer.clear(); return }
        try? await Task.sleep(for: .milliseconds(500))  // let the stepper settle
        if Task.isCancelled { return }
        await answer.load { try await shop.api.post("api/basket", body: BasketRequest(items: items, area: anywhere ? nil : town?.areaId)) }
        rebuildTownPolygons()
    }
}
