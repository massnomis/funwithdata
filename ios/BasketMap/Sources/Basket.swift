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
    @State private var shapes: TownShapes?
    @State private var hoodShapes: TownShapes?
    @State private var pickedHood: Int?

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
                pickedHood = nil
            }
        }
        .task {
            if let loaded = try? await shop.api.get("api/places") as Loaded<Places> {
                places = loaded.value.places
                if town == nil && !anywhere { town = Self.defaultTown(in: places) }
            }
            placesLoaded = true
            if shapes == nil, let loaded = try? await shop.api.get("api/geo/areas") as Loaded<TownShapes> {
                shapes = loaded.value
            }
        }
        .task(id: "\(shop.basket.items)|\(town?.areaId ?? "")|\(anywhere)|\(placesLoaded)|\(pickedHood ?? -1)") {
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
                        Button(tr("Anywhere", "בכל הארץ")) { anywhere = true; town = nil; pickedHood = nil }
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
            if let compared = value.comparedStores {
                Text(tr("\(compared) stores compared\(value.eligibleStores.map { ", \($0) carry most of the list" } ?? "")",
                        "הושוו \(compared) חנויות"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            if let asOf = value.pricesAsOf {
                Text(tr("Oldest price collected \(asOf.prefix(10))", "המחיר הישן ביותר נאסף ב־\(asOf.prefix(10))"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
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
                VStack(alignment: .leading, spacing: 4) {
                    ZiondataMap(items: points,
                                polygons: hoodPolygons(value).isEmpty ? townPolygons(value) : hoodPolygons(value),
                                initial: MapArea.fitting(points.map(\.coordinate)) ?? .israel,
                                onSelectPolygon: { areaId in
                                    if let hoodId = Hoods.hoodId(fromPolygonId: areaId) {
                                        pickedHood = hoodId
                                    } else if let place = places.first(where: { $0.kind == "town" && $0.areaId == areaId }) {
                                        town = place
                                        anywhere = false
                                        pickedHood = nil
                                    }
                                })
                        .frame(height: 260)
                    TownLegend(lowLabel: tr("Cheaper", "זול יותר"), highLabel: tr("Dearer", "יקר יותר"),
                               ramp: priceLegendRamp,
                               noDataLabel: hoodPolygons(value).isEmpty
                                   ? tr("grey: no data — no compared store", "אפור: אין נתונים — לא הושוותה חנות")
                                   : tr("grey hood: no data — no compared store", "שכונה אפורה: אין נתונים — לא הושוותה חנות"))
                        .padding(.horizontal)
                    Text(hoodPolygons(value).isEmpty
                            ? tr("Towns shaded by their cheapest basket for this list: green cheapest, red dearest. Tap a town to compare there. Grey towns are no data: no compared store.",
                                 "היישובים צבועים לפי הסל הזול ביותר: ירוק זול, אדום יקר. הקישו על יישוב להשוואה שם. יישובים אפורים הם אין נתונים: לא הושוותה חנות.")
                            : tr("Neighbourhoods of this town shaded by their cheapest basket: green cheapest, red dearest. Tap a neighbourhood to compare there.",
                                 "שכונות היישוב צבועות לפי הסל הזול ביותר: ירוק זול, אדום יקר. הקישו על שכונה להשוואה שם."))
                        .font(.caption).foregroundStyle(Theme.ink2).padding(.horizontal)
                    if let pickedHood {
                        HStack(spacing: 8) {
                            Text(hoodLabel(value, hood: pickedHood)).font(.footnote)
                            Button(tr("All neighbourhoods", "כל השכונות")) { self.pickedHood = nil }
                                .font(.footnote)
                        }
                        .padding(.horizontal)
                    }
                    ForEach((value.areas ?? []).sorted { ($0.estTotal ?? .infinity) < ($1.estTotal ?? .infinity) }.prefix(5)) { area in
                        VStack(alignment: .leading, spacing: 1) {
                            HStack {
                                Text([AppLanguage.isHebrew ? area.city : area.cityEn, area.banner]
                                    .compactMap { $0 }.joined(separator: " · ")).lineLimit(1)
                                Spacer()
                                Text(Format.shekels(area.estTotal)).monospacedDigit()
                            }
                            .font(.subheadline)
                            if let line = StoreAddress.line(address: area.address, city: area.city, cityEn: area.cityEn),
                               StoreAddress.street(address: area.address, city: area.city, cityEn: area.cityEn) != nil {
                                Text(line).font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                            } else {
                                Text(tr("Street address unknown", "כתובת הרחוב אינה ידועה"))
                                    .font(.caption).foregroundStyle(Theme.amber)
                            }
                        }
                        .padding(.horizontal)
                    }
                }
                .listRowInsets(EdgeInsets())
            }
        }
        if let hoods = value.hoods, !hoods.isEmpty, !anywhere {
            Section(tr("Cheapest neighbourhoods in town", "השכונות הזולות ביישוב")) {
                ForEach(hoods.sorted { ($0.estTotal ?? .infinity) < ($1.estTotal ?? .infinity) }.prefix(8)) { row in
                    Button { pickedHood = row.hood } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 1) {
                                Text(row.hoodName ?? "\(row.hood)").foregroundStyle(Theme.ink)
                                Text([row.banner, row.storeName].compactMap { $0 }.joined(separator: " · "))
                                    .font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                            }
                            Spacer()
                            if pickedHood == row.hood { Image(systemName: "checkmark").foregroundStyle(Theme.green) }
                            Text(Format.shekels(row.estTotal)).monospacedDigit().foregroundStyle(Theme.green)
                        }
                    }
                }
            }
        }
        if let hoodStores = value.hoodStores, !hoodStores.isEmpty, let pickedHood {
            Section(tr("Cheapest in \(hoodLabel(value, hood: pickedHood))", "הזול ביותר ב\(hoodLabel(value, hood: pickedHood))")) {
                ForEach(hoodStores.prefix(10)) { store in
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
                    }
                    .accessibilityElement(children: .combine)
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

    /// Neighbourhood polygons for the picked town, shaded by each hood's
    /// cheapest eligible basket. Empty until outlines + answer both land.
    private func hoodPolygons(_ value: BasketAnswer) -> [MapPolygon] {
        guard !anywhere, town != nil, let hoodShapes, hoodShapes.available == true,
              let hoods = value.hoods, !hoods.isEmpty else { return [] }
        let values = Dictionary(hoods.compactMap { hood in
            hood.estTotal.map { ("h:\(hood.hood)", $0) }
        }, uniquingKeysWith: { first, _ in first })
        guard !values.isEmpty else { return [] }
        // Scope to this town's hoods: the hood file is nationwide,
        // and hoods with no compared store shade solid grey.
        let townHoodIDs = town?.areaId.map { areaId in
            Set(Hoods.inTown(places, areaId: areaId)
                .compactMap { $0.hood.map { "h:\($0)" } })
        }
        return hoodShapes.polygons(values: values,
                                   selected: pickedHood.map { "h:\($0)" },
                                   onlyIDs: townHoodIDs,
                                   colour: priceColour)
    }

    private func hoodLabel(_ value: BasketAnswer, hood: Int) -> String {
        value.hoods?.first { $0.hood == hood }?.hoodName
            ?? places.first { $0.kind == "hood" && $0.hood == hood }?.nameHe
            ?? tr("neighbourhood", "שכונה")
    }

    private func townPolygons(_ value: BasketAnswer) -> [MapPolygon] {
        guard let shapes, let areas = value.areas else { return [] }
        let values = Dictionary(areas.compactMap { area in
            area.estTotal.map { (area.areaId, $0) }
        }, uniquingKeysWith: { first, _ in first })
        return shapes.polygons(values: values, selected: anywhere ? nil : town?.areaId,
                               colour: priceColour)
    }

    private func price() async {
        let items = shop.basket.items
        guard !items.isEmpty else { answer.clear(); return }
        try? await Task.sleep(for: .milliseconds(500))  // let the stepper settle
        if Task.isCancelled { return }
        if !anywhere, town != nil, hoodShapes == nil,
           let loaded = try? await shop.api.get("api/geo/hoods") as Loaded<TownShapes> {
            hoodShapes = loaded.value
        }
        await answer.load { try await shop.api.post("api/basket", body: BasketRequest(items: items, area: anywhere ? nil : town?.areaId, hood: anywhere ? nil : pickedHood)) }
    }
}
