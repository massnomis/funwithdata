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
                    }), in: 1...50) {
                        VStack(alignment: .leading) {
                            Text(line.label).lineLimit(2)
                            Text("× \(Int(line.qty))").font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                }
                .onDelete { offsets in offsets.map { shop.basket.items[$0].id }.forEach(shop.basket.remove) }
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
                    if let missing = store.missing, !missing.isEmpty {
                        Text(tr("Missing: \(missing) (estimated)", "חסר: \(missing) (הערכה)")).font(.caption).foregroundStyle(Theme.amber)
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

    private func price() async {
        let items = shop.basket.items
        guard !items.isEmpty else { answer.clear(); return }
        try? await Task.sleep(for: .milliseconds(500))  // let the stepper settle
        if Task.isCancelled { return }
        await answer.load { try await shop.api.post("api/basket", body: BasketRequest(items: items, area: anywhere ? nil : town?.areaId)) }
    }
}
