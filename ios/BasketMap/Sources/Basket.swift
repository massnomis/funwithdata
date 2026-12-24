import SwiftUI
import ZiondataKit

struct BasketScreen: View {
    @Environment(Shop.self) private var shop
    @State private var answer = Resource<BasketAnswer>()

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
        .task(id: shop.basket.items) { await price() }
    }

    private var list: some View {
        List {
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
        Section(tr("Cheapest stores for the whole list", "החנויות הזולות לכל הרשימה")) {
            HStack {
                Text(tr("Typical total", "מחיר טיפוסי"))
                Spacer()
                Text(Format.shekels(value.typicalTotal)).monospacedDigit()
            }
            .foregroundStyle(Theme.ink2)
            ForEach(value.stores.prefix(10)) { store in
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
        if !value.stores.isEmpty {
            Section {
                let points = value.stores.prefix(10).compactMap { store -> MapItem? in
                    guard let lat = store.dotLat ?? store.lat, let lon = store.dotLon ?? store.lon else { return nil }
                    return MapItem(id: store.storeId, lat: lat, lon: lon, title: "\(store.banner) \(Format.shekels(store.estTotal))",
                                   symbol: "cart.circle.fill", color: 0xE0AB48)
                }
                ZiondataMap(items: points, initial: MapArea.fitting(points.map(\.coordinate)) ?? .israel)
                    .frame(height: 220)
                    .listRowInsets(EdgeInsets())
            }
        }
        if !value.pairs.isEmpty {
            Section(tr("Split between two stores", "פיצול בין שתי חנויות")) {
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
        await answer.load { try await shop.api.post("api/basket", body: BasketRequest(items: items)) }
    }
}
