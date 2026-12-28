import SwiftUI
import ZiondataKit

/// Popular items (stocked by the most stores) and neighbourhood costs
/// for the same popular basket. Popular is not best-selling: no sales
/// figures exist, and the screens say so.

struct PopularItem: Decodable, Sendable, Identifiable {
    let rank: Int
    let barcode: String
    let name: String
    let category: String?
    let stores: Int
    let banners: Int
    let typical: Double?
    let min: Double?
    let max: Double?
    let spreadPct: Double?
    let cheapestBanner: String?
    let cheapestCity: String?
    var id: String { barcode }
}

struct PopularAnswer: Decodable, Sendable {
    let count: Int
    let items: [PopularItem]
    let categories: [String]
    let pricesAsOf: String?
    let note: String
}

struct HoodCost: Decodable, Sendable, Identifiable {
    let hood: Int
    let hoodName: String
    let settlement: String
    let stores: Int
    let medianTotal: Double
    let cheapestTotal: Double
    let vsTypicalPct: Double?
    var id: Int { hood }
}

struct NeighbourhoodsAnswer: Decodable, Sendable {
    let ready: Bool
    let itemCount: Int?
    let typicalTotal: Double?
    let hoods: [HoodCost]
    let hoodCount: Int?
    let storesUnmapped: Int?
    let pricesAsOf: String?
    let note: String
}

struct PopularScreen: View {
    @Environment(Shop.self) private var shop
    @State private var answer = Resource<PopularAnswer>()
    @State private var category = ""
    @State private var added: Set<String> = []

    var body: some View {
        List {
            Section {
                Text(tr("Stocked by the most stores first, with the price spread across everyone. Popular means widely stocked — we have no sales figures.",
                        "מופיעים בחנויות הרבות ביותר קודם, עם טווח המחירים בין כולם. פופולרי פירושו נפוץ בחנויות — אין לנו נתוני מכירות."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                if let cats = answer.value?.categories, !cats.isEmpty {
                    Picker(tr("Aisle", "מעבר"), selection: $category) {
                        Text(tr("All aisles", "כל המעברים")).tag("")
                        ForEach(cats, id: \.self) { Text($0).tag($0) }
                    }
                }
            }
            if answer.isLoading {
                HStack { ProgressView(); Text(tr("Loading popular items…", "טוענים מוצרים פופולריים…")) }
            }
            if let error = answer.error {
                Text(error).foregroundStyle(Theme.amber)
            }
            ForEach(answer.value?.items ?? []) { item in
                HStack {
                    NavigationLink { ProductScreen(barcode: item.barcode) } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("#\(item.rank) \(item.name)").lineLimit(2)
                            Text(detail(item)).font(.caption).foregroundStyle(Theme.ink2)
                        }
                    }
                    Button {
                        shop.add(barcode: item.barcode, label: item.name)
                        added.insert(item.barcode)
                    } label: {
                        Image(systemName: added.contains(item.barcode) ? "checkmark.circle.fill" : "plus.circle")
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(tr("Add to basket", "הוספה לסל"))
                }
            }
        }
        .ziondataList()
        .navigationTitle(tr("Popular items", "מוצרים פופולריים"))
        .task(id: category) {
            let path = category.isEmpty ? "api/popular?limit=100"
                : "api/popular?limit=100&category=\(category.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? category)"
            await answer.load { try await shop.api.get(path) }
        }
    }

    private func detail(_ item: PopularItem) -> String {
        var parts = [tr("\(item.stores) stores · \(item.banners) chains",
                        "\(item.stores) חנויות · \(item.banners) רשתות")]
        if let typical = item.typical {
            parts.append(tr("typical \(Format.shekels(typical))", "טיפוסי \(Format.shekels(typical))"))
        }
        if let lo = item.min, let hi = item.max {
            parts.append("\(Format.shekels(lo))–\(Format.shekels(hi))")
        }
        if let spread = item.spreadPct {
            parts.append(String(format: "%.0f%% spread", spread))
        }
        if let banner = item.cheapestBanner {
            parts.append(tr("cheapest at \(banner)", "הזול ב\(banner)"))
        }
        return parts.joined(separator: " · ")
    }
}

struct NeighbourhoodsScreen: View {
    @Environment(Shop.self) private var shop
    @State private var answer = Resource<NeighbourhoodsAnswer>()
    @State private var shapes: TownShapes?
    @State private var polygons: [MapPolygon] = []

    var body: some View {
        List {
            Section {
                Text(tr("The same 20 most popular items in every neighbourhood: median estimated basket, green cheaper, red dearer. Missing items are estimated at the national typical price; unmapped stores are left out, never guessed.",
                        "אותם 20 המוצרים הפופולריים ביותר בכל שכונה: סל משוער חציוני, ירוק זול יותר, אדום יקר יותר. מוצרים חסרים מוערכים במחיר הטיפוסי הארצי; חנויות ללא שכונה מושמטות, לא מנוחשות."))
                    .font(.caption).foregroundStyle(Theme.ink2)
                if !polygons.isEmpty {
                    ZiondataMap(items: [], polygons: polygons, initial: .israel)
                        .frame(height: 280)
                    TownLegend(lowLabel: tr("Cheaper", "זול יותר"),
                               highLabel: tr("Dearer", "יקר יותר"),
                               ramp: priceLegendRamp,
                               unshadedLabel: tr("unshaded: no compared store", "ללא הצללה: לא הושוותה חנות"))
                }
            }
            if answer.isLoading {
                HStack { ProgressView(); Text(tr("Pricing every neighbourhood…", "מתמחרים כל שכונה…")) }
            }
            if let error = answer.error {
                Text(error).foregroundStyle(Theme.amber)
            }
            if let value = answer.value, !value.ready {
                Text(value.note).foregroundStyle(Theme.ink2)
            }
            ForEach(shown) { hood in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(hood.hoodName) · \(hood.settlement)")
                    Text(detail(hood)).font(.caption).foregroundStyle(Theme.ink2)
                }
            }
        }
        .ziondataList()
        .navigationTitle(tr("Neighbourhood costs", "עלויות שכונות"))
        .task {
            await answer.load { try await shop.api.get("api/neighbourhoods?items=20", timeout: 120) }
            if shapes == nil, let loaded = try? await shop.api.get("api/geo/hoods") as Loaded<TownShapes> {
                shapes = loaded.value
            }
            rebuildPolygons()
        }
    }

    private var shown: [HoodCost] {
        let hoods = answer.value?.hoods ?? []
        return hoods.count <= 20 ? hoods : Array(hoods.prefix(15)) + Array(hoods.suffix(5))
    }

    private func detail(_ hood: HoodCost) -> String {
        var parts = [tr("median \(Format.shekels(hood.medianTotal))",
                        "חציון \(Format.shekels(hood.medianTotal))"),
                     tr("cheapest store \(Format.shekels(hood.cheapestTotal))",
                        "חנות זולה \(Format.shekels(hood.cheapestTotal))"),
                     tr("\(hood.stores) stores", "\(hood.stores) חנויות")]
        if let vs = hood.vsTypicalPct {
            parts.append(String(format: "%+.1f%%", vs))
        }
        return parts.joined(separator: " · ")
    }

    private func rebuildPolygons() {
        guard let shapes, let hoods = answer.value?.hoods, !hoods.isEmpty else { return }
        let values = Dictionary(uniqueKeysWithValues: hoods.map { ("h:\($0.hood)", $0.medianTotal) })
        polygons = shapes.polygons(values: values, selected: nil, colour: priceColour)
    }
}
