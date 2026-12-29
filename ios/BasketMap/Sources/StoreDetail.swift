import Foundation
import SwiftUI
import ZiondataKit

/// A store's address exactly as far as the chain feed states it — and
/// no further. The feed gives a street address for most stores, only a
/// town for some, and nothing for a few; a missing street is shown as
/// unknown, never filled in from the town centre or the store name.
enum StoreAddress {
    static func clean(_ text: String?) -> String? {
        guard let text else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// The street part, or nil when the feed gives none. An "address"
    /// that is only the town's own name (169 live stores) is not a
    /// street address and reads as unknown.
    static func street(address: String?, city: String?, cityEn: String? = nil) -> String? {
        guard let street = clean(address) else { return nil }
        if street == clean(city) || street == clean(cityEn) { return nil }
        return street
    }

    /// "Herzl 5, Haifa" / "הרצל 5, חיפה" when both are known; the town
    /// alone when only the town is known; nil when neither is.
    static func line(address: String?, city: String?, cityEn: String? = nil) -> String? {
        let town = AppLanguage.isHebrew ? (clean(city) ?? clean(cityEn)) : (clean(cityEn) ?? clean(city))
        let street = street(address: address, city: city, cityEn: cityEn)
        switch (street, town) {
        case let (street?, town?): return "\(street), \(town)"
        case let (street?, nil): return street
        case let (nil, town?): return town
        case (nil, nil): return nil
        }
    }
}

/// What is known about one store's place, for the detail sheet. Every
/// field is the feed's own words; unknowns stay unknown.
struct StorePlace: Identifiable {
    let id: String
    let banner: String
    let storeName: String?
    let address: String?
    let city: String?
    let cityEn: String?
    /// "street" (geocoded from the street address), "town" (only the
    /// town is known; the pin is fanned around its centre), or nil
    /// when the store has no pin at all.
    let pin: String?
    let locationHow: String?

    var street: String? { StoreAddress.street(address: address, city: city, cityEn: cityEn) }
    var town: String? {
        AppLanguage.isHebrew ? (StoreAddress.clean(city) ?? StoreAddress.clean(cityEn))
            : (StoreAddress.clean(cityEn) ?? StoreAddress.clean(city))
    }
}

/// Store detail: chain, full address and town when the feed gives them,
/// an honest unknown when it does not, what the map pin really means, and
/// a shelf search — what a product costs at this store vs typical.
struct StoreDetailView: View {
    @Environment(Shop.self) private var shop
    let place: StorePlace
    @State private var query = ""
    @State private var results = Resource<SearchResult>()
    @State private var checked = Resource<StorePrice>()
    @State private var checkedName = ""
    @State private var typedBarcode = ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text(place.banner).font(.headline)
                    if let name = StoreAddress.clean(place.storeName), name != place.banner {
                        Text(name).foregroundStyle(Theme.ink2)
                    }
                }
                Section(tr("Address", "כתובת")) {
                    if let street = place.street {
                        Text(street)
                    } else {
                        Text(tr("Street address unknown — the chain's file does not give one.",
                                "כתובת הרחוב אינה ידועה — קובץ הרשת אינו נותן אותה."))
                            .foregroundStyle(Theme.amber)
                    }
                    if let town = place.town {
                        LabeledContent(tr("Town", "יישוב"), value: town)
                    } else {
                        Text(tr("Town unknown — the chain's file does not give one.",
                                "היישוב אינו ידוע — קובץ הרשת אינו נותן אותו."))
                            .foregroundStyle(Theme.amber)
                    }
                    Text(tr("Address and town are the chain feed's own words, shown as given.",
                            "הכתובת והיישוב הם כפי שהרשת מסרה אותם, ללא שינוי."))
                        .font(.caption).foregroundStyle(Theme.ink2)
                }
                Section(tr("Map pin", "סיכה במפה")) {
                    switch place.pin {
                    case "street":
                        Text(tr("Placed on its street, geocoded from the address above.",
                                "ממוקמת ברחוב שלה, לפי הכתובת שלמעלה."))
                    case "town":
                        Text(tr("Only the town is known, so the pin sits near the town centre. It is not the shop's exact spot.",
                                "ידוע רק היישוב, ולכן הסיכה ליד מרכז היישוב. זה אינו המיקום המדויק של החנות."))
                            .foregroundStyle(Theme.amber)
                    case "unknown":
                        Text(tr("Pin meaning unknown on this screen; open the stores map to see how this store is placed.",
                                "משמעות הסיכה אינה ידועה במסך זה; פתחו את מפת החנויות כדי לראות איך החנות ממוקמת."))
                            .foregroundStyle(Theme.amber)
                    default:
                        Text(tr("No pin: this store's town could not be placed, so it is not shown on the map.",
                                "אין סיכה: לא ניתן למקם את יישוב החנות, ולכן היא אינה מופיעה במפה."))
                            .foregroundStyle(Theme.amber)
                    }
                    if let how = StoreAddress.clean(place.locationHow) {
                        Text(how).font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
                Section(tr("Prices at this store", "מחירים בחנות זו")) {
                    // One tap for anything already in the basket, and a
                    // typed barcode for anything else on the shelf.
                    ForEach(shop.basket.items) { line in
                        if let code = line.barcodes.first {
                            Button(line.label) {
                                Task { await check(barcode: String(code), name: line.label) }
                            }
                            .lineLimit(1)
                        }
                    }
                    HStack {
                        TextField(tr("Barcode", "ברקוד"), text: $typedBarcode).keyboardType(.numberPad)
                        Button(tr("Check", "בדיקה")) {
                            if let code = SearchScreen.barcode(in: typedBarcode) {
                                Task { await check(barcode: code, name: code) }
                            }
                        }
                        .disabled(SearchScreen.barcode(in: typedBarcode) == nil || checked.isLoading)
                    }
                    TextField(tr("Search this store's shelf, e.g. milk or חלב", "חיפוש במדף החנות, למשל חלב"), text: $query)
                    if let error = results.error {
                        Text(SearchScreen.friendly(error)).font(.caption).foregroundStyle(Theme.amber)
                    }
                    if results.isLoading { ProgressView() }
                    ForEach(results.value?.results ?? []) { item in
                        Button { Task { await check(item) } } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(item.name).foregroundStyle(Theme.ink)
                                if let typical = item.typical {
                                    Text(tr("typical \(Format.shekels(typical))", "טיפוסי \(Format.shekels(typical))"))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                        }
                    }
                    if checked.isLoading { ProgressView() }
                    if let error = checked.error {
                        Text(SearchScreen.friendly(error)).font(.caption).foregroundStyle(Theme.amber)
                    }
                    if let price = checked.value {
                        if price.found, let here = price.price {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(checkedName).font(.headline)
                                HStack {
                                    Text(Format.shekels(here)).font(.title3.weight(.bold)).foregroundStyle(Theme.green)
                                    if let typical = price.typical {
                                        Text(tr("typical \(Format.shekels(typical))", "טיפוסי \(Format.shekels(typical))"))
                                            .foregroundStyle(Theme.ink2)
                                    }
                                }
                                if let rank = price.rank, let of = price.of {
                                    Text(tr("Cheapest-store rank \(rank) of \(of) stores listing it.",
                                            "דירוג \(rank) מתוך \(of) חנויות שמוכרות אותו."))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                                if let town = price.townCheapest {
                                    Text(tr("Cheapest in this town: \(Format.shekels(town))",
                                            "הזול ביותר ביישוב: \(Format.shekels(town))"))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                                Text(PriceAge.text(iso: price.pricesAsOf))
                                    .font(.caption).foregroundStyle(Theme.amber)
                                if price.source == "catalogue" {
                                    Text(tr("From the collected catalogue; full store-by-store prices not collected yet.",
                                            "מהקטלוג שנאסף; מחירים מלאים לפי חנות טרם נאספו."))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                        } else {
                            Text(tr("\(checkedName) is not listed at this store in the collected prices.",
                                    "\(checkedName) אינו מופיע בחנות זו במחירים שנאספו."))
                                .foregroundStyle(Theme.amber)
                        }
                    }
                }
            }
            .task(id: query) {
                let term = query.trimmingCharacters(in: .whitespaces)
                guard term.count >= 2 else { results.clear(); return }
                try? await Task.sleep(for: .milliseconds(450))
                if Task.isCancelled { return }
                results.clear()
                await results.load { try await shop.api.get("api/search", query: ["q": term, "limit": "20"]) }
            }
            .ziondataList()
            .navigationTitle(tr("Store", "חנות"))
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    private func check(_ item: SearchItem) async {
        await check(barcode: item.barcode, name: item.name)
    }

    private func check(barcode: String, name: String) async {
        checkedName = name
        checked.clear()
        await checked.load {
            try await shop.api.get("api/stores/\(place.id)/price", query: ["barcode": barcode])
        }
    }
}

/// Ramp legend naming the scale ends and what grey means.
/// What grey means differs per map (no stores on the stores map,
/// no compared store on the basket map), so each caller states
/// its own. Swatches are solid, exactly as shaded on the map.
struct TownLegend: View {
    let lowLabel: String
    let highLabel: String
    let ramp: [UInt32]
    let noDataLabel: String

    var body: some View {
        // Two rows: ramp on top, grey meaning below. One row was
        // wider than the map at normal text size, so the legend
        // overlapped the Cool toggle and the map's legal line and
        // its last label truncated.
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(lowLabel).font(.caption2)
                HStack(spacing: 0) {
                    ForEach(Array(ramp.enumerated()), id: \.offset) { _, colour in
                        Rectangle().fill(Color(hex: colour)).frame(width: 18, height: 8)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 2))
                Text(highLabel).font(.caption2)
            }
            HStack(spacing: 4) {
                Rectangle().fill(Color(hex: HeatRamp.noData))
                    .frame(width: 12, height: 8)
                    .clipShape(RoundedRectangle(cornerRadius: 2))
                Text(noDataLabel).font(.caption2).foregroundStyle(Theme.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(Theme.surface.opacity(0.9), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Colour scale from \(lowLabel) to \(highLabel). \(noDataLabel).",
                               "סולם צבעים מ־\(lowLabel) עד \(highLabel). \(noDataLabel)."))
    }
}
