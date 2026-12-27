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

/// Store detail: full address and town when the feed gives them, an
/// honest unknown when it does not, and what the map pin really means.
struct StoreDetailView: View {
    let place: StorePlace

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
                    default:
                        Text(tr("No pin: this store's town could not be placed, so it is not shown on the map.",
                                "אין סיכה: לא ניתן למקם את יישוב החנות, ולכן היא אינה מופיעה במפה."))
                            .foregroundStyle(Theme.amber)
                    }
                    if let how = StoreAddress.clean(place.locationHow) {
                        Text(how).font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
            }
            .ziondataList()
            .navigationTitle(tr("Store", "חנות"))
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

/// Ramp legend naming the scale ends and what unshaded means, as OG.
/// What unshaded means differs per map (no stores on the stores map, no
/// compared store on the basket map), so each caller states its own.
struct TownLegend: View {
    let lowLabel: String
    let highLabel: String
    let ramp: [UInt32]
    let unshadedLabel: String

    var body: some View {
        HStack(spacing: 6) {
            Text(lowLabel).font(.caption2)
            HStack(spacing: 0) {
                ForEach(Array(ramp.enumerated()), id: \.offset) { _, colour in
                    Rectangle().fill(Color(hex: colour).opacity(0.85)).frame(width: 18, height: 8)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 2))
            Text(highLabel).font(.caption2)
            Text("· \(unshadedLabel)")
                .font(.caption2).foregroundStyle(Theme.ink2)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(Theme.surface.opacity(0.9), in: RoundedRectangle(cornerRadius: 8))
    }
}
