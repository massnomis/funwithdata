import SwiftUI
import ZiondataKit

/// Vehicle details by license plate, matching the bus2 website
/// (bus-map-prototype PR #55): the server joins the live plate to the
/// Ministry of Transport bus-fleet registry and sends vehicle_plate,
/// vehicle_year, vehicle_country, vehicle_flag, vehicle_propulsion,
/// vehicle_seats, vehicle_accessible and vehicle_urban. Every field is
/// optional; unknown stays unknown and is never guessed on the phone.
/// ♿ is claimed only when the payload says accessible (urban buses);
/// intercity arrives as nil, not false.
enum VehicleRules {
    /// "electric" / "diesel" for the known kinds, the raw text for
    /// anything else (e.g. CNG in Hebrew), nil when unknown. Same
    /// normalisation as the website's vehiclePropulsionKind.
    static func propulsionKind(_ value: String?) -> String? {
        let text = (value ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if text.isEmpty { return nil }
        if text.hasPrefix("electric") || text.contains("חשמל") { return "electric" }
        if text.hasPrefix("diesel") || text.contains("דיזל") { return "diesel" }
        return text
    }

    /// AND-combinable filters, as on the web. A bus with unknown
    /// accessibility/propulsion does not match a filter that is on:
    /// unknown is not a match.
    static func matches(_ bus: Bus, accessibleOnly: Bool, electricOnly: Bool) -> Bool {
        if accessibleOnly && bus.vehicleAccessible != true { return false }
        if electricOnly && propulsionKind(bus.vehiclePropulsion) != "electric" { return false }
        return true
    }

    /// One clean detail line, as parts. The plate always shows when
    /// known; year/country/accessible/propulsion/seats only with
    /// details on. A flag never appears without its country name.
    static func detailParts(_ bus: Bus, detailsOn: Bool = true) -> [String] {
        var parts: [String] = []
        if let plate = cleaned(bus.vehiclePlate) { parts.append(plate) }
        guard detailsOn else { return parts }
        if let year = bus.vehicleYear { parts.append("\(year)") }
        if let country = cleaned(bus.vehicleCountry) {
            if let flag = cleaned(bus.vehicleFlag) {
                parts.append("\(flag) \(country)")
            } else {
                parts.append(country)
            }
        }
        if bus.vehicleAccessible == true {
            parts.append(tr("♿ accessible", "♿ נגיש"))
        }
        switch propulsionKind(bus.vehiclePropulsion) {
        case "electric": parts.append(tr("⚡ electric", "⚡ חשמלי"))
        case "diesel": parts.append(tr("diesel", "דיזל"))
        case .some: if let raw = cleaned(bus.vehiclePropulsion) { parts.append(raw) }
        case nil: break
        }
        if let seats = bus.vehicleSeats {
            parts.append(tr("\(seats) seats", "\(seats) מושבים"))
        }
        return parts
    }

    static func detailLine(_ bus: Bus, detailsOn: Bool = true) -> String? {
        let parts = detailParts(bus, detailsOn: detailsOn)
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private static func cleaned(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

/// The three persisted vehicle toggles, shared by the live map and the
/// More tab's Map options, as on the website's Layers sheet: vehicle
/// details on by default, the two filters off.
enum VehiclePrefs {
    static let detailsKey = "busVehicleDetails"
    static let accessibleKey = "busAccessibleOnly"
    static let electricKey = "busElectricOnly"
}

/// The toggles as menu rows (More → Map options), in the family
/// pattern of CoolMapMenuToggle.
struct VehicleMenuToggles: View {
    @AppStorage(VehiclePrefs.detailsKey) private var details = true
    @AppStorage(VehiclePrefs.accessibleKey) private var accessibleOnly = false
    @AppStorage(VehiclePrefs.electricKey) private var electricOnly = false

    var body: some View {
        Toggle(isOn: $details) {
            MenuRow(title: tr("Vehicle details", "פרטי רכב"),
                    detail: tr("Year, country of manufacture, ♿, propulsion and seats in a bus's details, by license plate.",
                               "שנה, ארץ ייצור, ♿, הנעה ומושבים בפרטי האוטובוס, לפי מספר הרישוי."),
                    symbol: "bus")
        }
        Toggle(isOn: $accessibleOnly) {
            MenuRow(title: tr("♿ Accessible only", "♿ נגיש בלבד"),
                    detail: tr("Show only wheelchair-accessible buses on the live map. Buses with unknown accessibility are hidden.",
                               "הצגת אוטובוסים נגישים לכיסאות גלגלים בלבד במפה החיה. אוטובוסים שנגישותם לא ידועה מוסתרים."),
                    symbol: "figure.roll")
        }
        Toggle(isOn: $electricOnly) {
            MenuRow(title: tr("⚡ Electric only", "⚡ חשמלי בלבד"),
                    detail: tr("Show only electric buses on the live map. Buses with unknown propulsion are hidden.",
                               "הצגת אוטובוסים חשמליים בלבד במפה החיה. אוטובוסים שהנעתם לא ידועה מוסתרים."),
                    symbol: "bolt")
        }
    }
}
