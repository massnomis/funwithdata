import SwiftUI
import ZiondataKit

/// Bus2's menu, in the family pattern (see ZiondataKit/Menu.swift):
/// tabs are Live map, Plan trip, Stops, Lines and More. Delays used to
/// be the fifth tab; it is now the first row of More, under "Right
/// now", so every app ends with the same More tab and the saved and
/// data screens have a named home instead of hiding inside other tabs.
enum BusMenu {
    /// Attribution shown under "About this data". Credit only: the
    /// cross-check runs server-side, so no API key ships in the client.
    static var liveArrivalsCredit: String {
        tr("Live arrivals cross-check: israel-public-transport-api by Benyamin Ginzburg",
           "בדיקת הגעות חיות: israel-public-transport-api מאת Benyamin Ginzburg")
    }

    static var categories: [MenuCategory] {
        [
            MenuCategory(
                id: "now", title: tr("Right now", "עכשיו"),
                detail: tr("What is going wrong, and what is around you.",
                           "מה משתבש, ומה יש סביבכם."),
                items: [
                    MenuItem(id: "delays", title: tr("Delays", "עיכובים"),
                             detail: tr("Late and unusual buses, and lines whose route changed.",
                                        "אוטובוסים באיחור וחריגים, וקווים שהמסלול שלהם השתנה."),
                             symbol: "exclamationmark.triangle"),
                    MenuItem(id: "near", title: tr("Stops near me", "תחנות לידי"),
                             detail: tr("The closest stops and the buses around them. Uses your location only for this.",
                                        "התחנות הקרובות והאוטובוסים סביבן. המיקום משמש רק לזה."),
                             symbol: "location.circle"),
                ]),
            MenuCategory(
                id: "explore", title: tr("Plan & explore", "תכנון וגילוי"),
                detail: tr("Where service is densest, and racing two trips.",
                           "איפה השירות צפוף ביותר, ומרוץ בין שתי נסיעות."),
                items: [
                    MenuItem(id: "corridors", title: tr("Busy corridors", "מסדרונות עמוסים"),
                             detail: tr("Morning frequency, lines and direction on the busiest stretches, ranked on a map.",
                                        "תדירות בוקר, קווים וכיוון בקטעים העמוסים ביותר, מדורגים על מפה."),
                             symbol: "chart.bar.fill"),
                    MenuItem(id: "race", title: tr("Race two trips", "מרוץ בין שתי נסיעות"),
                             detail: tr("Two trips, judged by who arrives first.",
                                        "שתי נסיעות, לפי מי מגיע ראשון."),
                             symbol: "flag.checkered"),
                ]),
            MenuCategory(
                id: "saved", title: tr("Saved", "שמורים"),
                detail: tr("Stops and lines you starred, kept on this phone.",
                           "תחנות וקווים שסימנתם בכוכב, נשמרים בטלפון הזה."),
                items: [
                    MenuItem(id: "saved-stops", title: tr("Saved stops", "תחנות שמורות"),
                             detail: tr("Your starred stops, in the Stops tab.",
                                        "התחנות המסומנות שלכם, בלשונית תחנות."),
                             symbol: "star"),
                    MenuItem(id: "saved-lines", title: tr("Saved lines", "קווים שמורים"),
                             detail: tr("Your starred lines, in the Lines tab.",
                                        "הקווים המסומנים שלכם, בלשונית קווים."),
                             symbol: "star.leadinghalf.filled"),
                ]),
            MenuCategory(
                id: "map", title: tr("Map options", "אפשרויות מפה"),
                items: [
                    MenuItem(id: "cool", title: tr("Cool 3D map", "מפה תלת־ממדית"),
                             detail: tr("Pitched 3D at city zoom, flat at country zoom.",
                                        "מפה מוטה בתלת־ממד בזום עירוני, שטוחה בזום ארצי."),
                             symbol: "cube"),
                ]),
            MenuCategory(
                id: "data", title: tr("About this data", "על הנתונים"),
                detail: tr("Live positions come from the bus operators' feed. A bus pin is where the bus last reported, not where it is this second; the map says how old positions typically are.",
                           "המיקומים החיים מגיעים מהמפעילים. סיכת אוטובוס היא המקום האחרון שדווח, לא המקום ברגע זה; המפה מציינת בני כמה המיקומים בדרך כלל."),
                items: [
                    MenuItem(id: "website", title: tr("Open bus2.ziondata.link", "פתיחת bus2.ziondata.link"),
                             detail: tr("The full website this app follows.",
                                        "האתר המלא שהאפליקציה עוקבת אחריו."),
                             symbol: "safari"),
                ]),
        ]
    }
}

struct MoreScreen: View {
    @Environment(Buses.self) private var buses
    @Binding var screen: Screen
    /// Screenshot aid: `-tab alerts` (the old Delays tab) and
    /// `-screen delays` open that page straight away.
    @State private var path: [String] =
        Launch.value("screen").map { [$0] }
        ?? (["alerts", "delays"].contains(Launch.value("tab") ?? "") ? ["delays"] : [])

    var body: some View {
        NavigationStack(path: $path) {
            List {
                ForEach(BusMenu.categories) { category in
                    MenuSection(category) {
                        ForEach(category.items) { item in
                            row(item)
                        }
                        if category.id == "map" {
                            VehicleMenuToggles()
                        }
                        if category.id == "data" {
                            feedRows
                            Text(BusMenu.liveArrivalsCredit)
                                .font(.footnote).foregroundStyle(Theme.ink2)
                        }
                    }
                }
                Section { BuildStampFooter() }
            }
            .ziondataList()
            .navigationTitle(tr("More", "עוד"))
            .navigationDestination(for: String.self) { id in
                switch id {
                case "near": NearScreen()
                case "corridors": CorridorsScreen()
                case "race": RaceScreen()
                default: AlertsScreen(embedded: true)
                }
            }
        }
        .task { await buses.loadStatus() }
    }

    @ViewBuilder
    private func row(_ item: MenuItem) -> some View {
        switch item.id {
        case "saved-stops":
            Button { screen = .stops } label: { MenuRow(item) }
                .accessibilityHint(tr("Opens the Stops tab", "פותח את לשונית תחנות"))
        case "saved-lines":
            Button { screen = .lines } label: { MenuRow(item) }
                .accessibilityHint(tr("Opens the Lines tab", "פותח את לשונית קווים"))
        case "cool":
            CoolMapMenuToggle()
        case "website":
            Link(destination: URL(string: "https://bus2.ziondata.link")!) { MenuRow(item) }
                .accessibilityHint(tr("Opens the website in Safari", "פותח את האתר בספארי"))
        default:
            NavigationLink(value: item.id) { MenuRow(item) }
        }
    }

    /// The feed's own state, in the open: when it falls behind, the
    /// map and Delays say so, and here is the same fact in one place.
    @ViewBuilder
    private var feedRows: some View {
        if let warning = buses.feedWarning {
            Label(warning, systemImage: "exclamationmark.triangle")
                .font(.footnote).foregroundStyle(Theme.amber)
        } else if let status = buses.status.value {
            LabeledContent(tr("Newest bus report", "דיווח האוטובוס האחרון"),
                           value: Format.clock(status.feedNewestPing))
        } else if let error = buses.status.error {
            Text(error).font(.footnote).foregroundStyle(Theme.amber)
        }
    }
}
