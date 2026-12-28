import SwiftUI
import ZiondataKit

/// Nadlan's menu, in the family pattern (see ZiondataKit/Menu.swift):
/// tabs are Price map, Rankings, Estimate, Hot streets and More.
/// About used to be a tab; it is now under "Data & method" in
/// More, beside the map option and the websites, so the tab bar
/// is only the things a visitor came to do plus the same More
/// every app ends with.
enum NadlanMenu {
    static var categories: [MenuCategory] {
        [
            MenuCategory(
                id: "explore", title: tr("Explore prices", "גילוי מחירים"),
                detail: tr("The main screens, also on the tab bar.",
                           "המסכים הראשיים, גם בשורת הלשוניות."),
                items: [
                    MenuItem(id: "map", title: tr("Price map", "מפת מחירים"),
                             detail: tr("Towns and neighbourhoods shaded by median price per square metre.",
                                        "יישובים ושכונות צבועים לפי מחיר חציוני למ\"ר."),
                             symbol: "map"),
                    MenuItem(id: "rankings", title: tr("Rankings", "דירוג"),
                             detail: tr("Towns ranked by price, rise, rent or yield. Only towns with enough sales are ranked.",
                                        "יישובים מדורגים לפי מחיר, עלייה, שכירות או תשואה. רק יישובים עם מספיק מכירות מדורגים."),
                             symbol: "list.number"),
                    MenuItem(id: "estimate", title: tr("Estimate a flat", "הערכת מחיר דירה"),
                             detail: tr("A rough price from the town median, size, age and new-build adjustment. Not a valuation.",
                                        "מחיר גס מהחציון היישובי, גודל, גיל והתאמת בנייה חדשה. לא הערכת שווי."),
                             symbol: "house"),
                    MenuItem(id: "hot", title: tr("Hot streets", "רחובות חמים"),
                             detail: tr("The dearest streets and sexy neighbourhoods of a town, solid green to red, every colour with its figure and sales count.",
                                        "הרחובות והשכונות היקרים ביותר ביישוב, ירוק מלא עד אדום, כל צבע עם הנתון ומספר המכירות שלו."),
                             symbol: "flame"),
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
                id: "data", title: tr("Data & method", "נתונים ושיטה"),
                detail: tr("Where the figures come from, when they stop, and which towns are left unranked and why.",
                           "מאיפה הנתונים, עד מתי הם מגיעים, ואילו יישובים נשארים בלי דירוג ולמה."),
                items: [
                    MenuItem(id: "about", title: tr("About the data", "אודות הנתונים"),
                             detail: tr("Snapshot date, reliability rules, the price model, and sources.",
                                        "תאריך תמונת־המצב, כללי אמינות, מודל המחירים ומקורות."),
                             symbol: "info.circle"),
                    MenuItem(id: "website", title: tr("Open nadlan2.ziondata.link", "פתיחת nadlan2.ziondata.link"),
                             detail: tr("The website this app's bundled data comes from.",
                                        "האתר שממנו מגיעים הנתונים בחבילת האפליקציה."),
                             symbol: "safari"),
                ]),
        ]
    }
}

struct MoreScreen: View {
    let snapshot: Snapshot
    @Binding var screen: Screen
    /// Screenshot aid: `-tab about` (the old About tab) and
    /// `-screen about` open that page straight away.
    @State private var path: [String] =
        Launch.value("screen").map { [$0] }
        ?? (Launch.value("tab") == "about" ? ["about"] : [])

    var body: some View {
        NavigationStack(path: $path) {
            List {
                ForEach(NadlanMenu.categories) { category in
                    MenuSection(category) {
                        ForEach(category.items) { item in
                            row(item)
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
            .navigationTitle(tr("More", "עוד"))
            .navigationDestination(for: String.self) { id in
                // Only About pushes from More; tab destinations
                // (map/rankings/estimate/hot) switch tabs in
                // `row` and never land here as About.
                if id == "about" {
                    AboutScreen(snapshot: snapshot, embedded: true)
                } else {
                    EmptyState(tr("Not here", "לא כאן"), symbol: "questionmark.circle",
                               message: tr("That screen lives on its own tab.",
                                           "המסך הזה חי בלשונית משלו."))
                }
            }
        }
    }

    @ViewBuilder
    private func row(_ item: MenuItem) -> some View {
        switch item.id {
        case "map", "rankings", "estimate", "hot":
            Button {
                screen = Screen(rawValue: item.id) ?? .map
            } label: { MenuRow(item) }
            .accessibilityHint(tr("Opens that tab", "פותח את הלשונית הזו"))
        case "cool":
            CoolMapMenuToggle()
        case "website":
            Link(destination: URL(string: "https://nadlan2.ziondata.link")!) { MenuRow(item) }
                .accessibilityHint(tr("Opens the website in Safari", "פותח את האתר בספארי"))
        default:
            NavigationLink(value: item.id) { MenuRow(item) }
        }
    }
}
