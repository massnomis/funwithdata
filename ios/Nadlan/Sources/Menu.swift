import SwiftUI
import ZiondataKit

/// Nadlan's menu, in the family pattern (see ZiondataKit/Menu.swift):
/// tabs are Map & towns, Rankings, Estimate a home price, Hot streets and More,
/// using the same plain names as the nadlan2 website navigation.
/// More leads with the pro-analyst tools (Analyse / Compare /
/// Watch) so they are discoverable without scrolling; the
/// Explore rows duplicate the tab bar, so they sit collapsed
/// below them instead of pushing the analyst tools off screen.
/// About used to be a tab; it is now under
/// "Data & method" in More, beside the map option and the
/// websites, so the tab bar is only the things a visitor came to
/// do plus the same More every app ends with.
/// The plain screen names used by the nadlan2 website navigation
/// (Map & towns, Rankings, Estimate a home price, Hot streets, About the data).
/// Tabs and menu rows both read from here so the app and the web
/// cannot drift apart.
enum NadlanMenuNames {
    static let map = tr("Map & towns", "מפה ויישובים")
    static let rankings = tr("Town rankings", "דירוג")
    static let estimate = tr("Estimate a home price", "הערכת מחיר דירה")
    static let hot = tr("Hot streets", "רחובות חמים")
    static let about = tr("About the data", "אודות הנתונים")
    static let more = tr("More", "עוד")
}

enum NadlanMenu {
    static var categories: [MenuCategory] {
        [
            MenuCategory(
                id: "analyse", title: tr("Analyse", "ניתוח"),
                detail: tr("Pro-analyst tools over the same closed-deal snapshot. Every figure shows its source, period and sales count.",
                           "כלי ניתוח מקצועיים על אותם נתוני עסקאות סגורות. כל נתון מראה מקור, תקופה ומספר מכירות."),
                items: [
                    MenuItem(id: "calculator", title: tr("Deal calculator", "מחשבון עסקה"),
                             detail: tr("Cap rate, cashflow, cash-on-cash, IRR, break-evens and a rent × rate sensitivity grid from your own assumptions.",
                                        "שיעור היוון, תזרים, תשואה על מזומן, IRR, נקודות איזון ורשת רגישות שכירות × ריבית מההנחות שלכם."),
                             symbol: "function"),
                    MenuItem(id: "comps", title: tr("Comparables", "מכירות דומות"),
                             detail: tr("Town, room-size and neighbourhood medians with sales counts, adjusted by percents you set in the open.",
                                        "חציוני יישוב, גודל חדרים ושכונה עם מספרי מכירות, מותאמים באחוזים שאתם קובעים בגלוי."),
                             symbol: "square.grid.2x2"),
                    MenuItem(id: "yield", title: tr("Yield", "תשואה"),
                             detail: tr("Gross yield by town and neighbourhood, solid green for high, solid red for low, ranked only with enough sales.",
                                        "תשואה גולמית לפי יישוב ושכונה, ירוק מלא לגבוה, אדום מלא לנמוך, מדורג רק עם מספיק מכירות."),
                             symbol: "percent"),
                    MenuItem(id: "momentum", title: tr("Momentum", "מומנטום"),
                             detail: tr("Median price and sales-volume change over 1, 3 and 5 years, plus recent quarters. History, not a forecast.",
                                        "שינוי מחיר חציוני ונפח מכירות על פני שנה, 3 ו־5 שנים, ורבעונים אחרונים. היסטוריה, לא תחזית."),
                             symbol: "chart.line.uptrend.xyaxis"),
                    MenuItem(id: "risk", title: tr("Risk card", "כרטיס סיכון"),
                             detail: tr("What the data shows about a town, and what is unknown or not shown yet, with why.",
                                        "מה הנתונים מראים על יישוב, ומה לא ידוע או לא מוצג עדיין, עם הסיבה."),
                             symbol: "exclamationmark.shield"),
                ]),
            MenuCategory(
                id: "compare", title: tr("Compare", "השוואה"),
                items: [
                    MenuItem(id: "scenario", title: tr("Scenario compare", "השוואת תרחישים"),
                             detail: tr("Two to four towns side by side under shared mortgage assumptions, plus buy vs rent in the calculator.",
                                        "שניים עד ארבעה יישובים זה לצד זה תחת הנחות משכנתה משותפות, וקנייה מול שכירות במחשבון."),
                             symbol: "arrow.left.arrow.right"),
                ]),
            MenuCategory(
                id: "watch", title: tr("Watch", "מעקב"),
                items: [
                    MenuItem(id: "watchlist", title: tr("Watchlist", "רשימת מעקב"),
                             detail: tr("Towns saved on this phone only, checked against the snapshot on open, with CSV export.",
                                        "יישובים שנשמרים בטלפון הזה בלבד, נבדקים מול הנתונים בפתיחה, עם ייצוא CSV."),
                             symbol: "eye"),
                ]),
            MenuCategory(
                id: "explore", title: tr("Explore prices", "גילוי מחירים"),
                detail: tr("The main screens, also on the tab bar below — collapsed here so the analyst tools come first.",
                           "המסכים הראשיים, גם בשורת הלשוניות למטה — מכווצים כאן כדי שכלי הניתוח יבואו קודם."),
                items: [
                    MenuItem(id: "map", title: NadlanMenuNames.map,
                             detail: tr("Towns and neighbourhoods shaded by median price per square metre.",
                                        "יישובים ושכונות צבועים לפי מחיר חציוני למ\"ר."),
                             symbol: "map"),
                    MenuItem(id: "rankings", title: NadlanMenuNames.rankings,
                             detail: tr("Towns ranked by price, rise, rent or yield. Only towns with enough sales are ranked.",
                                        "יישובים מדורגים לפי מחיר, עלייה, שכירות או תשואה. רק יישובים עם מספיק מכירות מדורגים."),
                             symbol: "list.number"),
                    MenuItem(id: "estimate", title: NadlanMenuNames.estimate,
                             detail: tr("A rough price from the town median, size, age and new-build adjustment. Not a valuation.",
                                        "מחיר גס מהחציון היישובי, גודל, גיל והתאמת בנייה חדשה. לא הערכת שווי."),
                             symbol: "house"),
                    MenuItem(id: "hot", title: NadlanMenuNames.hot,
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
                    MenuItem(id: "about", title: NadlanMenuNames.about,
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

    /// Explore duplicates the tab bar, so it starts collapsed:
    /// Analyse / Compare / Watch are what More is for, and they
    /// must be visible without scrolling past tab duplicates.
    @State private var exploreExpanded = false

    var body: some View {
        NavigationStack(path: $path) {
            List {
                ForEach(NadlanMenu.categories) { category in
                    if category.id == "explore" {
                        Section {
                            DisclosureGroup(isExpanded: $exploreExpanded) {
                                ForEach(category.items) { item in
                                    row(item)
                                }
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(category.title)
                                        .font(.body.weight(.semibold))
                                        .foregroundStyle(Theme.ink)
                                    if let detail = category.detail {
                                        Text(detail).font(.caption)
                                            .foregroundStyle(Theme.ink2)
                                    }
                                }
                            }
                            .accessibilityHint(tr("Shows the main screens, which are also on the tab bar",
                                                  "מציג את המסכים הראשיים, שנמצאים גם בשורת הלשוניות"))
                        }
                    } else {
                        MenuSection(category) {
                            ForEach(category.items) { item in
                                row(item)
                            }
                        }
                    }
                }
                Section { BuildStampFooter() }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
            .navigationTitle(NadlanMenuNames.more)
            .navigationDestination(for: String.self) { id in
                // Tab destinations (map/rankings/estimate/hot)
                // switch tabs in `row` and never land here.
                switch id {
                case "calculator": DealCalculatorScreen(snapshot: snapshot)
                case "comps": CompsScreen(snapshot: snapshot)
                case "yield": YieldScreen(snapshot: snapshot)
                case "momentum": MomentumScreen(snapshot: snapshot)
                case "risk": RiskScreen(snapshot: snapshot)
                case "scenario": ScenarioScreen(snapshot: snapshot)
                case "watchlist": WatchlistScreen(snapshot: snapshot)
                case "about": AboutScreen(snapshot: snapshot, embedded: true)
                default:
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
