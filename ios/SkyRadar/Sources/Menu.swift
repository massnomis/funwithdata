import SwiftUI
import ZiondataKit

/// SkyRadar's menu, in the family pattern (see ZiondataKit/Menu.swift):
/// tabs are Live map, Ben Gurion, Airlines and More. Numbers used to
/// be the fourth tab; it is now under "Statistics" in More, beside
/// the live-updates and map options and the sources, so the tab bar
/// is the live picture plus the same More every app ends with.
enum SkyMenu {
    static var categories: [MenuCategory] {
        [
            MenuCategory(
                id: "statistics", title: tr("Statistics", "סטטיסטיקה"),
                detail: tr("Counts and charts behind the live map.",
                           "מספרים וגרפים מאחורי המפה החיה."),
                items: [
                    MenuItem(id: "numbers", title: tr("Numbers", "נתונים"),
                             detail: tr("Aircraft worldwide and Israeli, altitude, operators and low descents at Ben Gurion.",
                                        "מטוסים בעולם ובישראל, גובה, מפעילים והנמכות נמוכות בנתב\"ג."),
                             symbol: "chart.bar"),
                ]),
            MenuCategory(
                id: "options", title: tr("Options", "אפשרויות"),
                items: [
                    MenuItem(id: "pause", title: tr("Pause live updates", "השהיית עדכונים חיים"),
                             detail: tr("Freeze the live picture. The Pause button on the map does the same.",
                                        "הקפאת התמונה החיה. כפתור ההשהיה במפה עושה את אותו דבר."),
                             symbol: "pause.circle"),
                    MenuItem(id: "cool", title: tr("Cool 3D map", "מפה תלת־ממדית"),
                             detail: tr("Pitched 3D at city zoom, flat at country zoom.",
                                        "מפה מוטה בתלת־ממד בזום עירוני, שטוחה בזום ארצי."),
                             symbol: "cube"),
                ]),
            MenuCategory(
                id: "sources", title: tr("Sources & websites", "מקורות ואתרים"),
                detail: tr("Live positions and the worldwide snapshot are different feeds with different ages; each screen says which it is showing.",
                           "המיקומים החיים והתמונה העולמית הם מקורות שונים עם גיל שונה; כל מסך מציין מה הוא מציג."),
                items: [
                    MenuItem(id: "sources", title: tr("Sources", "מקורות"),
                             detail: tr("Who provides positions, aircraft, routes and times.",
                                        "מי מספק מיקומים, מטוסים, מסלולים וזמנים."),
                             symbol: "info.circle"),
                    MenuItem(id: "planes-site", title: tr("Open planes.ziondata.link", "פתיחת planes.ziondata.link"),
                             detail: tr("The live sky website this app follows.",
                                        "אתר השמיים החי שהאפליקציה עוקבת אחריו."),
                             symbol: "safari"),
                    MenuItem(id: "flights-site", title: tr("Open flights.ziondata.link", "פתיחת flights.ziondata.link"),
                             detail: tr("Israeli-airline progress and the Ben Gurion board on the web.",
                                        "התקדמות חברות ישראליות ולוח נתב\"ג באתר."),
                             symbol: "safari"),
                ]),
        ]
    }
}

struct MoreScreen: View {
    @Environment(Radar.self) private var radar
    /// Screenshot aid: `-tab numbers` (the old Numbers tab) and
    /// `-screen numbers` open that page straight away.
    @State private var path: [String] =
        Launch.value("screen").map { [$0] }
        ?? (["numbers", "charts"].contains(Launch.value("tab") ?? "") ? ["numbers"] : [])

    var body: some View {
        @Bindable var radar = radar
        NavigationStack(path: $path) {
            List {
                ForEach(SkyMenu.categories) { category in
                    MenuSection(category) {
                        ForEach(category.items) { item in
                            row(item, radar: radar)
                        }
                    }
                }
                Section { BuildStampFooter() }
            }
            .ziondataList()
            .navigationTitle(tr("More", "עוד"))
            .navigationDestination(for: String.self) { id in
                if id == "sources" {
                    SourcesScreen()
                } else {
                    ChartsScreen(embedded: true)
                }
            }
        }
    }

    @ViewBuilder
    private func row(_ item: MenuItem, radar: Radar) -> some View {
        switch item.id {
        case "pause":
            Toggle(isOn: Binding(get: { radar.paused },
                                 set: { radar.paused = $0
                                        if !$0 { Task { await radar.loadLive() } } })) {
                MenuRow(item)
            }
            .accessibilityHint(tr("Freezes or resumes the live picture",
                                  "מקפיא או מחדש את התמונה החיה"))
        case "cool":
            CoolMapMenuToggle()
        case "planes-site":
            Link(destination: URL(string: "https://planes.ziondata.link")!) { MenuRow(item) }
                .accessibilityHint(tr("Opens the website in Safari", "פותח את האתר בספארי"))
        case "flights-site":
            Link(destination: URL(string: "https://flights.ziondata.link")!) { MenuRow(item) }
                .accessibilityHint(tr("Opens the website in Safari", "פותח את האתר בספארי"))
        default:
            NavigationLink(value: item.id) { MenuRow(item) }
        }
    }
}

/// The attribution that used to live only at the bottom of Numbers,
/// now reachable by name. Numbers keeps its copy too.
struct SourcesScreen: View {
    var body: some View {
        List {
            MenuSection(title: tr("Live positions", "מיקומים חיים")) {
                Text(tr("Live positions: adsb.lol. Worldwide snapshot (not live, every 15 minutes): OpenSky Network.",
                        "מיקומים חיים: adsb.lol. תמונה עולמית (לא חי, כל 15 דקות): OpenSky Network."))
                Link("adsb.lol", destination: URL(string: "https://adsb.lol")!)
                Link("OpenSky Network", destination: URL(string: "https://opensky-network.org")!)
            }
            MenuSection(title: tr("Aircraft, routes and times", "מטוסים, מסלולים וזמנים")) {
                Text(tr("Aircraft: ADS-B Exchange, airport-data.com. Routes: adsbdb. Times: Israel Airports Authority. Map © OpenStreetMap contributors.",
                        "מטוסים: ADS-B Exchange, airport-data.com. מסלולים: adsbdb. זמנים: רשות שדות התעופה. מפה © תורמי OpenStreetMap."))
                Link(tr("All projects", "כל הפרויקטים"),
                     destination: URL(string: "https://ziondata.link/")!)
            }
        }
        .ziondataList()
        .navigationTitle(tr("Sources", "מקורות"))
    }
}
