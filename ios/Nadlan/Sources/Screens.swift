import SwiftUI
import ZiondataKit

struct MapScreen: View {
    let snapshot: Snapshot
    @AppStorage("coolMap") private var cool = true
    @State private var selected: Town?
    @State private var picking = false
    @State private var path: [Town] = []
    @State private var focus: MapArea?
    @State private var focusCount = 0
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        NavigationStack(path: $path) {
            ZStack(alignment: .top) {
                ZiondataMap(items: items, initial: MapArea(lat: 31.45, lon: 34.95, latSpan: 4.3, lonSpan: 2.5),
                            focus: focus, cool: cool,
                            onSelect: { id in
                                if let town = snapshot.byCode[Int(id) ?? -1] { select(town, focusMap: false) }
                            })
                    .ignoresSafeArea(edges: .top)
                // At accessibility text sizes the overlay is taller than
                // the screen, so it scrolls instead of overflowing.
                if dynamicTypeSize.isAccessibilitySize {
                    ScrollView { overlay }
                } else {
                    overlay
                }
            }
            .navigationTitle(tr("What homes sold for", "בכמה נמכרו בתים"))
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: Town.self) { TownScreen(snapshot: snapshot, town: $0) }
            .sheet(isPresented: $picking) {
                TownPicker(snapshot: snapshot) { town in
                    picking = false
                    // Centre the map on the town and show its card; a town
                    // with no coordinates opens its screen directly.
                    if town.lat != nil && town.lon != nil {
                        select(town, focusMap: true)
                    } else {
                        path.append(town)
                    }
                }
            }
            .onAppear {
                // Screenshot aids (debug builds): -town 5000 opens that
                // town, -selected 5000 selects it on the map, -picker 1
                // opens the town picker, -cool 0/1 sets Cool 3D.
                if let coolArg = Launch.value("cool") { cool = coolArg != "0" }
                if Launch.value("picker") != nil { picking = true }
                if selected == nil, let code = Launch.value("selected").flatMap(Int.init),
                   let town = snapshot.byCode[code] {
                    select(town, focusMap: true)
                }
                if path.isEmpty, let code = Launch.value("town").flatMap(Int.init),
                   let town = snapshot.byCode[code] {
                    path.append(town)
                }
            }
        }
    }

    private var overlay: some View {
        VStack(spacing: 8) {
            let buttonLayout = dynamicTypeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8))
                : AnyLayout(HStackLayout(spacing: 8))
            buttonLayout {
                Button { picking = true } label: {
                    Label(tr("Find a town", "חיפוש יישוב"), systemImage: "magnifyingglass")
                }
                .buttonStyle(.borderedProminent)
                Toggle(tr("Cool 3D", "תלת־ממד"), isOn: $cool)
                    .toggleStyle(.button)
                    .buttonStyle(.borderedProminent)
                    .tint(cool ? Color(hex: 0x5FB3AD) : Theme.surface2)
                    .foregroundStyle(cool ? Color.black : Theme.ink)
                    .accessibilityHint(tr("Pitched dark 3D at city zoom, flat at country zoom",
                                          "מפה כהה מוטה בזום עירוני, שטוחה בזום ארצי"))
            }
            DealsThroughBar(snapshot: snapshot)
            Spacer()
            if let selected { selectedCard(selected) }
            // At accessibility text sizes the stat tiles truncate
            // and crowd out the map; the same figures are in
            // Rankings and About.
            if !dynamicTypeSize.isAccessibilitySize { header }
            legend
        }
        .padding(.horizontal, 12)
        .padding(.bottom, 8)
    }

    private func select(_ town: Town, focusMap: Bool) {
        selected = town
        guard focusMap, let lat = town.lat, let lon = town.lon else { return }
        focusCount += 1
        // The kit ignores a focus equal to the last one, so nudge the span
        // on alternate selections: picking the same town again after
        // panning away still recentres.
        let span = 0.35 + Double(focusCount % 2) * 0.001
        focus = MapArea(lat: lat, lon: lon, latSpan: span, lonSpan: span)
    }

    private var header: some View {
        let national = snapshot.nationalLatest
        return HStack(spacing: 8) {
            if let median = national?.medianPpm {
                StatTile(Fmt.ppm(median),
                         tr("National median, \(snapshot.meta.latestFullYear)",
                            "חציון ארצי, \(snapshot.meta.latestFullYear)"))
            } else {
                StatTile(tr("No figure", "אין נתון"),
                         tr("National median missing from the bundled data",
                            "החציון הארצי חסר בנתונים בחבילה"))
            }
            StatTile(Fmt.count(Double(snapshot.current.count)),
                     tr("Towns with a reliable \(snapshot.meta.latestFullYear) figure",
                        "יישובים עם נתון אמין ל־\(snapshot.meta.latestFullYear)"))
        }
    }

    private var items: [MapItem] {
        let scale = Ramp.scale(of: snapshot.current) ?? (lo: 1, hi: 1)
        return snapshot.current.compactMap { town in
            guard let lat = town.lat, let lon = town.lon, let ppm = town.ppm else { return nil }
            return MapItem(id: String(town.code), lat: lat, lon: lon,
                           title: town.name,
                           subtitle: Fmt.ppm(ppm) + " · " + tr("\(Fmt.count(town.cleanSales)) sales",
                                                                "\(Fmt.count(town.cleanSales)) מכירות")
                               + (town.largeHomes ? " · " + tr("large homes", "בתים גדולים") : ""),
                           symbol: "circle.fill",
                           color: town.largeHomes ? 0x8A8A8A : Ramp.color(ppm: ppm, scale: scale),
                           size: town.code == selected?.code ? 15 : 9)
        }
    }

    private func selectedCard(_ town: Town) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                TownRow(snapshot: snapshot, town: town)
                Button { selected = nil } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.title3).foregroundStyle(Theme.ink2)
                }
                .accessibilityLabel(tr("Close town card", "סגירת כרטיס היישוב"))
            }
            Button { path.append(town) } label: {
                let chipLayout = dynamicTypeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8))
                    : AnyLayout(HStackLayout(spacing: 20))
                chipLayout {
                    ChangeChip(label: tr("1 year", "שנה"), value: snapshot.change1y(of: town))
                    ChangeChip(label: tr("5 years", "5 שנים"), value: snapshot.change5y(of: town))
                    Spacer()
                    Text(tr("Town details ›", "פרטי היישוב ›")).font(.subheadline)
                        .foregroundStyle(Color(hex: 0x5FB3AD))
                }
                .contentShape(Rectangle())
            }
            .foregroundStyle(Theme.ink)
            .accessibilityHint(tr("Opens the town screen", "פותח את מסך היישוב"))
        }
        .padding(12)
        .background(Theme.surface.opacity(0.94), in: RoundedRectangle(cornerRadius: 14))
    }

    @ViewBuilder
    private var legend: some View {
        if let scale = Ramp.scale(of: snapshot.current) {
            legendBar(scale)
        } else {
            Text(tr("No towns with a reliable \(snapshot.meta.latestFullYear) figure in the bundled data",
                    "אין יישובים עם נתון אמין ל־\(snapshot.meta.latestFullYear) בנתונים בחבילה"))
                .font(.caption2).foregroundStyle(Theme.amber)
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
        }
    }

    private func legendBar(_ scale: (lo: Double, hi: Double)) -> some View {
        let gradient = LinearGradient(colors: Ramp.stops.map { Color(hex: $0) },
                                      startPoint: .leading, endPoint: .trailing)
            .frame(height: 8)
            .clipShape(Capsule())
        return Group {
            if dynamicTypeSize.isAccessibilitySize {
                VStack(spacing: 4) {
                    gradient
                    HStack(spacing: 6) {
                        Text(Fmt.ppm(scale.lo)).monospacedDigit()
                        Spacer()
                        Text(Fmt.ppm(scale.hi)).monospacedDigit()
                    }
                    Text(tr("grey = large homes", "אפור = בתים גדולים"))
                }
                .font(.caption2)
            } else {
                HStack(spacing: 6) {
                    Text(Fmt.ppm(scale.lo)).font(.caption2).monospacedDigit()
                    gradient
                    Text(Fmt.ppm(scale.hi)).font(.caption2).monospacedDigit()
                    Text(tr("· grey = large homes", "· אפור = בתים גדולים")).font(.caption2)
                }
            }
        }
        .foregroundStyle(Theme.ink2)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Colour scale: median price per square metre from \(Fmt.ppm(scale.lo)) to \(Fmt.ppm(scale.hi)). Grey marks large homes.",
                               "סולם צבעים: מחיר חציוני למ\"ר מ־\(Fmt.ppm(scale.lo)) עד \(Fmt.ppm(scale.hi)). אפור מסמן בתים גדולים."))
    }
}

enum Ranking: String, CaseIterable {
    case ppmHigh, ppmLow, price, rise1y, rise5y, sales

    var label: String {
        switch self {
        case .ppmHigh: return tr("₪/m², high first", "₪/מ\"ר, גבוה תחילה")
        case .ppmLow: return tr("₪/m², low first", "₪/מ\"ר, נמוך תחילה")
        case .price: return tr("Median price", "מחיר חציוני")
        case .rise1y: return tr("Rise, 1 year", "עלייה, שנה")
        case .rise5y: return tr("Rise, 5 years", "עלייה, 5 שנים")
        case .sales: return tr("Most sales", "הכי הרבה מכירות")
        }
    }

    var isRise: Bool { self == .rise1y || self == .rise5y }

    /// Rank number for a row, or nil when the row is unranked: on rise
    /// rankings a town without a gated change sits below the ranked towns
    /// and must not carry a rank number the note says it does not have.
    func rank(at index: Int, change: Double?) -> Int? {
        if isRise && change == nil { return nil }
        return index + 1
    }
}

struct RankingsScreen: View {
    let snapshot: Snapshot
    @State private var ranking: Ranking =
        Ranking(rawValue: Launch.value("ranking") ?? "") ?? .ppmHigh
    // Screenshot aids (debug builds): -district North -query zzz.
    @State private var district: String? = Launch.value("district")
    @State private var query = Launch.value("query") ?? ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker(tr("Sort by", "מיון לפי"), selection: $ranking) {
                        ForEach(Ranking.allCases, id: \.self) { Text($0.label).tag($0) }
                    }
                    Picker(tr("District", "מחוז"), selection: $district) {
                        Text(tr("All districts", "כל המחוזות")).tag(String?.none)
                        ForEach(districts, id: \.self) { Text($0).tag(String?.some($0)) }
                    }
                    Text(note).font(.footnote).foregroundStyle(Theme.ink2)
                }
                Section(rows.count == 1
                        ? tr("1 town", "יישוב אחד")
                        : tr("\(rows.count) towns", "\(rows.count) יישובים")) {
                    if rows.isEmpty {
                        Text(tr("No ranked towns match. Rankings cover only towns with at least 5 clean sales in \(snapshot.meta.latestFullYear); try clearing the search or district.",
                                "אין יישובים מדורגים שמתאימים. הדירוג מכסה רק יישובים עם 5 מכירות נקיות לפחות ב־\(snapshot.meta.latestFullYear); נסו לנקות את החיפוש או המחוז."))
                            .foregroundStyle(Theme.ink2)
                    }
                    ForEach(Array(rows.enumerated()), id: \.element.id) { index, town in
                        let change = ranking == .rise5y
                            ? snapshot.change5y(of: town) : snapshot.change1y(of: town)
                        NavigationLink(value: town) {
                            HStack(spacing: 10) {
                                TownRow(snapshot: snapshot, town: town,
                                        rank: ranking.rank(at: index, change: change),
                                        reserveRankSpace: ranking.isRise)
                                if ranking.isRise {
                                    ChangeChip(label: ranking == .rise1y
                                               ? tr("1 year", "שנה") : tr("5 years", "5 שנים"),
                                               value: change)
                                }
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .searchable(text: $query, prompt: tr("Town, in English or Hebrew", "יישוב, בעברית או באנגלית"))
            .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
            .navigationTitle(tr("Rankings, \(snapshot.meta.latestFullYear)", "דירוג, \(snapshot.meta.latestFullYear)"))
            .navigationDestination(for: Town.self) { TownScreen(snapshot: snapshot, town: $0) }
        }
    }

    private var districts: [String] {
        Array(Set(snapshot.current.compactMap(\.districtName))).sorted()
    }

    private var note: String {
        var text = tr("Only towns with at least 5 clean sales in \(snapshot.meta.latestFullYear) are ranked. ",
                      "מדורגים רק יישובים עם 5 מכירות נקיות לפחות ב־\(snapshot.meta.latestFullYear). ")
        switch ranking {
        case .rise1y:
            text += tr("A one-year rise is ranked only when both years are reliable; towns without one sit below, unranked by change. Towns with few sales can swing by hundreds of percent, so check the sales count.",
                       "עלייה של שנה מדורגת רק כששתי השנים אמינות; יישובים בלי נתון כזה מופיעים מתחת, בלי דירוג שינוי. יישובים עם מעט מכירות יכולים להתנדנד במאות אחוזים, אז בדקו את מספר המכירות.")
        case .rise5y:
            text += tr("A five-year rise is ranked only for comparable towns: 20+ sales in both years and a similar typical home size.",
                       "עלייה של חמש שנים מדורגת רק ליישובים בני־השוואה: 20+ מכירות בשתי השנים וגודל דירה טיפוסי דומה.")
        default:
            text += tr("“Large homes” towns have a typical sale over 250 m², so their ₪/m² is not comparable with apartment towns.",
                       "ביישובי \"בתים גדולים\" המכירה הטיפוסית מעל 250 מ\"ר, ולכן ה־₪/מ\"ר שלהם לא בר־השוואה ליישובי דירות.")
        }
        return text
    }

    private var rows: [Town] {
        var towns = snapshot.current.filter { district == nil || $0.districtName == district }
        if !query.isEmpty {
            towns = towns.filter { $0.matches(searchQuery: query) }
        }
        // Towns without a gated change sort below every town with one,
        // never as if their change were zero.
        func byChange(_ change: @escaping (Town) -> Double?) -> (Town, Town) -> Bool {
            { a, b in
                switch (change(a), change(b)) {
                case let (x?, y?): return x > y
                case (_?, nil): return true
                case (nil, _?): return false
                case (nil, nil): return (a.ppm ?? 0) > (b.ppm ?? 0)
                }
            }
        }
        switch ranking {
        case .ppmHigh: return towns.sorted { ($0.ppm ?? 0) > ($1.ppm ?? 0) }
        case .ppmLow: return towns.sorted { ($0.ppm ?? 0) < ($1.ppm ?? 0) }
        case .price: return towns.sorted { ($0.price ?? 0) > ($1.price ?? 0) }
        case .rise1y: return towns.sorted(by: byChange { snapshot.change1y(of: $0) })
        case .rise5y: return towns.sorted(by: byChange { snapshot.change5y(of: $0) })
        case .sales: return towns.sorted { ($0.cleanSales ?? 0) > ($1.cleanSales ?? 0) }
        }
    }
}
