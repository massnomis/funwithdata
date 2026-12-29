import SwiftUI
import ZiondataKit

struct MapScreen: View {
    let snapshot: Snapshot
    var data: NadlanData?
    @AppStorage("coolMap") private var cool = true
    @State private var selected: Town?
    @State private var selectedHood: Hood?
    @State private var picking = false
    @State private var path: [Town] = []
    @State private var focus: MapArea?
    @State private var focusCount = 0
    /// Neighbourhoods shade only at city zoom (latitude span under
    /// under a degree); tapping a town at country zoom focuses there.
    @State private var cityZoom = false
    @State private var metric: MapMetric =
        MapMetric(rawValue: Launch.value("metric") ?? "") ?? .ppm
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        NavigationStack(path: $path) {
            ZStack(alignment: .top) {
                ZiondataMap(items: items, polygons: snapshot.mapPolygons(selectedTown: selected,
                                                                         selectedHood: selectedHood,
                                                                         showHoods: cityZoom,
                                                                         metric: metric),
                            initial: MapArea(lat: 31.45, lon: 34.95, latSpan: 4.3, lonSpan: 2.5),
                            focus: focus, cool: cool,
                            onSelect: { id in
                                if let town = snapshot.byCode[Int(id) ?? -1] {
                                    select(town, focusMap: !cityZoom)
                                }
                            },
                            onSelectPolygon: { id in
                                if id.hasPrefix("hood:") {
                                    selectedHood = snapshot.hoods.first { $0.id == String(id.dropFirst(5)) }
                                } else if id.hasPrefix("town:"),
                                          let town = snapshot.byCode[Int(id.dropFirst(5)) ?? -1] {
                                    select(town, focusMap: !cityZoom)
                                }
                            },
                            onRegion: { area in
                                let city = area.latSpan < 0.9
                                if city != cityZoom { cityZoom = city }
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
                // A plain button, not a button-style Toggle: the
                // toggle rendered with no fill and white text over
                // the map, unreadable in both states.
                Button { cool.toggle() } label: {
                    Label(tr("Cool 3D", "תלת־ממד"),
                          systemImage: cool ? "checkmark.circle.fill" : "circle")
                }
                .buttonStyle(.borderedProminent)
                .tint(cool ? Color(hex: Ramp.accent) : Theme.surface2)
                .foregroundStyle(cool ? Color.black : Theme.ink)
                .accessibilityHint(tr("Pitched dark 3D at city zoom, flat at country zoom",
                                      "מפה כהה מוטה בזום עירוני, שטוחה בזום ארצי"))
                .accessibilityValue(cool ? tr("On", "פעיל") : tr("Off", "כבוי"))
            }
            DealsThroughBar(snapshot: snapshot)
            Picker(tr("Colour by", "צביעה לפי"), selection: $metric) {
                ForEach(MapMetric.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            .pickerStyle(.segmented)
            // Full overlay width: sized to content and centred,
            // the four segments ran past the right edge and
            // "Yield" clipped.
            .frame(maxWidth: .infinity)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8))
            .accessibilityLabel(tr("Colour the map by", "צביעת המפה לפי"))
            Spacer()
            if let selectedHood, let selected { hoodCard(selectedHood, town: selected) }
            else if let selected { selectedCard(selected) }
            // At accessibility text sizes the stat tiles truncate
            // and crowd out the map; the same figures are in
            // Rankings and About.
            // With a town/hood card up, the national tiles plus
            // card plus legend overflow the overlay and push the
            // legend under the tab bar; the card is the answer
            // then, so the tiles stand down.
            if !dynamicTypeSize.isAccessibilitySize, selected == nil, selectedHood == nil { header }
            legend
        }
        .padding(.horizontal, 12)
        .padding(.bottom, 8)
        // The overlay floats over the map; past AX2 its controls
        // fill the screen and hide the polygons they describe.
        // Lists and town screens still scale to AX5.
        .dynamicTypeSize(.xSmall ... .accessibility2)
    }

    private func select(_ town: Town, focusMap: Bool) {
        selected = town
        data?.selectedTownCode = town.code
        selectedHood = nil
        guard focusMap, let lat = town.lat, let lon = town.lon else { return }
        focusCount += 1
        // The kit ignores a focus equal to the last one, so nudge the span
        // on alternate selections: picking the same town again after
        // panning away still recentres.
        let span = 0.22 + Double(focusCount % 2) * 0.001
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
            StatTile(Fmt.count(Double(snapshot.ranked.count)),
                     tr("Towns with \(Gate.townSales)+ sales in \(snapshot.meta.latestFullYear), coloured and ranked",
                        "יישובים עם \(Gate.townSales)+ מכירות ב־\(snapshot.meta.latestFullYear), צבועים ומדורגים"))
        }
    }

    private var items: [MapItem] {
        // Dots are the fallback for gate-passing towns with no
        // outline (Tel Aviv among them); below-gate towns get no
        // coloured dot, exactly as their outline stays grey.
        let scale = metric.scale(in: snapshot)
        return snapshot.ranked.compactMap { town in
            guard snapshot.townShapes[town.code] == nil,
                  let lat = town.lat, let lon = town.lon,
                  let value = metric.value(of: town, in: snapshot) else { return nil }
            return MapItem(id: String(town.code), lat: lat, lon: lon,
                           title: town.name,
                           subtitle: metric.format(value) + " · "
                               + tr("\(Fmt.count(town.cleanSales)) sales",
                                    "\(Fmt.count(town.cleanSales)) מכירות")
                               + (town.largeHomes ? " · " + tr("large homes", "בתים גדולים") : ""),
                           symbol: "circle.fill",
                           color: scale.map {
                               Ramp.color(value: value, scale: $0, diverging: metric.diverging, inverted: metric.inverted)
                           } ?? Ramp.accent,
                           size: town.code == selected?.code ? 15 : 9)
        }
    }

    /// Neighbourhood answer in five seconds: gated ₪/m², sales behind
    /// it, and the records date. Under 5 sales there is no figure at
    /// all — a one-sale median is never headlined.
    private func hoodCard(_ hood: Hood, town: Town) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(hood.name).font(.headline)
                    Text(tr("\(town.name) · neighbourhood",
                            "\(town.name) · שכונה"))
                        .font(.caption).foregroundStyle(Theme.ink2)
                }
                Spacer()
                Button { selectedHood = nil } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.title3).foregroundStyle(Theme.ink2)
                }
                .accessibilityLabel(tr("Close neighbourhood card", "סגירת כרטיס השכונה"))
            }
            if let ppm = hood.headlinePpm {
                HStack(spacing: 16) {
                    Text(Fmt.ppm(ppm)).font(.title3.bold()).monospacedDigit()
                    Text(tr("\(hood.deals) sales", "\(hood.deals) מכירות"))
                        .font(.subheadline).foregroundStyle(Theme.ink2)
                    if snapshot.passesGate(town), !town.largeHomes, let townPpm = town.ppm, townPpm > 0 {
                        Text(tr("\(Fmt.pct((ppm / townPpm - 1) * 100)) vs town \(snapshot.meta.latestFullYear)",
                                "\(Fmt.pct((ppm / townPpm - 1) * 100)) מול היישוב \(snapshot.meta.latestFullYear)"))
                            .font(.subheadline).foregroundStyle(Theme.ink2)
                    }
                }
            } else {
                Text(tr("Too few sales (\(hood.deals)) for a figure — at least \(Hood.minSales) are needed, so none is shown.",
                        "מעט מדי מכירות (\(hood.deals)) לנתון — צריך \(Hood.minSales) לפחות, ולכן לא מוצג נתון."))
                    .font(.subheadline).foregroundStyle(Theme.amber)
            }
            if hood.headlinePpm != nil, hood.deals < Gate.townSales {
                Text(tr("Based on \(hood.deals) sales, under \(Gate.townSales): treat the figure with care.",
                        "מבוסס על \(hood.deals) מכירות, מתחת ל־\(Gate.townSales): להתייחס לנתון בזהירות."))
                    .font(.caption).foregroundStyle(Theme.amber)
            }
            if let rent = hood.rent {
                Text(tr("Rent \(Fmt.ils(rent))/month in this snapshot (period not published with the figure)",
                        "שכירות \(Fmt.ils(rent))/חודש בנתונים אלה (התקופה לא פורסמה עם הנתון)"))
                    .font(.subheadline)
            }
            if let amenities = amenityLine(hood) {
                Text(amenities).font(.caption).foregroundStyle(Theme.ink2)
            }
            Text(tr("Records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough))",
                    "עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough))"))
                .font(.caption).foregroundStyle(Theme.ink2)
        }
        .padding(12)
        .background(Theme.surface.opacity(0.94), in: RoundedRectangle(cornerRadius: 14))
    }

    /// OpenStreetMap counts within 1 km of the outline's centre,
    /// labelled incomplete: mapping is uneven between places.
    private func amenityLine(_ hood: Hood) -> String? {
        let labels = [("park", tr("parks", "פארקים")),
                      ("school", tr("schools", "בתי ספר")),
                      ("kindergarten", tr("kindergartens", "גני ילדים"))]
        let parts = labels.compactMap { key, label -> String? in
            guard let counts = hood.amenities[key], let near = counts.first else { return nil }
            return "\(near) \(label)"
        }
        guard !parts.isEmpty else { return nil }
        return tr("Within 1 km (OpenStreetMap, incomplete): ", "בטווח 1 ק\"מ (OpenStreetMap, לא מלא): ")
            + parts.joined(separator: " · ")
    }

    private func selectedCard(_ town: Town) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                TownRow(snapshot: snapshot, town: town)
                Button { selected = nil; selectedHood = nil } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.title3).foregroundStyle(Theme.ink2)
                }
                .accessibilityLabel(tr("Close town card", "סגירת כרטיס היישוב"))
            }
            if let ppm = town.ppm {
                Text(tr("Median ₪/m² \(Fmt.ppm(ppm)), \(town.ppmYear) · \(Fmt.count(town.cleanSales)) clean sales",
                        "חציון ₪/מ\"ר \(Fmt.ppm(ppm)), \(town.ppmYear) · \(Fmt.count(town.cleanSales)) מכירות נקיות"))
                    .font(.subheadline).monospacedDigit()
            }
            if let gap = snapshot.nationalGap(of: town), let national = snapshot.nationalLatest?.medianPpm {
                Text(tr("\(Fmt.pct(gap)) vs the national median \(Fmt.ppm(national)), \(snapshot.meta.latestFullYear)",
                        "\(Fmt.pct(gap)) מול החציון הארצי \(Fmt.ppm(national)), \(snapshot.meta.latestFullYear)"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            Text(tr("Source: Israel Tax Authority public deal records · Data as of: \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) · Coverage: \(Fmt.count(town.cleanSales)) clean sales in \(town.ppmYear) · Caveat: declared sale prices from completed deals, not asking prices; not an appraisal.",
                    "מקור: רשומות העסקאות הציבוריות של רשות המסים · הנתונים נכונים ל: \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) · כיסוי: \(Fmt.count(town.cleanSales)) מכירות נקיות ב־\(town.ppmYear) · הסתייגות: מחירי מכירה מוצהרים של עסקאות שהושלמו, לא מחירי מבוקש; לא שמאות."))
                .font(.caption).foregroundStyle(Theme.ink2)
            if let rent = snapshot.rent(of: town), rent.rent != nil || rent.yield != nil {
                Text(rentLine(rent)).font(.subheadline).foregroundStyle(Theme.ink2)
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
                        .foregroundStyle(Color(hex: Ramp.accent))
                }
                .contentShape(Rectangle())
            }
            .foregroundStyle(Theme.ink)
            .accessibilityHint(tr("Opens the town screen", "פותח את מסך היישוב"))
        }
        .padding(12)
        .background(Theme.surface.opacity(0.94), in: RoundedRectangle(cornerRadius: 14))
    }

    private func rentLine(_ rent: RentInfo) -> String {
        var parts: [String] = []
        if let value = rent.rent {
            parts.append(tr("Rent \(Fmt.ils(value))/mo", "שכירות \(Fmt.ils(value))/חודש"))
        }
        if let yield = rent.yield {
            parts.append(tr("yield \(MapMetric.yield.format(yield))",
                            "תשואה \(MapMetric.yield.format(yield))"))
        }
        return parts.joined(separator: " · ")
            + tr(" · rent: last 12 months in this snapshot", " · שכירות: 12 החודשים האחרונים בנתונים אלה")
    }

    @ViewBuilder
    private var legend: some View {
        if let scale = metric.scale(in: snapshot) {
            legendBar(scale)
        } else {
            Text(tr("No towns with \(Gate.townSales)+ sales and a \(metric.label) figure in the bundled data",
                    "אין יישובים עם \(Gate.townSales)+ מכירות ונתון \(metric.label) בנתונים בחבילה"))
                .font(.caption2).foregroundStyle(Theme.amber)
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
        }
    }

    private var legendNote: String {
        let coloured = metric.colouredCount(in: snapshot)
        switch metric {
        case .ppm:
            return tr("\(snapshot.meta.latestFullYear) median · \(coloured) towns coloured (\(Gate.townSales)+ sales) · grey = no data (fewer sales / no figure / large homes)",
                      "חציון \(snapshot.meta.latestFullYear) · \(coloured) יישובים צבועים (\(Gate.townSales)+ מכירות) · אפור = אין נתונים (פחות מכירות / אין נתון / בתים גדולים)")
        case .change1y:
            return tr("Change \(snapshot.meta.latestFullYear - 1) to \(snapshot.meta.latestFullYear), \(Gate.townSales)+ sales both years · \(coloured) towns coloured · grey = no data (no gated change)",
                      "שינוי \(snapshot.meta.latestFullYear - 1) עד \(snapshot.meta.latestFullYear), \(Gate.townSales)+ מכירות בשתי השנים · \(coloured) יישובים צבועים · אפור = אין נתונים (אין שינוי שעובר את הסף)")
        case .rent:
            return tr("Average rent, last 12 months in this snapshot · \(coloured) towns coloured (\(Gate.townSales)+ sales) · grey = no data (fewer sales / no rent figure)",
                      "שכירות ממוצעת, 12 החודשים האחרונים בנתונים אלה · \(coloured) יישובים צבועים (\(Gate.townSales)+ מכירות) · אפור = אין נתונים (פחות מכירות / אין נתון שכירות)")
        case .yield:
            return tr("Rental yield in this snapshot, high yield green · \(coloured) towns coloured (\(Gate.townSales)+ sales) · grey = no data (fewer sales / no yield figure)",
                      "תשואת שכירות, 12 החודשים האחרונים בנתונים אלה · \(coloured) יישובים צבועים (\(Gate.townSales)+ מכירות) · אפור = אין נתונים (פחות מכירות / אין נתון תשואה)")
        }
    }

    private func legendBar(_ scale: (lo: Double, hi: Double)) -> some View {
        // Yield is inverted (high = green), so its legend bar
        // runs red→green left to right, low to high.
        let stops = HeatRamp.legendStops(inverted: metric.inverted)
        let gradient = LinearGradient(colors: stops.map { Color(hex: $0) },
                                      startPoint: .leading, endPoint: .trailing)
            .frame(height: 8)
            .clipShape(Capsule())
        let explanation = Text(legendNote)
        return Group {
            if dynamicTypeSize.isAccessibilitySize {
                VStack(spacing: 4) {
                    gradient
                    HStack(spacing: 6) {
                        Text(metric.format(scale.lo)).monospacedDigit()
                        Spacer()
                        Text(metric.format(scale.hi)).monospacedDigit()
                    }
                    explanation
                }
            } else {
                VStack(spacing: 3) {
                    HStack(spacing: 6) {
                        Text(metric.format(scale.lo)).monospacedDigit()
                        gradient
                        Text(metric.format(scale.hi)).monospacedDigit()
                    }
                    // Never shrink-to-fit the explanation: at
                    // 0.8 it still truncated under the tab bar.
                    // It wraps to as many lines as it needs.
                    explanation.multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .font(.caption2)
        .foregroundStyle(Theme.ink2)
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Colour scale: \(metric.label) from \(metric.format(scale.lo)) to \(metric.format(scale.hi)). \(legendNote)",
                               "סולם צבעים: \(metric.label) מ־\(metric.format(scale.lo)) עד \(metric.format(scale.hi)). \(legendNote)"))
    }
}

enum Ranking: String, CaseIterable {
    case ppmHigh, ppmLow, price, rise1y, rise5y, sales, rent, yield

    var label: String {
        switch self {
        case .ppmHigh: return tr("₪/m², high first", "₪/מ\"ר, גבוה תחילה")
        case .ppmLow: return tr("₪/m², low first", "₪/מ\"ר, נמוך תחילה")
        case .price: return tr("Median price", "מחיר חציוני")
        case .rise1y: return tr("Rise, 1 year", "עלייה, שנה")
        case .rise5y: return tr("Rise, 5 years", "עלייה, 5 שנים")
        case .sales: return tr("Most sales", "הכי הרבה מכירות")
        case .rent: return tr("Rent, high first", "שכירות, גבוה תחילה")
        case .yield: return tr("Rental yield", "תשואת שכירות")
        }
    }

    var isRise: Bool { self == .rise1y || self == .rise5y }
    /// Rent/yield rows show that figure, not ₪/m².
    var isRent: Bool { self == .rent || self == .yield }

    /// Rank number for a row, or nil when the row is unranked: on
    /// rise rankings a town without a gated change, and on
    /// rent/yield rankings a town without that figure, sits below
    /// the ranked towns and must not carry a rank number.
    func rank(at index: Int, change: Double?) -> Int? {
        if (isRise || isRent) && change == nil { return nil }
        return index + 1
    }
}

struct RankingsScreen: View {
    let snapshot: Snapshot
    @State private var ranking: Ranking =
        Ranking(rawValue: Launch.value("ranking") ?? "") ?? .ppmHigh
    // Screenshot aids (debug builds): -district North -query zzz
    // -includeBelow 1.
    @State private var district: String? = Launch.value("district")
    @State private var query = Launch.value("query") ?? ""
    @State private var includeBelow = Launch.value("includeBelow") != nil

    var body: some View {
        NavigationStack {
            List {
                Section(tr("Ranking options", "אפשרויות דירוג")) {
                    Picker(tr("Sort by", "מיון לפי"), selection: $ranking) {
                        ForEach(Ranking.allCases, id: \.self) { Text($0.label).tag($0) }
                    }
                    Picker(tr("District", "מחוז"), selection: $district) {
                        Text(tr("All districts", "כל המחוזות")).tag(String?.none)
                        ForEach(districts, id: \.self) { Text($0).tag(String?.some($0)) }
                    }
                    Toggle(tr("Include places with few sales (under \(Gate.townSales))",
                              "לכלול יישובים עם מעט מכירות (מתחת ל־\(Gate.townSales))"),
                           isOn: $includeBelow)
                    Text(note).font(.footnote).foregroundStyle(Theme.ink2)
                }
                Section(rows.count == 1
                        ? tr("1 ranked town", "יישוב מדורג אחד")
                        : tr("\(rows.count) ranked towns", "\(rows.count) יישובים מדורגים")) {
                    if rows.isEmpty {
                        Text(tr("No ranked towns match. Rankings cover only towns with at least \(Gate.townSales) clean sales in \(snapshot.meta.latestFullYear); try clearing the search or district, or include places with few sales below.",
                                "אין יישובים מדורגים שמתאימים. הדירוג מכסה רק יישובים עם \(Gate.townSales) מכירות נקיות לפחות ב־\(snapshot.meta.latestFullYear); נסו לנקות את החיפוש או המחוז, או לכלול יישובים עם מעט מכירות למטה."))
                            .foregroundStyle(Theme.ink2)
                    }
                    ForEach(Array(rows.enumerated()), id: \.element.id) { index, town in
                        row(town, rank: ranking.rank(at: index, change: sortValue(of: town)))
                    }
                }
                if showBelow {
                    Section(tr("Below the \(Gate.townSales)-sale gate — not ranked (\(belowRows.count))",
                               "מתחת לסף \(Gate.townSales) המכירות — לא מדורגים (\(belowRows.count))")) {
                        Text(tr("These towns had 5–\(Gate.townSales - 1) clean sales in \(snapshot.meta.latestFullYear). Their figure is shown for reference with its sales count; a handful of sales can set it, so they carry no rank and stay grey on the map.",
                                "ליישובים האלה היו 5–\(Gate.townSales - 1) מכירות נקיות ב־\(snapshot.meta.latestFullYear). הנתון מוצג לעיון עם מספר המכירות; קומץ מכירות יכול לקבוע אותו, ולכן אין להם דירוג והם אפורים במפה."))
                            .font(.footnote).foregroundStyle(Theme.ink2)
                        ForEach(belowRows) { town in
                            row(town, rank: nil)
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

    @ViewBuilder
    private func row(_ town: Town, rank: Int?) -> some View {
        NavigationLink(value: town) {
            HStack(spacing: 10) {
                TownRow(snapshot: snapshot, town: town, rank: rank,
                        reserveRankSpace: ranking.isRise || ranking.isRent || showBelow)
                if ranking.isRise {
                    ChangeChip(label: ranking == .rise1y
                               ? tr("1 year", "שנה") : tr("5 years", "5 שנים"),
                               value: sortValue(of: town))
                } else if ranking.isRent {
                    VStack(alignment: .trailing, spacing: 2) {
                        Text(sortValue(of: town).map {
                            ranking == .rent ? Fmt.ils($0) + tr("/mo", "/חודש")
                                             : MapMetric.yield.format($0)
                        } ?? "–")
                            .font(.headline).monospacedDigit()
                        Text(ranking == .rent ? tr("avg rent", "שכירות ממוצעת")
                                              : tr("yield", "תשואה"))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
            }
        }
    }

    /// The figure this ranking sorts by, when it can be absent:
    /// gated change, rent, or yield. Below-gate towns have no gated
    /// change, so they sort by ₪/m² within their own section.
    private func sortValue(of town: Town) -> Double? {
        switch ranking {
        case .rise1y: return snapshot.change1y(of: town)
        case .rise5y: return snapshot.change5y(of: town)
        case .rent: return snapshot.rent(of: town)?.rent
        case .yield: return snapshot.rent(of: town)?.yield
        default: return town.ppm
        }
    }

    private var districts: [String] {
        Array(Set(snapshot.current.compactMap(\.districtName))).sorted()
    }

    private var note: String {
        var text = tr("Only towns with at least \(Gate.townSales) clean sales in \(snapshot.meta.latestFullYear) are ranked (\(snapshot.ranked.count) towns), as on the full site. \(snapshot.belowGate.count) towns with 5–\(Gate.townSales - 1) sales sit below the gate: tick “Include places with few sales” to see them, unranked. ",
                      "מדורגים רק יישובים עם \(Gate.townSales) מכירות נקיות לפחות ב־\(snapshot.meta.latestFullYear) (\(snapshot.ranked.count) יישובים), כמו באתר המלא. \(snapshot.belowGate.count) יישובים עם 5–\(Gate.townSales - 1) מכירות מתחת לסף: סמנו \"לכלול יישובים עם מעט מכירות\" כדי לראות אותם, בלי דירוג. ")
        switch ranking {
        case .rise1y:
            text += tr("A one-year rise is ranked only when both years have \(Gate.townSales)+ sales; towns without one sit below, unranked by change.",
                       "עלייה של שנה מדורגת רק כששתי השנים עם \(Gate.townSales)+ מכירות; יישובים בלי נתון כזה מופיעים מתחת, בלי דירוג שינוי.")
        case .rise5y:
            text += tr("A five-year rise is ranked only for comparable towns: \(Gate.townSales)+ sales in both years and a similar typical home size.",
                       "עלייה של חמש שנים מדורגת רק ליישובים בני־השוואה: \(Gate.townSales)+ מכירות בשתי השנים וגודל דירה טיפוסי דומה.")
        case .rent, .yield:
            text += tr("Rent is a Tax Authority average over the last 12 months in this snapshot (records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough))), not adjusted for size, age or street. Towns with no published figure sit below, unranked.",
                       "שכירות ותשואה הם ממוצעים של רשות המסים ב־12 החודשים האחרונים בנתונים אלה (עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough))), בלי התאמה לגודל, גיל או רחוב. יישובים בלי נתון שפורסם מופיעים מתחת, בלי דירוג.")
        default:
            text += tr("“Large homes” towns have a typical sale over 250 m², so their ₪/m² is not comparable with apartment towns.",
                       "ביישובי \"בתים גדולים\" המכירה הטיפוסית מעל 250 מ\"ר, ולכן ה־₪/מ\"ר שלהם לא בר־השוואה ליישובי דירות.")
        }
        return text
    }

    /// Below-gate towns show when asked, and also when a search
    /// matches them: a searched town must not silently disappear
    /// just because it is under the gate.
    private var showBelow: Bool {
        (includeBelow || !query.isEmpty) && !belowRows.isEmpty
    }

    private var rows: [Town] { sorted(snapshot.ranked) }
    private var belowRows: [Town] { sorted(snapshot.belowGate) }

    private func sorted(_ pool: [Town]) -> [Town] {
        var towns = pool.filter { district == nil || $0.districtName == district }
        if !query.isEmpty {
            towns = towns.filter { $0.matches(searchQuery: query) }
        }
        // Towns without the sorted figure go below every town with
        // one, never as if their figure were zero.
        func byValue(descending: Bool = true) -> (Town, Town) -> Bool {
            { a, b in
                switch (sortValue(of: a), sortValue(of: b)) {
                case let (x?, y?): return descending ? x > y : x < y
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
        case .rise1y, .rise5y, .rent, .yield: return towns.sorted(by: byValue())
        case .sales: return towns.sorted { ($0.cleanSales ?? 0) > ($1.cleanSales ?? 0) }
        }
    }
}
