import Charts
import SwiftUI
import ZiondataKit

struct TownScreen: View {
    let snapshot: Snapshot
    let town: Town
    @State private var estimating = false
    @State private var comparing = false
    @State private var compareTown: Town?
    @State private var pendingCompare: Town?
    @State private var analysing = false
    @State private var watchItems: [WatchItem] = WatchlistStore.load()

    var body: some View {
        List {
            Section {
                headline
                HStack(spacing: 8) {
                    StatTile(Fmt.ils(town.price),
                             tr("Median sale price, \(town.ppmYear)", "מחיר מכירה חציוני, \(town.ppmYear)"))
                    StatTile(Fmt.area(town.area),
                             tr("Typical size sold", "גודל טיפוסי שנמכר"))
                }
                .listRowInsets(EdgeInsets(top: 4, leading: 0, bottom: 4, trailing: 0))
                .listRowBackground(Color.clear)
                HStack(spacing: 24) {
                    ChangeChip(label: tr("Change, \(snapshot.meta.latestFullYear - 1) to \(snapshot.meta.latestFullYear)",
                                         "שינוי, \(snapshot.meta.latestFullYear - 1) עד \(snapshot.meta.latestFullYear)"),
                               value: snapshot.change1y(of: town))
                    ChangeChip(label: tr("Change, \(snapshot.meta.latestFullYear - 5) to \(snapshot.meta.latestFullYear)",
                                         "שינוי, \(snapshot.meta.latestFullYear - 5) עד \(snapshot.meta.latestFullYear)"),
                               value: snapshot.change5y(of: town))
                }
                if let note = snapshot.changeNote(of: town) {
                    Text(note).font(.footnote).foregroundStyle(Theme.amber)
                }
                if let ytd = snapshot.ytdPpm(of: town) {
                    LabeledContent(tr("\(snapshot.meta.ytdYear) so far (partial year)",
                                      "\(snapshot.meta.ytdYear) עד כה (שנה חלקית)"),
                                   value: Fmt.ppm(ytd))
                    Text(tr("Records run to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)); the \(snapshot.meta.ytdYear) figure can still move as more deals are recorded.",
                            "העסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)); נתון \(snapshot.meta.ytdYear) עוד יכול להשתנות כשיירשמו עוד עסקאות."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
                if let position = snapshot.ppmRank(of: town) {
                    Text(tr("Rank \(position.rank) of \(position.of) ranked towns by ₪/m², \(snapshot.meta.latestFullYear) (large-homes towns excluded).",
                            "מקום \(position.rank) מתוך \(position.of) יישובים מדורגים לפי ₪/מ\"ר, \(snapshot.meta.latestFullYear) (יישובי בתים גדולים לא נכללים)."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
                Button {
                    estimating = true
                } label: {
                    Label(tr("Estimate a flat here", "הערכת מחיר דירה כאן"), systemImage: "house")
                }
                Button {
                    comparing = true
                } label: {
                    Label(tr("Compare with another town", "השוואה ליישוב אחר"), systemImage: "arrow.left.arrow.right")
                }
                Button {
                    analysing = true
                } label: {
                    Label(tr("Analyse a deal here", "ניתוח עסקה כאן"), systemImage: "function")
                }
                Button {
                    let item = WatchItem(townCode: town.code, hoodName: nil,
                                         savedPpm: town.ppm,
                                         savedDealsThrough: snapshot.meta.dealsThrough)
                    watchItems = WatchlistStore.toggling(watchItems, item)
                    WatchlistStore.save(watchItems)
                } label: {
                    Label(isWatched ? tr("Watching — tap to stop", "במעקב — הקישו להפסקה")
                                    : tr("Watch this town", "מעקב אחר היישוב"),
                          systemImage: isWatched ? "eye.fill" : "eye")
                }
                .accessibilityHint(tr("Saved on this phone only", "נשמר בטלפון הזה בלבד"))
            }

            rentAndRoomsSections

            quartersSection

            detailSections

            Section {
                Text(tr("Median declared sale prices from the Israel Tax Authority's public deal records, processed as on nadlan2.ziondata.link. Records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Not an appraisal.",
                        "מחירי מכירה מוצהרים חציוניים מרשומות העסקאות הציבוריות של רשות המסים, בעיבוד כמו ב־nadlan2.ziondata.link. עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). לא שמאות."))
                    .font(.footnote).foregroundStyle(Theme.ink2)
            }
        }
        .ziondataList()
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(town.name)
        .navigationBarTitleDisplayMode(.inline)
        .sheet(isPresented: $estimating) {
            NavigationStack {
                EstimateForm(snapshot: snapshot, town: town)
                    .navigationTitle(tr("Estimate a flat", "הערכת מחיר דירה"))
                    .navigationBarTitleDisplayMode(.inline)
            }
        }
        .sheet(isPresented: $comparing, onDismiss: {
            // Present after the picker is gone; setting the item
            // while it dismisses can drop the compare sheet.
            if let picked = pendingCompare {
                compareTown = picked
                pendingCompare = nil
            }
        }) {
            TownPicker(snapshot: snapshot) { picked in
                if picked.code != town.code { pendingCompare = picked }
                comparing = false
            }
        }
        .sheet(item: $compareTown) { other in
            CompareScreen(snapshot: snapshot, town: town, other: other)
        }
        .sheet(isPresented: $analysing) {
            NavigationStack {
                DealCalculatorScreen(snapshot: snapshot, town: town)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button(tr("Close", "סגירה")) { analysing = false }
                        }
                    }
            }
        }
        .onAppear {
            // Screenshot aid (debug builds): -compare 5000.
            if compareTown == nil, let code = Launch.value("compare").flatMap(Int.init),
               let other = snapshot.byCode[code], other.code != town.code {
                compareTown = other
            }
        }
    }

    private var isWatched: Bool {
        watchItems.contains { $0.townCode == town.code && $0.hoodName == nil }
    }

    private func bandLabel(_ band: Int) -> String {
        switch band {
        case 0: return tr("Up to 2.5 rooms", "עד 2.5 חדרים")
        case 1: return tr("3 to 3.5 rooms", "3 עד 3.5 חדרים")
        case 2: return tr("4 to 4.5 rooms", "4 עד 4.5 חדרים")
        default: return tr("5 or more rooms", "5 חדרים ומעלה")
        }
    }

    /// Extracted from `body`: with rent/rooms/quarters/hoods/chart
    /// sections inline, the type checker timed out on this List.
    @ViewBuilder
    private var quartersSection: some View {
            let quarters = snapshot.quarters(of: town)
            if quarters.count > 1 {
                Section(tr("Recent quarters", "רבעונים אחרונים")) {
                    ForEach(quarters.reversed()) { row in
                        let partial = snapshot.quartersPartialLast
                            && row.index == snapshot.quarterLabels.count - 1
                        HStack {
                            Text(snapshot.quarterLabel(row) + (partial ? tr(" (partial)", " (חלקי)") : ""))
                                .monospacedDigit()
                            Spacer()
                            Text(Fmt.ppm(row.medianPpm)).monospacedDigit()
                            Text(tr("\(row.sales) sales", "\(row.sales) מכירות"))
                                .font(.caption).foregroundStyle(Theme.ink2)
                                .frame(minWidth: 92, alignment: .trailing)
                        }
                        .accessibilityElement(children: .combine)
                    }
                    Text(tr("Median ₪/m² per quarter, shown only for a quarter with at least \(Gate.roomSales) sales. The snapshot's newest quarter runs only to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) and can still move. Individual recent sales by street are on nadlan.ziondata.link; this snapshot holds no address-level sales.",
                            "₪/מ\"ר חציוני לרבעון, מוצג רק לרבעון עם \(Gate.roomSales) מכירות לפחות. הרבעון החדש ביותר מגיע רק עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) ועוד יכול להשתנות. מכירות אחרונות בודדות לפי רחוב נמצאות ב־nadlan.ziondata.link; בנתונים אלה אין מכירות ברמת כתובת."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
    }

    /// Hoods, history chart and all-years table, extracted from
    /// `body` for the type checker (see quartersSection).
    @ViewBuilder
    private var detailSections: some View {
            let townHoods = snapshot.hoods(of: town)
            if !townHoods.isEmpty {
                Section(tr("Neighbourhoods, last 12 months", "שכונות, 12 החודשים האחרונים")) {
                    Text(tr("Records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Tap the town on the map to see these shaded. Most sales first, as on the full site: a neighbourhood needs at least \(Hood.minSales) sales for a figure, and under \(Gate.townSales) the figure rests on a handful.\(townHoods.count > 20 ? " Showing the 20 with most sales of \(townHoods.count)." : "")",
                            "עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). הקישו על היישוב במפה כדי לראות אותן מוצללות. הכי הרבה מכירות תחילה, כמו באתר המלא: שכונה צריכה \(Hood.minSales) מכירות לפחות לנתון, ומתחת ל־\(Gate.townSales) הנתון נשען על קומץ.\(townHoods.count > 20 ? " מוצגות 20 עם הכי הרבה מכירות מתוך \(townHoods.count)." : "")"))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                    ForEach(townHoods.prefix(20)) { hood in
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(hood.name)
                                if let rent = hood.rent {
                                    Text(tr("rent \(Fmt.ils(rent))/mo", "שכירות \(Fmt.ils(rent))/חודש"))
                                        .font(.caption).foregroundStyle(Theme.ink2)
                                }
                            }
                            Spacer()
                            if let ppm = hood.headlinePpm {
                                Text(Fmt.ppm(ppm)).monospacedDigit()
                                Text(tr("\(hood.deals) sales", "\(hood.deals) מכירות"))
                                    .font(.caption).foregroundStyle(Theme.ink2)
                            } else {
                                Text(tr("too few sales (\(hood.deals))", "מעט מדי מכירות (\(hood.deals))"))
                                    .font(.caption).foregroundStyle(Theme.amber)
                            }
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
            }
            if chartRows.count > 1 {
                Section(tr("Median ₪/m² by year", "₪/מ\"ר חציוני לפי שנה")) {
                    Chart(chartRows) { row in
                        LineMark(x: .value(tr("Year", "שנה"), Double(row.year)),
                                 y: .value("₪/m²", row.ppm),
                                 series: .value(tr("Segment", "מקטע"), row.segment))
                            .foregroundStyle(by: .value(tr("Series", "סדרה"), row.series))
                        PointMark(x: .value(tr("Year", "שנה"), Double(row.year)),
                                  y: .value("₪/m²", row.ppm))
                            .foregroundStyle(by: .value(tr("Series", "סדרה"), row.series))
                            .symbolSize(18)
                    }
                    .chartForegroundStyleScale([
                        town.name: Color(hex: Ramp.accent),
                        tr("National", "ארצי"): Theme.ink2,
                    ])
                    .chartXScale(domain: Double(chartRows.map(\.year).min() ?? 1998)...Double(snapshot.meta.latestFullYear))
                    .chartXAxis {
                        AxisMarks(values: .stride(by: 5)) { value in
                            AxisGridLine()
                            AxisValueLabel {
                                if let year = value.as(Double.self) { Text(String(Int(year))) }
                            }
                        }
                    }
                    .chartYAxis {
                        AxisMarks { value in
                            AxisGridLine()
                            AxisValueLabel {
                                if let ppm = value.as(Double.self) { Text(Fmt.ils(ppm)) }
                            }
                        }
                    }
                    .frame(height: 220)
                    HStack(spacing: 16) {
                        Label(town.name, systemImage: "circle.fill")
                            .foregroundStyle(Color(hex: Ramp.accent))
                        Label(tr("National", "ארצי"), systemImage: "circle.fill")
                            .foregroundStyle(Theme.ink2)
                    }
                    .font(.caption)
                    Text(tr("History lines plot years with at least \(Gate.historySales) clean sales, as on the full site, and break where a year is missing or thinner; the headline, rankings and map colour need \(Gate.townSales). Plain medians, not adjusted for size, age or street.",
                            "קווי ההיסטוריה מציגים שנים עם \(Gate.historySales) מכירות נקיות לפחות, כמו באתר המלא, ונקטעים כששנה חסרה או דקה יותר; הכותרת, הדירוג וצבע המפה דורשים \(Gate.townSales). חציונים פשוטים, בלי התאמה לגודל, גיל או רחוב."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
            Section(tr("All years", "כל השנים")) {
                ForEach(snapshot.years(of: town).sorted { $0.year > $1.year }) { row in
                    HStack {
                        Text(String(row.year)).monospacedDigit()
                            .foregroundStyle(row.reliable ? Theme.ink : Theme.ink2)
                        Spacer()
                        Text(Fmt.ppm(row.ppm)).monospacedDigit()
                            .foregroundStyle(row.reliable ? Theme.ink : Theme.ink2)
                        Text(row.reliable
                             ? tr("\(Fmt.count(row.cleanSales)) sales", "\(Fmt.count(row.cleanSales)) מכירות")
                             : tr("\(Fmt.count(row.cleanSales)) sales · few", "\(Fmt.count(row.cleanSales)) מכירות · מעט"))
                            .font(.caption).foregroundStyle(Theme.ink2)
                            .frame(minWidth: 92, alignment: .trailing)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
    }

    /// Rent/yield and prices-by-rooms sections, extracted from
    /// `body` for the type checker (see quartersSection).
    @ViewBuilder
    private var rentAndRoomsSections: some View {
            if let rent = snapshot.rent(of: town),
               rent.rent != nil || rent.yield != nil || !rent.rooms.isEmpty {
                Section(tr("Rent and yield", "שכירות ותשואה")) {
                    if let value = rent.rent {
                        LabeledContent(tr("Average rent a month", "שכירות ממוצעת לחודש"),
                                       value: Fmt.ils(value))
                    }
                    if let change = rent.rentChg {
                        LabeledContent(tr("Rent, change on the year before", "שכירות, שינוי מהשנה הקודמת"),
                                       value: Fmt.pct(change))
                    }
                    if let yield = rent.yield {
                        LabeledContent(tr("Rental yield", "תשואת שכירות"),
                                       value: MapMetric.yield.format(yield))
                    }
                    ForEach(["3", "4", "5"], id: \.self) { rooms in
                        if let value = rent.rooms[rooms] {
                            LabeledContent(tr("\(rooms) rooms, average rent", "\(rooms) חדרים, שכירות ממוצעת"),
                                           value: Fmt.ils(value))
                        }
                    }
                    Text(tr("Rent: Tax Authority averages of rented homes over the last 12 months in this snapshot (records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough))), all sizes unless a room count is shown. Not adjusted for size, age or street, no rental count is published with them, and the yield period is not stated.\(snapshot.passesGate(town) ? "" : " This town is below the \(Gate.townSales)-sale gate, so its rent is not ranked or coloured on the map.")",
                            "ממוצעים של רשות המסים לדירות שהושכרו ב־12 החודשים האחרונים בנתונים אלה (עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough))), כל הגדלים אלא אם צוין מספר חדרים. בלי התאמה לגודל, גיל או רחוב, ולא פורסם מספר השכירויות שמאחוריהם.\(snapshot.passesGate(town) ? "" : " היישוב הזה מתחת לסף \(Gate.townSales) המכירות, ולכן השכירות שלו לא מדורגת ולא צבועה במפה.")"))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }

            let bands = snapshot.roomBands(of: town)
            if !bands.isEmpty {
                Section(tr("Prices by rooms, \(snapshot.roomBandYear ?? snapshot.meta.latestFullYear)",
                           "מחירים לפי חדרים, \(snapshot.roomBandYear ?? snapshot.meta.latestFullYear)")) {
                    ForEach(bands) { band in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(bandLabel(band.band))
                                Spacer()
                                Text(Fmt.ils(band.medianPrice)).monospacedDigit()
                            }
                            Text(tr("median price · \(Fmt.ppm(band.medianPpm)) · typical \(Fmt.area(band.medianArea)) · \(band.sales) sales",
                                    "מחיר חציוני · \(Fmt.ppm(band.medianPpm)) · טיפוסי \(Fmt.area(band.medianArea)) · \(band.sales) מכירות"))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                        .accessibilityElement(children: .combine)
                    }
                    Text(tr("Plain medians of whole-unit sales, shown only for a room size with at least \(Gate.roomSales) sales, as on the full site. A size with fewer sales is left out rather than guessed.",
                            "חציונים פשוטים של מכירות יחידה שלמה, מוצגים רק לגודל חדרים עם \(Gate.roomSales) מכירות לפחות, כמו באתר המלא. גודל עם פחות מכירות מושמט ולא מנוחש."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
    }

    private var headline: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let other = town.otherName {
                Text(other).font(.subheadline).foregroundStyle(Theme.ink2)
            }
            Text(Fmt.ppm(town.ppm)).font(.largeTitle.weight(.bold)).monospacedDigit()
            Text(headlineNote).font(.footnote).foregroundStyle(Theme.ink2)
            // A middle half needs the gate behind it; on a handful of
            // sales it would just repeat the headline twice.
            if snapshot.passesGate(town), let p25 = town.p25Ppm, let p75 = town.p75Ppm {
                Text(tr("Middle half of sales: \(Fmt.ppm(p25)) to \(Fmt.ppm(p75))",
                        "המחצית האמצעית של המכירות: \(Fmt.ppm(p25)) עד \(Fmt.ppm(p75))"))
                    .font(.footnote).foregroundStyle(Theme.ink2)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var headlineNote: String {
        var parts = [tr("Median, \(town.ppmYear)", "חציון, \(town.ppmYear)")]
        if let district = town.districtName { parts.append(district) }
        parts.append(tr("\(Fmt.count(town.cleanSales)) clean sales", "\(Fmt.count(town.cleanSales)) מכירות נקיות"))
        if let ageNote = snapshot.figureAgeNote(of: town) {
            parts.append(ageNote)
        }
        if town.largeHomes {
            parts.append(tr("large or plot-like homes, so ₪/m² is not comparable with apartment towns",
                            "בתים גדולים או דמויי־מגרש, ולכן ה־₪/מ\"ר לא בר־השוואה ליישובי דירות"))
        }
        return parts.joined(separator: " · ")
    }

    private struct ChartRow: Identifiable {
        let series: String
        /// Contiguous-run id: the line breaks across missing/unreliable
        /// years instead of joining over the gap.
        let segment: String
        let year: Int
        let ppm: Double
        var id: String { "\(series)-\(year)" }
    }

    private var chartRows: [ChartRow] {
        let reliable = snapshot.years(of: town)
            .filter { $0.reliable && $0.ppm != nil && $0.year <= snapshot.meta.latestFullYear }
            .sorted { $0.year < $1.year }
        let segmentOf = Dictionary(
            contiguousYearSegments(reliable.map(\.year)).enumerated()
                .flatMap { index, years in years.map { ($0, index) } },
            uniquingKeysWith: { first, _ in first })
        let townRows = reliable.map {
            ChartRow(series: town.name, segment: "town-\(segmentOf[$0.year] ?? 0)",
                     year: $0.year, ppm: $0.ppm!)
        }
        guard townRows.count > 1 else { return townRows }
        let national = snapshot.national
            .filter { $0.reliable && $0.medianPpm != nil && $0.year <= snapshot.meta.latestFullYear }
            .map { ChartRow(series: tr("National", "ארצי"), segment: "national",
                            year: $0.year, ppm: $0.medianPpm!) }
        return townRows + national
    }
}
