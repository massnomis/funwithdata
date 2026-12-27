import Charts
import SwiftUI
import ZiondataKit

struct TownScreen: View {
    let snapshot: Snapshot
    let town: Town
    @State private var estimating = false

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
                Button {
                    estimating = true
                } label: {
                    Label(tr("Estimate a flat here", "הערכת מחיר דירה כאן"), systemImage: "house")
                }
            }

            let townHoods = snapshot.hoods(of: town)
            if !townHoods.isEmpty {
                Section(tr("Neighbourhoods, last 12 months", "שכונות, 12 החודשים האחרונים")) {
                    Text(tr("Records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Tap the town on the map to see these shaded. A neighbourhood needs at least \(Hood.minSales) sales for a figure; below that none is shown.\(townHoods.count > 20 ? " Showing the 20 dearest of \(townHoods.count)." : "")",
                            "עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). הקישו על היישוב במפה כדי לראות אותן מוצללות. שכונה צריכה \(Hood.minSales) מכירות לפחות לנתון; מתחת לזה לא מוצג נתון.\(townHoods.count > 20 ? " מוצגות 20 היקרות מתוך \(townHoods.count)." : "")"))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                    ForEach(townHoods.prefix(20)) { hood in
                        HStack {
                            Text(hood.name)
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
                        town.name: Color(hex: 0x5FB3AD),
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
                            .foregroundStyle(Color(hex: 0x5FB3AD))
                        Label(tr("National", "ארצי"), systemImage: "circle.fill")
                            .foregroundStyle(Theme.ink2)
                    }
                    .font(.caption)
                    Text(tr("Only reliable years are plotted (at least 5 clean sales), and the line breaks where a year is missing or unreliable. Plain medians, not adjusted for size, age or street.",
                            "מוצגות רק שנים אמינות (5 מכירות נקיות לפחות), והקו נקטע כששנה חסרה או לא אמינה. חציונים פשוטים, בלי התאמה לגודל, גיל או רחוב."))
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
    }

    private var headline: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let other = town.otherName {
                Text(other).font(.subheadline).foregroundStyle(Theme.ink2)
            }
            Text(Fmt.ppm(town.ppm)).font(.largeTitle.weight(.bold)).monospacedDigit()
            Text(headlineNote).font(.footnote).foregroundStyle(Theme.ink2)
            // A middle half needs enough sales behind it; on one sale it
            // would just repeat the headline twice.
            if town.reliable, let p25 = town.p25Ppm, let p75 = town.p75Ppm {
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
