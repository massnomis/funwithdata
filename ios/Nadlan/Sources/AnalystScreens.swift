import SwiftUI
import ZiondataKit

// MARK: - Comparables (aggregate, honest about what the bundle holds)

/// Comparables from what the bundle actually holds: town median with
/// its middle half, room-size medians and neighbourhood medians, each
/// with n and period. Street/building closed deals are not in the
/// bundle, so none are shown or invented; adjustments are the user's
/// own percents, summed in the open.
struct CompsScreen: View {
    let snapshot: Snapshot
    @State private var town: Town
    @State private var area = 90.0
    @State private var adjustments = CompAdjustments()

    init(snapshot: Snapshot, town: Town? = nil) {
        self.snapshot = snapshot
        _town = State(initialValue: analystTown(snapshot, initial: town) ?? snapshot.towns[0])
    }

    var body: some View {
        List {
            Section(tr("Comparable medians", "חציונים להשוואה")) {
                AnalystTownButton(snapshot: snapshot, town: $town)
                VStack(alignment: .leading, spacing: 2) {
                    LabeledContent(tr("Flat size", "גודל דירה"), value: Fmt.area(area))
                    Slider(value: $area, in: 30...250, step: 1)
                        .accessibilityLabel(tr("Flat size in square metres", "גודל דירה במ\"ר"))
                }
                SourceLine(text: tr("Closed deals only: Israel Tax Authority records via nadlan2, to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). This bundle holds no street- or building-level sales, so none are shown — individual recent sales are on nadlan.ziondata.link. Asking prices are not closing prices and are never mixed in.",
                                    "עסקאות סגורות בלבד: רשומות רשות המסים דרך nadlan2, עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). בחבילה אין מכירות ברמת רחוב או בניין, ולכן לא מוצגות כאלה — מכירות בודדות אחרונות נמצאות ב־nadlan.ziondata.link. מחירי ביקוש אינם מחירי סגירה ולא מעורבבים."))
            }
            Section(tr("Your adjustments (percent, yours to set)", "ההתאמות שלכם (אחוזים, אתם קובעים)")) {
                adjustmentSlider(tr("Floor", "קומה"), $adjustments.floorPct)
                adjustmentSlider(tr("Building age", "גיל הבניין"), $adjustments.agePct)
                adjustmentSlider(tr("Renovation", "שיפוץ"), $adjustments.renovationPct)
                adjustmentSlider(tr("Parking", "חניה"), $adjustments.parkingPct)
                adjustmentSlider(tr("Mamad (safe room)", "ממ\"ד"), $adjustments.mamadPct)
                LabeledContent(tr("Total adjustment", "סך ההתאמה")) {
                    Text(pctText(adjustments.totalPct)).monospacedDigit().bold()
                }
                SourceLine(text: tr("No hidden model: each percent is yours, they simply add up, and the adjusted figure is median × (1 + total). Set them from what you know of the flat.",
                                    "אין מודל נסתר: כל אחוז שלכם, הם פשוט מתחברים, והנתון המותאם הוא חציון × (1 + הסך). קבעו אותם לפי מה שאתם יודעים על הדירה."))
            }
            Section(tr("Town, \(town.ppmYear)", "יישוב, \(town.ppmYear)")) {
                if let ppm = town.ppm {
                    compRow(title: town.name, ppm: ppm,
                            detail: tr("median · n=\(Fmt.count(town.cleanSales)) clean sales"
                                       + (snapshot.passesGate(town) ? "" : " · below the \(Gate.townSales)-sale gate, reference only"),
                                       "חציון · n=\(Fmt.count(town.cleanSales)) מכירות נקיות"
                                       + (snapshot.passesGate(town) ? "" : " · מתחת לסף \(Gate.townSales) המכירות, לעיון בלבד")))
                    if snapshot.passesGate(town), let p25 = town.p25Ppm, let p75 = town.p75Ppm {
                        SourceLine(text: tr("Middle half (IQR) of \(town.ppmYear) sales: \(Fmt.ppm(p25)) to \(Fmt.ppm(p75)), adjusted \(Fmt.ppm(adjustments.adjusted(ppm: p25))) to \(Fmt.ppm(adjustments.adjusted(ppm: p75))).",
                                            "המחצית האמצעית (IQR) של מכירות \(town.ppmYear): \(Fmt.ppm(p25)) עד \(Fmt.ppm(p75)), מותאם \(Fmt.ppm(adjustments.adjusted(ppm: p25))) עד \(Fmt.ppm(adjustments.adjusted(ppm: p75)))."))
                    }
                } else {
                    Text(tr("No median for this town in the snapshot.", "אין חציון ליישוב הזה בנתונים."))
                        .foregroundStyle(Theme.amber)
                }
            }
            let bands = snapshot.roomBands(of: town)
            if !bands.isEmpty {
                Section(tr("By rooms, \(snapshot.roomBandYear ?? snapshot.meta.latestFullYear)",
                           "לפי חדרים, \(snapshot.roomBandYear ?? snapshot.meta.latestFullYear)")) {
                    ForEach(bands) { band in
                        compRow(title: bandLabel(band.band), ppm: band.medianPpm,
                                detail: tr("median \(Fmt.ils(band.medianPrice)) · typical \(Fmt.area(band.medianArea)) · n=\(band.sales) sales",
                                           "חציון \(Fmt.ils(band.medianPrice)) · טיפוסי \(Fmt.area(band.medianArea)) · n=\(band.sales) מכירות"))
                    }
                    SourceLine(text: tr("Plain medians, shown only at \(Gate.roomSales)+ sales per room size.",
                                        "חציונים פשוטים, מוצגים רק ב־\(Gate.roomSales)+ מכירות לגודל חדרים."))
                }
            }
            let hoods = snapshot.hoods(of: town).filter { $0.headlinePpm != nil }
            if !hoods.isEmpty {
                Section(tr("Neighbourhoods, last 12 months", "שכונות, 12 החודשים האחרונים")) {
                    ForEach(hoods.prefix(20)) { hood in
                        compRow(title: hood.name, ppm: hood.headlinePpm ?? 0,
                                detail: tr("n=\(hood.deals) sales"
                                           + (hood.deals < Gate.townSales ? " · under \(Gate.townSales), treat with care" : "")
                                           + (hood.rent.map { " · rent \(Fmt.ils($0))/mo" } ?? ""),
                                           "n=\(hood.deals) מכירות"
                                           + (hood.deals < Gate.townSales ? " · מתחת ל־\(Gate.townSales), בזהירות" : "")
                                           + (hood.rent.map { " · שכירות \(Fmt.ils($0))/חודש" } ?? "")))
                    }
                    SourceLine(text: tr("Most sales first, never ranked by price on a handful of sales. A hood needs \(Hood.minSales)+ sales for a figure.",
                                        "הכי הרבה מכירות תחילה, בלי דירוג לפי מחיר על קומץ מכירות. שכונה צריכה \(Hood.minSales)+ מכירות לנתון."))
                }
            }
            Section {
                ShareLink(item: AnalystCSV.comps(snapshot: snapshot, town: town,
                                                 adjustments: adjustments, area: area)) {
                    Label(tr("Export comps CSV", "ייצוא השוואות ל־CSV"), systemImage: "square.and.arrow.up")
                }
            }
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Comparables", "מכירות דומות"))
        .navigationBarTitleDisplayMode(.inline)
    }

    private func compRow(title: String, ppm: Double, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(Fmt.ils(adjustments.adjusted(ppm: ppm) * area)).monospacedDigit().bold()
            }
            Text(tr("\(Fmt.ppm(ppm)) median → \(Fmt.ppm(adjustments.adjusted(ppm: ppm))) adjusted · \(detail)",
                    "\(Fmt.ppm(ppm)) חציון ← \(Fmt.ppm(adjustments.adjusted(ppm: ppm))) מותאם · \(detail)"))
                .font(.caption).foregroundStyle(Theme.ink2)
        }
        .accessibilityElement(children: .combine)
    }

    private func adjustmentSlider(_ label: String, _ value: Binding<Double>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            LabeledContent(label, value: pctText(value.wrappedValue))
            Slider(value: value, in: -20...20, step: 0.5).accessibilityLabel(label)
        }
    }

    private func bandLabel(_ band: Int) -> String {
        switch band {
        case 0: return tr("Up to 2.5 rooms", "עד 2.5 חדרים")
        case 1: return tr("3 to 3.5 rooms", "3 עד 3.5 חדרים")
        case 2: return tr("4 to 4.5 rooms", "4 עד 4.5 חדרים")
        default: return tr("5 or more rooms", "5 חדרים ומעלה")
        }
    }

    private func pctText(_ value: Double) -> String {
        (value > 0 ? "+" : "")
            + value.formatted(.number.precision(.fractionLength(0...1)).locale(AppLanguage.locale)) + "%"
    }
}

// MARK: - Yield

/// Yield, solid green (high) → red (low). Towns ranked only through
/// the 30-sale gate; neighbourhood yield needs an assumed flat size,
/// stated on screen, because the bundle has no hood median price.
struct YieldScreen: View {
    let snapshot: Snapshot
    @State private var town: Town
    @State private var assumedArea = 90.0

    init(snapshot: Snapshot) {
        self.snapshot = snapshot
        _town = State(initialValue: analystTown(snapshot, initial: nil) ?? snapshot.towns[0])
    }

    var body: some View {
        let towns = yieldTowns
        let legend = YieldLegendScale.of(towns.compactMap { snapshot.workedOutYieldPct(of: $0) })
        List {
            Section(tr("Town gross yield, worked out", "תשואה גולמית יישובית, מחושבת")) {
                SourceLine(text: tr("Worked out here, from the two figures printed in each row: average rent (Tax Authority, last 12 months in this snapshot, records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)), no rental count published) × 12, over the \(snapshot.meta.latestFullYear) median sale price — you can recompute every chip. Only towns with \(Gate.townSales)+ clean sales are ranked, and ranking and colour use this worked-out figure only. The pipeline yield in each row is the figure published alongside the rent in the bundle; its period and method are not stated, so it is shown only as a cross-check, never ranked, coloured or averaged with the worked-out figure. The two differ because their periods or denominators may differ.",
                                    "מחושב כאן, משני הנתונים המודפסים בכל שורה: שכירות ממוצעת (רשות המסים, 12 החודשים האחרונים בנתונים אלה, עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)), בלי מספר שכירויות שפורסם) × 12, חלקי מחיר המכירה החציוני של \(snapshot.meta.latestFullYear) — אפשר לחשב מחדש כל תג. רק יישובים עם \(Gate.townSales)+ מכירות נקיות מדורגים, והדירוג והצבע משתמשים רק בנתון המחושב הזה. תשואת הצינור בכל שורה היא הנתון שפורסם לצד השכירות בחבילה; התקופה והשיטה שלה לא צוינו, ולכן היא מוצגת רק כבדיקת־צלבה, בלי דירוג, צבע או ממוצע עם הנתון המחושב. הן שונות כי התקופות או המכנים שלהן עשויים להיות שונים."))
                if let legend {
                    yieldLegend(legend)
                }
                ForEach(Array(towns.enumerated()), id: \.element.id) { index, town in
                    if let yield = snapshot.workedOutYieldPct(of: town) {
                        HStack(spacing: 10) {
                            Text("\(index + 1)").foregroundStyle(Theme.ink2).monospacedDigit()
                                .frame(minWidth: 28, alignment: .trailing)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(town.name)
                                Text(tr("rent \(Fmt.ils(snapshot.rent(of: town)?.rent))/mo · median \(Fmt.ils(town.price)) · n=\(Fmt.count(town.cleanSales)) sales, \(snapshot.meta.latestFullYear)"
                                        + (snapshot.rent(of: town)?.yield.map { " · pipeline yield \(yieldText($0)) (published, period/method not stated, cross-check only)" } ?? ""),
                                        "שכירות \(Fmt.ils(snapshot.rent(of: town)?.rent))/חודש · חציון \(Fmt.ils(town.price)) · n=\(Fmt.count(town.cleanSales)) מכירות, \(snapshot.meta.latestFullYear)"
                                        + (snapshot.rent(of: town)?.yield.map { " · תשואת הצינור \(yieldText($0)) (פורסמה, תקופה/שיטה לא צוינו, לבדיקת־צלבה בלבד)" } ?? "")))
                                    .font(.caption).foregroundStyle(Theme.ink2)
                            }
                            Spacer()
                            AnalystChip(text: yieldText(yield),
                                        hex: legend.map {
                                            AnalystColour.highIsGreen(value: yield, lo: $0.clipLo, hi: $0.clipHi)
                                        } ?? AnalystColour.yellow)
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
                if towns.isEmpty {
                    Text(tr("No gate-passing town has both a rent and a median price in this snapshot.",
                            "לאף יישוב שעובר את הסף אין גם שכירות וגם מחיר חציוני בנתונים אלה."))
                        .foregroundStyle(Theme.amber)
                }
            }
            hoodYieldSection
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Yield", "תשואה"))
        .navigationBarTitleDisplayMode(.inline)
    }

    private var yieldTowns: [Town] {
        snapshot.ranked
            .filter { snapshot.workedOutYieldPct(of: $0) != nil }
            .sorted { (snapshot.workedOutYieldPct(of: $0) ?? 0)
                    > (snapshot.workedOutYieldPct(of: $1) ?? 0) }
    }

    private var hoodYieldSection: some View {
        let hoods = snapshot.hoods(of: town)
            .filter { $0.deals >= Gate.townSales
                      && snapshot.hoodYieldPct($0, assumedArea: assumedArea) != nil }
            .sorted { (snapshot.hoodYieldPct($0, assumedArea: assumedArea) ?? 0)
                    > (snapshot.hoodYieldPct($1, assumedArea: assumedArea) ?? 0) }
        let legend = YieldLegendScale.of(hoods.compactMap {
            snapshot.hoodYieldPct($0, assumedArea: assumedArea)
        })
        return Section(tr("Neighbourhood yield in one town", "תשואת שכונות ביישוב אחד")) {
            AnalystTownButton(snapshot: snapshot, town: $town)
            VStack(alignment: .leading, spacing: 2) {
                LabeledContent(tr("Assumed flat size", "גודל דירה מונח"), value: Fmt.area(assumedArea))
                Slider(value: $assumedArea, in: 40...200, step: 1)
                    .accessibilityLabel(tr("Assumed flat size in square metres", "גודל דירה מונח במ\"ר"))
            }
            SourceLine(text: tr("Hood rent × 12 over (hood median ₪/m² × your assumed size), last 12 months, records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). The bundle holds no hood median price, so the size is your stated assumption. Only hoods with \(Gate.townSales)+ sales are ranked; thinner hoods are not hidden — they are on the town screen, unranked.",
                                "שכירות שכונתית × 12 חלקי (חציון שכונתי ₪/מ\"ר × הגודל שהנחתם), 12 החודשים האחרונים, עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). בחבילה אין מחיר חציוני שכונתי, ולכן הגודל הוא הנחה מוצהרת שלכם. רק שכונות עם \(Gate.townSales)+ מכירות מדורגות; שכונות דקות יותר לא מוסתרות — הן במסך היישוב, בלי דירוג."))
            if let legend {
                yieldLegend(legend)
            }
            if hoods.isEmpty {
                Text(tr("No neighbourhood in \(town.name) has \(Gate.townSales)+ sales, a median and a rent in this snapshot.",
                        "לאף שכונה ב\(town.name) אין \(Gate.townSales)+ מכירות, חציון ושכירות בנתונים אלה."))
                    .foregroundStyle(Theme.amber)
            }
            ForEach(hoods) { hood in
                if let yield = snapshot.hoodYieldPct(hood, assumedArea: assumedArea) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(hood.name)
                            Text(tr("\(Fmt.ppm(hood.headlinePpm)) · rent \(Fmt.ils(hood.rent))/mo · n=\(hood.deals) sales",
                                    "\(Fmt.ppm(hood.headlinePpm)) · שכירות \(Fmt.ils(hood.rent))/חודש · n=\(hood.deals) מכירות"))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                        Spacer()
                        AnalystChip(text: yieldText(yield),
                                    hex: legend.map {
                                        AnalystColour.highIsGreen(value: yield, lo: $0.clipLo, hi: $0.clipHi)
                                    } ?? AnalystColour.yellow)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }

    /// Legend covering the full range in the list: the gradient
    /// ends are the 5th/95th-percentile clip points, labelled
    /// ≤ / ≥ when values beyond them take the solid end colour,
    /// and the real extremes are printed underneath.
    private func yieldLegend(_ legend: YieldLegendScale) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text((legend.clipsLow ? "≤" : "") + yieldText(legend.clipLo))
                    .monospacedDigit()
                LinearGradient(colors: HeatRamp.legendStops(inverted: true).map { Color(hex: $0) },
                               startPoint: .leading, endPoint: .trailing)
                    .frame(height: 10).clipShape(Capsule())
                Text((legend.clipsHigh ? "≥" : "") + yieldText(legend.clipHi))
                    .monospacedDigit()
            }
            // The gradient row stays left-to-right in Hebrew too:
            // red/low on the left, green/high on the right, so the
            // ≤ / ≥ labels always sit beside their own colour.
            .environment(\.layoutDirection, .leftToRight)
            Text(tr("Solid red is low, solid green high. Full range in this list: \(yieldText(legend.fullLo)) to \(yieldText(legend.fullHi)). Colours clip at the 5th–95th percentile (\(yieldText(legend.clipLo))–\(yieldText(legend.clipHi))), so anything beyond takes the solid end colour; the figure is printed in every chip.",
                    "אדום מלא נמוך, ירוק מלא גבוה. הטווח המלא ברשימה זו: \(yieldText(legend.fullLo)) עד \(yieldText(legend.fullHi)). הצבעים נחתכים באחוזון ה־5–95 (\(yieldText(legend.clipLo))–\(yieldText(legend.clipHi))), ולכן כל מה שמעבר מקבל את צבע הקצה המלא; הנתון מודפס בכל תג."))
                .font(.caption)
        }
        .font(.caption).foregroundStyle(Theme.ink2)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Yield colour scale, red \(yieldText(legend.clipLo))\(legend.clipsLow ? " or below" : "") to green \(yieldText(legend.clipHi))\(legend.clipsHigh ? " or above" : ""). Full range \(yieldText(legend.fullLo)) to \(yieldText(legend.fullHi)).",
                               "סולם צבעי תשואה, אדום \(yieldText(legend.clipLo))\(legend.clipsLow ? " ומטה" : "") עד ירוק \(yieldText(legend.clipHi))\(legend.clipsHigh ? " ומעלה" : ""). טווח מלא \(yieldText(legend.fullLo)) עד \(yieldText(legend.fullHi))."))
    }

    private func yieldText(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(2)).locale(AppLanguage.locale)) + "%"
    }
}

// MARK: - Momentum

/// Price and volume momentum, gated, with the quarter path. History,
/// not a forecast.
struct MomentumScreen: View {
    let snapshot: Snapshot
    @State private var town: Town

    init(snapshot: Snapshot, town: Town? = nil) {
        self.snapshot = snapshot
        _town = State(initialValue: analystTown(snapshot, initial: town) ?? snapshot.towns[0])
    }

    var body: some View {
        List {
            Section {
                AnalystTownButton(snapshot: snapshot, town: $town)
                SourceLine(text: tr("Median ₪/m² and clean-sales volume, Israel Tax Authority closed deals via nadlan2, records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). A change shows only when both years have \(Gate.townSales)+ sales. Past movement is not a forecast. Chips follow the map convention: solid green falling, solid red rising.",
                                    "₪/מ\"ר חציוני ונפח מכירות נקיות, עסקאות סגורות של רשות המסים דרך nadlan2, עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). שינוי מוצג רק כששתי השנים עם \(Gate.townSales)+ מכירות. תנועה בעבר אינה תחזית."))
            }
            Section(tr("Change to \(snapshot.meta.latestFullYear)", "שינוי עד \(snapshot.meta.latestFullYear)")) {
                ForEach([1, 3, 5], id: \.self) { years in
                    momentumRow(snapshot.momentum(of: town, years: years))
                }
            }
            let quarters = snapshot.quarters(of: town)
            if quarters.count > 1 {
                Section(tr("Recent quarters", "רבעונים אחרונים")) {
                    ForEach(quarters.reversed()) { row in
                        let partial = snapshot.quartersPartialLast
                            && row.index == snapshot.quarterLabels.count - 1
                        HStack {
                            Text(snapshot.quarterLabel(row)
                                 + (partial ? tr(" (partial)", " (חלקי)") : ""))
                                .monospacedDigit()
                            Spacer()
                            Text(Fmt.ppm(row.medianPpm)).monospacedDigit()
                            Text(tr("n=\(row.sales)", "n=\(row.sales)"))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                        .accessibilityElement(children: .combine)
                    }
                    SourceLine(text: tr("Quarter medians shown only at \(Gate.roomSales)+ sales; the newest quarter runs only to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) and can still move.",
                                        "חציוני רבעון מוצגים רק ב־\(Gate.roomSales)+ מכירות; הרבעון החדש ביותר מגיע רק עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)) ועוד יכול להשתנות."))
                }
            }
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Momentum", "מומנטום"))
        .navigationBarTitleDisplayMode(.inline)
    }

    private func momentumRow(_ momentum: Momentum) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(tr("\(momentum.years) year\(momentum.years == 1 ? "" : "s")",
                        "\(momentum.years) שנים"))
                Spacer()
                if let change = momentum.ppmChangePct {
                    AnalystChip(text: Fmt.pct(change), hex: AnalystColour.change(change, bound: 25))
                } else {
                    Text(tr("not shown — under \(Gate.townSales) sales in a year",
                            "לא מוצג — מתחת ל־\(Gate.townSales) מכירות בשנה"))
                        .font(.caption).foregroundStyle(Theme.amber)
                }
            }
            Text(detail(momentum)).font(.caption).foregroundStyle(Theme.ink2)
        }
        .accessibilityElement(children: .combine)
    }

    private func detail(_ momentum: Momentum) -> String {
        let fromYear = snapshot.meta.latestFullYear - momentum.years
        var parts = [tr("\(fromYear) n=\(Fmt.count(momentum.fromSales)) → \(snapshot.meta.latestFullYear) n=\(Fmt.count(momentum.toSales))",
                        "\(fromYear) n=\(Fmt.count(momentum.fromSales)) ← \(snapshot.meta.latestFullYear) n=\(Fmt.count(momentum.toSales))")]
        if let volume = momentum.volumeChangePct {
            parts.append(tr("volume \(Fmt.pct(volume))", "נפח \(Fmt.pct(volume))"))
        }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Risk

/// Risk card: what is known from the bundle, and plainly what is not.
/// Unknown stays unknown — no guessed building age, flood, arnona or
/// socioeconomic cluster, and no supply layer without a lawful source.
struct RiskScreen: View {
    let snapshot: Snapshot
    @State private var town: Town

    init(snapshot: Snapshot, town: Town? = nil) {
        self.snapshot = snapshot
        _town = State(initialValue: analystTown(snapshot, initial: town) ?? snapshot.towns[0])
    }

    var body: some View {
        List {
            Section {
                AnalystTownButton(snapshot: snapshot, town: $town)
                SourceLine(text: tr("From the bundled snapshot, records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Anything not in it is marked unknown or not shown yet, with why.",
                                    "מתוך הנתונים בחבילה, עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). כל מה שאינו בהם מסומן כלא ידוע או כלא מוצג עדיין, עם הסיבה."))
            }
            Section(tr("Known from the data", "ידוע מהנתונים")) {
                riskRow(tr("Sample behind the median", "המדגם מאחורי החציון"),
                        value: tr("n=\(Fmt.count(town.cleanSales)) clean sales, \(town.ppmYear)",
                                  "n=\(Fmt.count(town.cleanSales)) מכירות נקיות, \(town.ppmYear)"),
                        note: snapshot.passesGate(town)
                            ? tr("Passes the \(Gate.townSales)-sale gate.", "עובר את סף \(Gate.townSales) המכירות.")
                            : tr("Under the \(Gate.townSales)-sale gate: the median can swing on a handful of sales.",
                                 "מתחת לסף \(Gate.townSales) המכירות: החציון יכול להתנדנד על קומץ מכירות."))
                if snapshot.passesGate(town), let ppm = town.ppm, ppm > 0,
                   let p25 = town.p25Ppm, let p75 = town.p75Ppm {
                    riskRow(tr("Spread of sales (IQR)", "פיזור המכירות (IQR)"),
                            value: tr("\(Fmt.ppm(p25)) to \(Fmt.ppm(p75))", "\(Fmt.ppm(p25)) עד \(Fmt.ppm(p75))"),
                            note: tr("Middle half is \(Int(((p75 - p25) / ppm * 100).rounded()))% of the median — wider means street and condition matter more than the town figure.",
                                     "המחצית האמצעית היא \(Int(((p75 - p25) / ppm * 100).rounded()))% מהחציון — רחב יותר פירושו שהרחוב והמצב חשובים יותר מהנתון היישובי."))
                }
                if let yield = snapshot.workedOutYieldPct(of: town) {
                    riskRow(tr("Gross yield, worked out", "תשואה גולמית, מחושבת"),
                            value: yield.formatted(.number.precision(.fractionLength(2))
                                .locale(AppLanguage.locale)) + "%",
                            note: tr("Rent average (last 12 months, no rental count published) over \(snapshot.meta.latestFullYear) median price, before vacancy, costs, tax and mortgage.",
                                     "ממוצע שכירות (12 חודשים אחרונים, בלי מספר שכירויות שפורסם) חלקי מחיר חציוני של \(snapshot.meta.latestFullYear), לפני ריקות, עלויות, מס ומשכנתה."))
                }
                let momentum = snapshot.momentum(of: town, years: 1)
                riskRow(tr("One-year momentum", "מומנטום שנתי"),
                        value: momentum.ppmChangePct.map { Fmt.pct($0) }
                            ?? tr("not shown", "לא מוצג"),
                        note: momentum.ppmChangePct == nil
                            ? tr("Under \(Gate.townSales) sales in a year behind it.", "מתחת ל־\(Gate.townSales) מכירות בשנה שמאחוריו.")
                            : tr("Median change \(snapshot.meta.latestFullYear - 1) to \(snapshot.meta.latestFullYear), n=\(Fmt.count(momentum.fromSales)) → n=\(Fmt.count(momentum.toSales)). History, not a forecast.",
                                 "שינוי חציון \(snapshot.meta.latestFullYear - 1) עד \(snapshot.meta.latestFullYear), n=\(Fmt.count(momentum.fromSales)) ← n=\(Fmt.count(momentum.toSales)). היסטוריה, לא תחזית."))
                if town.largeHomes {
                    riskRow(tr("Large homes", "בתים גדולים"),
                            value: tr("typical sale over 250 m²", "מכירה טיפוסית מעל 250 מ\"ר"),
                            note: tr("₪/m² here is not comparable with apartment towns.", "ה־₪/מ\"ר כאן לא בר־השוואה ליישובי דירות."))
                }
            }
            Section(tr("Unknown / not shown yet — why", "לא ידוע / לא מוצג עדיין — למה")) {
                unknownRow(tr("Building age", "גיל הבניין"),
                           tr("Not in this bundle. Parcel/building layers wait on the GovMap token and its terms.",
                              "אינו בחבילה. שכבות חלקות/בניינים ממתינות למפתח GovMap ולתנאיו."))
                unknownRow(tr("Flood risk", "סיכון הצפה"),
                           tr("No lawful flood layer is bundled, so none is shown or guessed.",
                              "אין שכבת הצפה חוקית בחבילה, ולכן לא מוצגת ולא מנוחשת."))
                unknownRow(tr("Arnona (municipal tax)", "ארנונה"),
                           tr("Not in this bundle; check the municipality's current rates for the address.",
                              "אינה בחבילה; בדקו את תעריפי הרשות העדכניים לכתובת."))
                unknownRow(tr("CBS socioeconomic cluster", "אשכול חברתי־כלכלי של הלמ\"ס"),
                           tr("Not bundled with this snapshot, so it is not shown rather than approximated.",
                              "אינו בחבילה עם נתונים אלה, ולכן לא מוצג במקום קירוב."))
                unknownRow(tr("Supply pipeline: permits, Tama, metro", "צנרת היצע: היתרים, תמ\"א, מטרו"),
                           tr("No dated, lawful open layer for these is in the bundle yet. Absent, not zero.",
                              "אין עדיין בחבילה שכבה פתוחה וחוקית מתוארכת לאלה. חסר, לא אפס."))
                unknownRow(tr("Asking prices / days on market", "מחירי ביקוש / ימים בשוק"),
                           tr("Listing data needs permission that has been requested, not granted. Nothing is scraped or invented; asking is not closing.",
                              "נתוני מודעות דורשים הרשאה שהתבקשה ולא ניתנה. שום דבר לא נגרד ולא מומצא; ביקוש אינו סגירה."))
            }
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Risk card", "כרטיס סיכון"))
        .navigationBarTitleDisplayMode(.inline)
    }

    private func riskRow(_ label: String, value: String, note: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            LabeledContent(label) { Text(value).monospacedDigit() }
            Text(note).font(.caption).foregroundStyle(Theme.ink2)
        }
        .accessibilityElement(children: .combine)
    }

    private func unknownRow(_ label: String, _ why: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            LabeledContent(label) {
                Text(tr("unknown", "לא ידוע")).foregroundStyle(Theme.amber)
            }
            Text(why).font(.caption).foregroundStyle(Theme.ink2)
        }
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Scenario compare (2–4 towns, shared assumptions)

struct ScenarioScreen: View {
    let snapshot: Snapshot
    @State private var towns: [Town]
    @State private var picking = false
    @State private var ratePct = 4.8
    @State private var equityPct = 30.0

    init(snapshot: Snapshot) {
        self.snapshot = snapshot
        let start = [3000, 5000, 4000].compactMap { snapshot.byCode[$0] }
        _towns = State(initialValue: start.isEmpty
                       ? Array(snapshot.ranked.prefix(2)) : start)
    }

    var body: some View {
        List {
            Section(tr("Towns (2–4)", "יישובים (2–4)")) {
                ForEach(towns) { town in
                    HStack {
                        TownRow(snapshot: snapshot, town: town)
                        Button {
                            towns.removeAll { $0.code == town.code }
                        } label: { Image(systemName: "minus.circle") }
                            .disabled(towns.count <= 2)
                            .accessibilityLabel(tr("Remove \(town.name)", "הסרת \(town.name)"))
                    }
                }
                if towns.count < 4 {
                    Button { picking = true } label: {
                        Label(tr("Add a town", "הוספת יישוב"), systemImage: "plus.circle")
                    }
                }
                VStack(alignment: .leading, spacing: 2) {
                    LabeledContent(tr("Mortgage rate for all", "ריבית משכנתה לכולם"),
                                   value: pctText(ratePct))
                    Slider(value: $ratePct, in: 0...10, step: 0.1)
                        .accessibilityLabel(tr("Mortgage rate", "ריבית משכנתה"))
                    LabeledContent(tr("Equity share for all", "חלק הון עצמי לכולם"),
                                   value: pctText(equityPct))
                    Slider(value: $equityPct, in: 10...100, step: 5)
                        .accessibilityLabel(tr("Equity share", "חלק הון עצמי"))
                }
                SourceLine(text: assumptionsText)
            }
            Section(tr("Side by side, \(snapshot.meta.latestFullYear) unless labelled",
                       "זה לצד זה, \(snapshot.meta.latestFullYear) אלא אם מסומן אחרת")) {
                ForEach(towns) { town in
                    scenarioCard(town)
                }
                SourceLine(text: tr("Closed-deal medians and rent averages: Israel Tax Authority via nadlan2, records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Rent is the last-12-months average, no rental count published. Changes show only through the \(Gate.townSales)-sale gate both years.",
                                    "חציוני עסקאות סגורות וממוצעי שכירות: רשות המסים דרך nadlan2, עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). השכירות היא ממוצע 12 החודשים האחרונים, בלי מספר שכירויות שפורסם. שינויים מוצגים רק דרך סף \(Gate.townSales) המכירות בשתי השנים."))
            }
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Scenario compare", "השוואת תרחישים"))
        .navigationBarTitleDisplayMode(.inline)
        .sheet(isPresented: $picking) {
            TownPicker(snapshot: snapshot) { picked in
                if towns.count < 4, !towns.contains(where: { $0.code == picked.code }) {
                    towns.append(picked)
                }
                picking = false
            }
        }
    }

    private func scenarioCard(_ town: Town) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(town.name).font(.headline)
            row(tr("Median ₪/m² (n=\(Fmt.count(town.cleanSales)))", "₪/מ\"ר חציוני (n=\(Fmt.count(town.cleanSales)))"),
                Fmt.ppm(town.ppm))
            row(tr("Median price", "מחיר חציוני"), Fmt.ils(town.price))
            row(tr("Average rent /mo", "שכירות ממוצעת /חודש"),
                Fmt.ils(snapshot.rent(of: town)?.rent))
            row(tr("Gross yield, worked out", "תשואה גולמית, מחושבת"),
                snapshot.workedOutYieldPct(of: town).map { pctText($0) } ?? "–")
            row(tr("Change 1y / 5y", "שינוי שנה / 5 שנים"),
                "\(Fmt.pct(snapshot.change1y(of: town))) / \(Fmt.pct(snapshot.change5y(of: town)))")
            row(tr("Estimate, 90 m²", "הערכה, 90 מ\"ר"), estimateText(town))
            if let derivation = estimateDerivation(town) {
                Text(derivation).font(.caption).foregroundStyle(Theme.ink2)
            }
            if let deal = deal(of: town) {
                HStack {
                    Text(tr("Monthly cashflow at median", "תזרים חודשי בחציון"))
                        .foregroundStyle(Theme.ink2)
                    Spacer()
                    AnalystChip(text: Fmt.ils(deal.result.monthlyCashflow),
                                hex: deal.result.monthlyCashflow >= 0
                                    ? AnalystColour.green : AnalystColour.red)
                }
                Text(cashflowDerivation(town, deal: deal))
                    .font(.caption).foregroundStyle(Theme.ink2)
            } else {
                row(tr("Monthly cashflow at median", "תזרים חודשי בחציון"), "–")
                Text(tr("No cashflow: this town is under the \(Gate.townSales)-sale gate or has no median price / average rent in the snapshot, so none is guessed.",
                        "אין תזרים: היישוב מתחת לסף \(Gate.townSales) המכירות או שאין לו מחיר חציוני / שכירות ממוצעת בנתונים, ולכן לא מנוחש."))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            if !snapshot.passesGate(town) {
                Text(tr("Under the \(Gate.townSales)-sale gate: figures are reference only, unranked.",
                        "מתחת לסף \(Gate.townSales) המכירות: הנתונים לעיון בלבד, בלי דירוג."))
                    .font(.caption).foregroundStyle(Theme.amber)
            }
        }
        .accessibilityElement(children: .combine)
    }

    /// Every assumption behind the cashflow chips, printed: the two
    /// sliders above plus the fixed dated defaults from
    /// `ScenarioMaths`. Nothing else is in the maths.
    private var assumptionsText: String {
        tr("Cashflow maths, same for every town (starting assumptions dated \(AnalystDefaults.dated), change the rest in the deal calculator): price = the town's \(snapshot.meta.latestFullYear) median sale price, rent = its last-12-months average rent, equity \(pctText(equityPct)) of price, the rest borrowed at \(pctText(ratePct)) a year over \(Int(ScenarioMaths.mortgageYears)) years, vacancy \(pctText(ScenarioMaths.vacancyPct)), maintenance \(Fmt.ils(ScenarioMaths.monthlyMaintenance))/mo, insurance \(Fmt.ils(ScenarioMaths.monthlyInsurance))/mo, management \(pctText(ScenarioMaths.managementPct)). Monthly cashflow = rent × (1 − vacancy) − maintenance − insurance − mortgage payment. Purchase tax (\(pctText(ScenarioMaths.purchaseTaxPct)) of price) and fees (\(Fmt.ils(ScenarioMaths.fees))) are cash in at purchase, not in the monthly figure. A town without a gate-passing median and rent shows a dash, never a guess.",
           "חישוב התזרים, זהה לכל יישוב (הנחות פתיחה מתאריך \(AnalystDefaults.dated), את השאר אפשר לשנות במחשבון העסקה): מחיר = מחיר המכירה החציוני של היישוב ב־\(snapshot.meta.latestFullYear), שכירות = השכירות הממוצעת שלו ב־12 החודשים האחרונים, הון עצמי \(pctText(equityPct)) מהמחיר, השאר בהלוואה ב־\(pctText(ratePct)) בשנה על פני \(Int(ScenarioMaths.mortgageYears)) שנים, ריקות \(pctText(ScenarioMaths.vacancyPct)), תחזוקה \(Fmt.ils(ScenarioMaths.monthlyMaintenance))/חודש, ביטוח \(Fmt.ils(ScenarioMaths.monthlyInsurance))/חודש, ניהול \(pctText(ScenarioMaths.managementPct)). תזרים חודשי = שכירות × (1 − ריקות) − תחזוקה − ביטוח − תשלום משכנתה. מס רכישה (\(pctText(ScenarioMaths.purchaseTaxPct)) מהמחיר) והוצאות (\(Fmt.ils(ScenarioMaths.fees))) הם מזומן ברכישה, לא בנתון החודשי. יישוב בלי חציון שעובר את הסף ושכירות מציג מקף, לא ניחוש.")
    }

    private func deal(of town: Town) -> (inputs: DealInputs, result: DealResult)? {
        guard snapshot.passesGate(town), let price = town.price, price > 0,
              let rent = snapshot.rent(of: town)?.rent, rent > 0 else { return nil }
        let inputs = ScenarioMaths.inputs(price: price, rent: rent,
                                          ratePct: ratePct, equityPct: equityPct)
        return (inputs, DealCalculator.result(inputs))
    }

    private func cashflowDerivation(_ town: Town,
                                    deal: (inputs: DealInputs, result: DealResult)) -> String {
        let collected = deal.inputs.monthlyRent * (1 - ScenarioMaths.vacancyPct / 100)
        return tr("Cashflow: rent \(Fmt.ils(deal.inputs.monthlyRent)) × \(pctText(100 - ScenarioMaths.vacancyPct)) collected = \(Fmt.ils(collected)), minus maintenance+insurance \(Fmt.ils(ScenarioMaths.monthlyMaintenance + ScenarioMaths.monthlyInsurance)), minus mortgage \(Fmt.ils(deal.result.monthlyPayment))/mo on a \(Fmt.ils(deal.result.loan)) loan (\(pctText(100 - equityPct)) of median, \(pctText(ratePct)), \(Int(ScenarioMaths.mortgageYears))y) = \(Fmt.ils(deal.result.monthlyCashflow))/mo. Gross yield above is rent × 12 / median price, before vacancy and costs.",
                  "תזרים: שכירות \(Fmt.ils(deal.inputs.monthlyRent)) × \(pctText(100 - ScenarioMaths.vacancyPct)) שנגבה = \(Fmt.ils(collected)), פחות תחזוקה+ביטוח \(Fmt.ils(ScenarioMaths.monthlyMaintenance + ScenarioMaths.monthlyInsurance)), פחות משכנתה \(Fmt.ils(deal.result.monthlyPayment))/חודש על הלוואה של \(Fmt.ils(deal.result.loan)) (\(pctText(100 - equityPct)) מהחציון, \(pctText(ratePct)), \(Int(ScenarioMaths.mortgageYears)) שנים) = \(Fmt.ils(deal.result.monthlyCashflow))/חודש. התשואה הגולמית למעלה היא שכירות × 12 / מחיר חציוני, לפני ריקות ועלויות.")
    }

    private func estimateText(_ town: Town) -> String {
        guard let estimate = Estimate.make(snapshot: snapshot, town: town,
                                           area: ScenarioMaths.estimateArea,
                                           builtYear: nil, isNew: false)
        else { return "–" }
        return Fmt.ils(estimate.mid) + (estimate.usesTown ? "" : tr(" (national)", " (ארצי)"))
    }

    /// How the 90 m² estimate is derived, with this town's own
    /// numbers: base median ₪/m² × typical size × size factor.
    private func estimateDerivation(_ town: Town) -> String? {
        guard let estimate = Estimate.make(snapshot: snapshot, town: town,
                                           area: ScenarioMaths.estimateArea,
                                           builtYear: nil, isNew: false)
        else { return nil }
        let elasticity = snapshot.meta.hedonic.coefficients.areaElasticity
        let factor = estimate.areaFactor.formatted(
            .number.precision(.fractionLength(2)).locale(AppLanguage.locale))
        let base = estimate.usesTown
            ? tr("\(town.name)'s \(snapshot.meta.latestFullYear) median \(Fmt.ppm(estimate.basePpm)) (n=\(Fmt.count(town.cleanSales)))",
                 "החציון של \(town.name) ב־\(snapshot.meta.latestFullYear) \(Fmt.ppm(estimate.basePpm)) (n=\(Fmt.count(town.cleanSales)))")
            : tr("the national \(snapshot.meta.latestFullYear) median \(Fmt.ppm(estimate.basePpm)) (this town is under the \(Gate.townSales)-sale gate)",
                 "החציון הארצי ב־\(snapshot.meta.latestFullYear) \(Fmt.ppm(estimate.basePpm)) (היישוב מתחת לסף \(Gate.townSales) המכירות)")
        return tr("90 m² derivation: \(base) × typical size \(Fmt.area(estimate.typicalArea)) × size factor ×\(factor) (90 vs \(Fmt.area(estimate.typicalArea)), elasticity \(elasticity)) = \(Fmt.ils(estimate.mid)), rounded to \(Fmt.ils(1000)). No age or new-build adjustment. Not a valuation — it does not know street, floor or condition.",
                  "גזירת 90 מ\"ר: \(base) × גודל טיפוסי \(Fmt.area(estimate.typicalArea)) × מקדם גודל ×\(factor) (90 מול \(Fmt.area(estimate.typicalArea)), גמישות \(elasticity)) = \(Fmt.ils(estimate.mid)), מעוגל ל־\(Fmt.ils(1000)). בלי התאמת גיל או בנייה חדשה. לא הערכת שווי — לא מכיר רחוב, קומה או מצב.")
    }

    private func row(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label).foregroundStyle(Theme.ink2)
            Spacer()
            Text(value).monospacedDigit()
        }
    }

    private func pctText(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0...1)).locale(AppLanguage.locale)) + "%"
    }
}

// MARK: - Watchlist (local only)

struct WatchlistScreen: View {
    let snapshot: Snapshot
    @State private var items: [WatchItem] = WatchlistStore.load()
    @State private var picking = false

    var body: some View {
        List {
            Section {
                SourceLine(text: tr("Saved on this phone only — no account, nothing leaves the device. On open, each saved figure is checked against the bundled snapshot (records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough))); there are no push alerts until accounts/push are approved.",
                                    "נשמר בטלפון הזה בלבד — בלי חשבון, שום דבר לא עוזב את המכשיר. בפתיחה, כל נתון שמור נבדק מול הנתונים בחבילה (עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough))); אין התראות דחיפה עד שיאושרו חשבונות/דחיפה."))
                Button { picking = true } label: {
                    Label(tr("Watch a town", "מעקב אחר יישוב"), systemImage: "plus.circle")
                }
            }
            if items.isEmpty {
                Section {
                    Text(tr("Nothing watched yet. Add a town here, or tap Watch on a town screen.",
                            "אין עדיין מעקב. הוסיפו יישוב כאן, או הקישו מעקב במסך יישוב."))
                        .foregroundStyle(Theme.ink2)
                }
            } else {
                Section(tr("Watching (\(items.count))", "במעקב (\(items.count))")) {
                    ForEach(items) { item in
                        watchRow(item)
                    }
                    .onDelete { offsets in
                        items.remove(atOffsets: offsets)
                        WatchlistStore.save(items)
                    }
                }
                Section {
                    ShareLink(item: AnalystCSV.watchlist(snapshot: snapshot, items: items)) {
                        Label(tr("Export watchlist CSV", "ייצוא רשימת מעקב ל־CSV"),
                              systemImage: "square.and.arrow.up")
                    }
                }
            }
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Watchlist", "רשימת מעקב"))
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { items = WatchlistStore.load() }
        .sheet(isPresented: $picking) {
            TownPicker(snapshot: snapshot) { picked in
                let item = WatchItem(townCode: picked.code, hoodName: nil,
                                     savedPpm: picked.ppm,
                                     savedDealsThrough: snapshot.meta.dealsThrough)
                if !items.contains(where: { $0.id == item.id }) {
                    items.append(item)
                    WatchlistStore.save(items)
                }
                picking = false
            }
        }
    }

    private func watchRow(_ item: WatchItem) -> some View {
        let town = snapshot.byCode[item.townCode]
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text((town?.name ?? String(item.townCode))
                     + (item.hoodName.map { " · \($0)" } ?? ""))
                    .font(.headline)
                Spacer()
                Text(Fmt.ppm(town?.ppm)).monospacedDigit()
            }
            Text(status(item, town: town)).font(.caption).foregroundStyle(Theme.ink2)
            if !item.note.isEmpty {
                Text(item.note).font(.caption).foregroundStyle(Theme.ink2)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private func status(_ item: WatchItem, town: Town?) -> String {
        guard let town else {
            return tr("Town no longer in the bundled snapshot.", "היישוב כבר לא בנתונים בחבילה.")
        }
        let base = tr("\(town.ppmYear) median · n=\(Fmt.count(town.cleanSales)) clean sales",
                      "חציון \(town.ppmYear) · n=\(Fmt.count(town.cleanSales)) מכירות נקיות")
        if item.savedDealsThrough == snapshot.meta.dealsThrough {
            return base + tr(" · same snapshot as when saved", " · אותם נתונים כמו בשמירה")
        }
        if let saved = item.savedPpm, let now = town.ppm, saved > 0 {
            return base + tr(" · \(Fmt.pct((now / saved - 1) * 100)) since saved (records to \(item.savedDealsThrough))",
                             " · \(Fmt.pct((now / saved - 1) * 100)) מאז השמירה (עסקאות עד \(item.savedDealsThrough))")
        }
        return base
    }
}
