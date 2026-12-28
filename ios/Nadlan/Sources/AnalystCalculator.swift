import SwiftUI
import ZiondataKit

/// Shared analyst chrome: every figure carries source · period · n,
/// and anything the bundle does not hold says so instead of guessing.
struct SourceLine: View {
    let text: String
    var body: some View {
        Text(text).font(.footnote).foregroundStyle(Theme.ink2)
    }
}

func analystTown(_ snapshot: Snapshot, initial: Town?) -> Town? {
    if let initial { return initial }
    if let code = Launch.value("analystTown").flatMap(Int.init),
       let town = snapshot.byCode[code] { return town }
    return snapshot.byCode[3000] ?? snapshot.ranked.first ?? snapshot.towns.first
}

/// A town picker row reused by the analyst screens.
struct AnalystTownButton: View {
    let snapshot: Snapshot
    @Binding var town: Town
    @State private var picking = false

    var body: some View {
        Button { picking = true } label: {
            LabeledContent(tr("Town", "יישוב")) {
                Text(town.name + (snapshot.passesGate(town)
                     ? "" : tr(" (under \(Gate.townSales) sales)", " (מתחת ל־\(Gate.townSales) מכירות)")))
            }
        }
        .foregroundStyle(Theme.ink)
        .accessibilityHint(tr("Opens the town picker", "פותח את בחירת היישוב"))
        .sheet(isPresented: $picking) {
            TownPicker(snapshot: snapshot) { picked in
                town = picked
                picking = false
            }
        }
    }
}

/// Solid green→red chip. Colour is never the only signal: the figure
/// itself is always printed in the chip.
struct AnalystChip: View {
    let text: String
    let hex: UInt32
    var body: some View {
        Text(text)
            .font(.subheadline.weight(.semibold)).monospacedDigit()
            .lineLimit(1).minimumScaleFactor(0.7)
            .foregroundStyle(Color.black)
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(Color(hex: hex), in: Capsule())
    }
}

/// Deal calculator: the user's own numbers, worked out in the open.
/// Town medians only prefill price/rent, labelled with period and n;
/// editing them makes them the user's assumption, not a market claim.
struct DealCalculatorScreen: View {
    let snapshot: Snapshot
    @State private var town: Town
    @State private var inputs = DealInputs()
    @State private var prefilledFromTown = false

    init(snapshot: Snapshot, town: Town? = nil) {
        self.snapshot = snapshot
        let start = analystTown(snapshot, initial: town)
        _town = State(initialValue: start ?? snapshot.towns[0])
        if let start { _inputs = State(initialValue: Self.prefill(snapshot, start)) }
        _prefilledFromTown = State(initialValue: start != nil)
    }

    private static func prefill(_ snapshot: Snapshot, _ town: Town) -> DealInputs {
        var inputs = DealInputs()
        if let price = town.price, price > 0 {
            inputs.price = price
            inputs.equity = (price * 0.3 / 1000).rounded() * 1000
        }
        if let rent = snapshot.rent(of: town)?.rent, rent > 0 {
            inputs.monthlyRent = rent
        }
        return inputs
    }

    var body: some View {
        let result = DealCalculator.result(inputs)
        List {
            Section(tr("The deal", "העסקה")) {
                AnalystTownButton(snapshot: snapshot, town: $town)
                    .onChange(of: town) { _, newTown in
                        inputs = Self.prefill(snapshot, newTown)
                        prefilledFromTown = true
                    }
                if prefilledFromTown {
                    SourceLine(text: prefillNote)
                }
                moneyField(tr("Price", "מחיר"), $inputs.price)
                moneyField(tr("Equity (cash down)", "הון עצמי"), $inputs.equity)
                percentSlider(tr("Mortgage rate", "ריבית משכנתה"), $inputs.mortgageRatePct, 0...10)
                yearsSlider(tr("Mortgage term", "תקופת משכנתה"), $inputs.mortgageYears, 5...35)
                percentSlider(tr("Purchase tax", "מס רכישה"), $inputs.purchaseTaxPct, 0...15)
                moneyField(tr("Fees (lawyer, broker, other)", "הוצאות (עורך דין, מתווך, אחר)"), $inputs.fees)
                SourceLine(text: tr("Starting assumptions dated \(AnalystDefaults.dated), all editable. Purchase tax depends on the buyer and the brackets change — this is not tax advice; check the current brackets before relying on it.",
                                    "הנחות פתיחה מתאריך \(AnalystDefaults.dated), כולן ניתנות לעריכה. מס רכישה תלוי בקונה והמדרגות משתנות — זו לא ייעוץ מס; בדקו את המדרגות העדכניות לפני הסתמכות."))
            }
            Section(tr("Rent and running costs", "שכירות ועלויות שוטפות")) {
                moneyField(tr("Monthly rent", "שכירות חודשית"), $inputs.monthlyRent)
                percentSlider(tr("Vacancy", "תקופות ריקות"), $inputs.vacancyPct, 0...30)
                moneyField(tr("Maintenance a month", "תחזוקה לחודש"), $inputs.monthlyMaintenance)
                moneyField(tr("Insurance a month", "ביטוח לחודש"), $inputs.monthlyInsurance)
                percentSlider(tr("Management, share of collected rent", "ניהול, חלק מהשכירות שנגבתה"),
                              $inputs.managementPct, 0...15)
                percentSlider(tr("Rent growth a year", "עליית שכירות בשנה"), $inputs.rentGrowthPct, -2...6)
            }
            Section(tr("Exit", "יציאה")) {
                yearsSlider(tr("Sell after", "מכירה אחרי"), $inputs.exitYear, 1...30)
                percentSlider(tr("Price change a year", "שינוי מחיר בשנה"), $inputs.appreciationPct, -3...7)
                percentSlider(tr("Selling costs", "עלויות מכירה"), $inputs.sellingCostsPct, 0...8)
                SourceLine(text: tr("Growth and price change are your assumptions, not a forecast. Expenses are held flat in the IRR.",
                                    "העלייה ושינוי המחיר הם הנחות שלכם, לא תחזית. ההוצאות מוחזקות קבועות בחישוב ה־IRR."))
            }
            Section(tr("Worked out", "מחושב")) {
                resultRow(tr("Loan", "הלוואה"), Fmt.ils(result.loan))
                resultRow(tr("Cash invested (equity + tax + fees)", "מזומן מושקע (הון עצמי + מס + הוצאות)"),
                          Fmt.ils(result.cashInvested))
                resultRow(tr("Mortgage payment a month", "תשלום משכנתה חודשי"), Fmt.ils(result.monthlyPayment))
                resultRow(tr("Net operating income a year", "הכנסה תפעולית נטו בשנה"), Fmt.ils(result.noiAnnual))
                resultRow(tr("Cap rate (NOI / price)", "שיעור היוון (הכנסה נטו / מחיר)"),
                          result.capRatePct.map { pctText($0) } ?? "–")
                HStack {
                    Text(tr("Monthly cashflow", "תזרים חודשי"))
                    Spacer()
                    AnalystChip(text: Fmt.ils(result.monthlyCashflow),
                                hex: result.monthlyCashflow >= 0
                                    ? AnalystColour.green : AnalystColour.red)
                }
                .accessibilityElement(children: .combine)
                resultRow(tr("Cash on cash a year", "תשואה על המזומן בשנה"),
                          result.cashOnCashPct.map { pctText($0) } ?? "–")
                resultRow(tr("Break-even rent a month", "שכירות לאיזון חודשי"),
                          result.breakEvenRent.map { Fmt.ils($0) } ?? "–")
                resultRow(tr("Break-even price (same loan share)", "מחיר לאיזון (אותו חלק הלוואה)"),
                          result.breakEvenPrice.map { Fmt.ils($0) } ?? "–")
                resultRow(tr("IRR to exit", "IRR עד היציאה"),
                          result.irrPct.map { pctText($0) } ?? "–")
                resultRow(tr("Sale price at exit", "מחיר מכירה ביציאה"), Fmt.ils(result.exitSalePrice))
                resultRow(tr("Loan left at exit", "הלוואה שנותרה ביציאה"), Fmt.ils(result.exitLoanBalance))
                resultRow(tr("Net sale proceeds", "תמורת מכירה נטו"), Fmt.ils(result.exitNetProceeds))
            }
            sensitivitySection
            buyVsRentSection(result)
            Section {
                ShareLink(item: AnalystCSV.calculator(inputs: inputs, result: result,
                                                      townName: town.name,
                                                      dealsThrough: snapshot.meta.dealsThrough)) {
                    Label(tr("Export calculator CSV", "ייצוא מחשבון ל־CSV"), systemImage: "square.and.arrow.up")
                }
                SourceLine(text: tr("Closed-deal medians: Israel Tax Authority via nadlan2, records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Asking prices are never used here; a seller's asking price is not a closing price.",
                                    "חציוני עסקאות סגורות: רשות המסים דרך nadlan2, עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). מחירי ביקוש לא בשימוש כאן; מחיר ביקוש אינו מחיר סגירה."))
            }
        }
        .ziondataList()
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .navigationTitle(tr("Deal calculator", "מחשבון עסקה"))
        .navigationBarTitleDisplayMode(.inline)
    }

    private var prefillNote: String {
        var parts: [String] = []
        if let price = town.price {
            parts.append(tr("price prefilled from \(town.name)'s median sale \(Fmt.ils(price)), \(town.ppmYear), n=\(Fmt.count(town.cleanSales)) clean sales",
                            "המחיר מולא ממכירה חציונית ב\(town.name) \(Fmt.ils(price)), \(town.ppmYear), n=\(Fmt.count(town.cleanSales)) מכירות נקיות"))
        }
        if let rent = snapshot.rent(of: town)?.rent {
            parts.append(tr("rent from the Tax Authority average \(Fmt.ils(rent))/mo, last 12 months in this snapshot, no rental count published",
                            "השכירות מממוצע רשות המסים \(Fmt.ils(rent))/חודש, 12 החודשים האחרונים בנתונים אלה, בלי מספר שכירויות שפורסם"))
        }
        if !snapshot.passesGate(town) {
            parts.append(tr("this town is under the \(Gate.townSales)-sale gate, so treat the prefill with care",
                            "היישוב מתחת לסף \(Gate.townSales) המכירות, ולכן להתייחס למילוי בזהירות"))
        }
        return parts.joined(separator: " · ")
            + tr(". Edit any figure and it becomes your assumption.",
                 ". ערכו כל נתון והוא הופך להנחה שלכם.")
    }

    private var sensitivitySection: some View {
        let grid = DealCalculator.sensitivity(inputs)
        let rentShifts = [-10.0, 0, 10]
        let rateShifts = [-1.0, 0, 1]
        return Section(tr("Sensitivity: monthly cashflow", "רגישות: תזרים חודשי")) {
            HStack(spacing: 8) {
                Text(tr("rate \\ rent", "ריבית \\ שכירות")).frame(maxWidth: .infinity, alignment: .leading)
                ForEach(rentShifts, id: \.self) { shift in
                    Text(shift == 0 ? tr("as entered", "כפי שהוזן") : "\(Int(shift))%")
                        .frame(maxWidth: .infinity)
                }
            }
            .font(.caption).foregroundStyle(Theme.ink2)
            ForEach(Array(rateShifts.enumerated()), id: \.offset) { rowIndex, rateShift in
                HStack(spacing: 8) {
                    Text(rateShift == 0 ? tr("as entered", "כפי שהוזן")
                         : "\(rateShift > 0 ? "+" : "")\(Int(rateShift)) " + tr("pt", "נק'"))
                        .frame(maxWidth: .infinity, alignment: .leading)
                    ForEach(Array(grid[rowIndex].enumerated()), id: \.offset) { _, value in
                        AnalystChip(text: Fmt.ils(value),
                                    hex: value >= 0 ? AnalystColour.green : AnalystColour.red)
                            .frame(maxWidth: .infinity)
                    }
                }
                .accessibilityElement(children: .combine)
            }
            SourceLine(text: tr("Rent −10% / as entered / +10% across, mortgage rate −1 / as entered / +1 percentage point down. Solid green is positive cashflow, solid red negative; the figure is printed either way.",
                                "שכירות −10% / כפי שהוזן / +10% לרוחב, ריבית משכנתה −1 / כפי שהוזן / +1 נקודת אחוז למטה. ירוק מלא הוא תזרים חיובי, אדום מלא שלילי; הנתון מודפס בכל מקרה."))
        }
    }

    private func buyVsRentSection(_ result: DealResult) -> some View {
        let compare = DealCalculator.buyVsRent(inputs)
        return Section(tr("Buy vs rent, same home", "קנייה מול שכירות, אותה דירה")) {
            resultRow(tr("Net cost of buying over \(Int(inputs.exitYear)) years", "עלות נטו של קנייה על פני \(Int(inputs.exitYear)) שנים"),
                      Fmt.ils(compare.buyNetCost))
            resultRow(tr("Rent paid over \(Int(inputs.exitYear)) years", "שכירות ששולמה על פני \(Int(inputs.exitYear)) שנים"),
                      Fmt.ils(compare.rentNetCost))
            SourceLine(text: tr("Buying counts cash in, mortgage, maintenance and insurance, minus net sale proceeds at your assumed exit. Renting counts rent growing at your assumed rate. No return is assumed on cash a renter keeps, and no tax on rent or sale beyond what you entered — add those before deciding.",
                                "הקנייה כוללת מזומן, משכנתה, תחזוקה וביטוח, פחות תמורת מכירה נטו ביציאה שהנחתם. השכירות כוללת שכירות שעולה בקצב שהנחתם. לא מונחת תשואה על מזומן ששוכר שומר, ולא מס על שכירות או מכירה מעבר למה שהזנתם — הוסיפו אותם לפני החלטה."))
        }
    }

    private func moneyField(_ label: String, _ value: Binding<Double>) -> some View {
        LabeledContent(label) {
            TextField(label, value: value, format: .number)
                .keyboardType(.numberPad)
                .multilineTextAlignment(.trailing)
                .frame(width: 130)
                .monospacedDigit()
        }
    }

    private func percentSlider(_ label: String, _ value: Binding<Double>,
                               _ range: ClosedRange<Double>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            LabeledContent(label, value: pctText(value.wrappedValue))
            Slider(value: value, in: range, step: 0.1)
                .accessibilityLabel(label)
        }
    }

    private func yearsSlider(_ label: String, _ value: Binding<Double>,
                             _ range: ClosedRange<Double>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            LabeledContent(label, value: tr("\(Int(value.wrappedValue)) years", "\(Int(value.wrappedValue)) שנים"))
            Slider(value: value, in: range, step: 1)
                .accessibilityLabel(label)
        }
    }

    private func resultRow(_ label: String, _ value: String) -> some View {
        LabeledContent(label) { Text(value).monospacedDigit() }
    }

    private func pctText(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(1)).locale(AppLanguage.locale)) + "%"
    }
}
