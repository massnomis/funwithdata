import Foundation
import ZiondataKit

/// Pro-analyst arithmetic over the bundled snapshot and the user's own
/// assumptions. Nothing here invents a market figure: town/hood numbers
/// come from `Snapshot` with their period and sales count, and every
/// calculator input is user-editable. Defaults are starting assumptions
/// dated 28 Dec 2026, labelled as such in the UI — not quotes, not tax
/// law, not a forecast.
enum AnalystDefaults {
    static let dated = "28 Dec 2026"
}

/// One deal as the user describes it. Money in ₪, rates in percent.
struct DealInputs: Equatable, Sendable {
    var price = 2_000_000.0
    var equity = 600_000.0
    var mortgageRatePct = 4.8
    var mortgageYears = 25.0
    /// Purchase tax as a share of price. A starting assumption only:
    /// the real brackets depend on the buyer and change; the UI says so.
    var purchaseTaxPct = 8.0
    var fees = 30_000.0
    var monthlyRent = 5_500.0
    var vacancyPct = 5.0
    var monthlyMaintenance = 400.0
    var monthlyInsurance = 150.0
    /// Management as a share of collected rent.
    var managementPct = 0.0
    var rentGrowthPct = 2.0
    var exitYear = 10.0
    var appreciationPct = 2.0
    var sellingCostsPct = 2.0

    var loan: Double { max(price - equity, 0) }
    var cashInvested: Double { equity + price * purchaseTaxPct / 100 + fees }
}

struct DealResult: Equatable, Sendable {
    let loan: Double
    let cashInvested: Double
    let monthlyPayment: Double
    /// Net operating income a year, before the mortgage.
    let noiAnnual: Double
    let capRatePct: Double?
    let monthlyCashflow: Double
    let cashOnCashPct: Double?
    /// Rent at which monthly cashflow is exactly zero, other inputs held.
    let breakEvenRent: Double?
    /// Price at which monthly cashflow is zero if the loan share of the
    /// price (and tax/fees share) stays as entered. Nil with no loan.
    let breakEvenPrice: Double?
    let irrPct: Double?
    let exitSalePrice: Double
    let exitLoanBalance: Double
    let exitNetProceeds: Double
}

enum DealCalculator {
    static func monthlyPayment(loan: Double, ratePct: Double, years: Double) -> Double {
        guard loan > 0, years > 0 else { return 0 }
        let months = years * 12
        let monthly = ratePct / 100 / 12
        guard monthly > 0 else { return loan / months }
        return loan * monthly / (1 - pow(1 + monthly, -months))
    }

    static func loanBalance(loan: Double, ratePct: Double, years: Double,
                            afterYears: Double) -> Double {
        guard loan > 0 else { return 0 }
        let paidMonths = min(max(afterYears, 0), years) * 12
        let monthly = ratePct / 100 / 12
        let payment = monthlyPayment(loan: loan, ratePct: ratePct, years: years)
        guard monthly > 0 else { return max(loan - payment * paidMonths, 0) }
        let growth = pow(1 + monthly, paidMonths)
        return max(loan * growth - payment * (growth - 1) / monthly, 0)
    }

    /// NOI for a given monthly rent: collected rent after vacancy and
    /// management, minus maintenance and insurance.
    static func noiAnnual(inputs: DealInputs, monthlyRent: Double) -> Double {
        let collected = monthlyRent * 12 * (1 - inputs.vacancyPct / 100)
        let management = collected * inputs.managementPct / 100
        return collected - management
            - (inputs.monthlyMaintenance + inputs.monthlyInsurance) * 12
    }

    static func result(_ inputs: DealInputs) -> DealResult {
        let payment = monthlyPayment(loan: inputs.loan, ratePct: inputs.mortgageRatePct,
                                     years: inputs.mortgageYears)
        let noi = noiAnnual(inputs: inputs, monthlyRent: inputs.monthlyRent)
        let monthlyCashflow = noi / 12 - payment
        let collectedShare = (1 - inputs.vacancyPct / 100) * (1 - inputs.managementPct / 100)
        let breakEvenRent = collectedShare > 0
            ? (payment + inputs.monthlyMaintenance + inputs.monthlyInsurance) / collectedShare
            : nil
        let ltv = inputs.price > 0 ? inputs.loan / inputs.price : 0
        let paymentPerShekel = inputs.loan > 0 ? payment / inputs.loan : 0
        let breakEvenPrice = (ltv > 0 && paymentPerShekel > 0 && noi > 0)
            ? (noi / 12) / (paymentPerShekel * ltv) : nil
        let exitYears = max(inputs.exitYear, 0)
        let salePrice = inputs.price * pow(1 + inputs.appreciationPct / 100, exitYears)
        let balance = loanBalance(loan: inputs.loan, ratePct: inputs.mortgageRatePct,
                                  years: inputs.mortgageYears, afterYears: exitYears)
        let proceeds = salePrice * (1 - inputs.sellingCostsPct / 100) - balance
        return DealResult(
            loan: inputs.loan,
            cashInvested: inputs.cashInvested,
            monthlyPayment: payment,
            noiAnnual: noi,
            capRatePct: inputs.price > 0 ? noi / inputs.price * 100 : nil,
            monthlyCashflow: monthlyCashflow,
            cashOnCashPct: inputs.cashInvested > 0
                ? monthlyCashflow * 12 / inputs.cashInvested * 100 : nil,
            breakEvenRent: breakEvenRent,
            breakEvenPrice: breakEvenPrice,
            irrPct: irr(inputs: inputs, payment: payment, proceeds: proceeds),
            exitSalePrice: salePrice,
            exitLoanBalance: balance,
            exitNetProceeds: proceeds)
    }

    /// Yearly cashflows: cash in at purchase, rent (growing) minus
    /// expenses and mortgage each year, net sale proceeds at exit.
    /// Expenses are held flat — the UI states that assumption.
    static func yearlyCashflows(inputs: DealInputs, payment: Double,
                                proceeds: Double) -> [Double] {
        let years = max(Int(inputs.exitYear.rounded()), 0)
        var flows = [-inputs.cashInvested]
        for year in 1...max(years, 1) where years > 0 {
            let rent = inputs.monthlyRent
                * pow(1 + inputs.rentGrowthPct / 100, Double(year - 1))
            var flow = noiAnnual(inputs: inputs, monthlyRent: rent) - payment * 12
            if year == years { flow += proceeds }
            flows.append(flow)
        }
        return flows
    }

    static func irr(inputs: DealInputs, payment: Double, proceeds: Double) -> Double? {
        let flows = yearlyCashflows(inputs: inputs, payment: payment, proceeds: proceeds)
        guard flows.count > 1, flows.first! < 0 else { return nil }
        func npv(_ rate: Double) -> Double {
            flows.enumerated().reduce(0) { $0 + $1.element / pow(1 + rate, Double($1.offset)) }
        }
        var low = -0.9, high = 5.0
        guard npv(low) > 0, npv(high) < 0 else { return nil }
        for _ in 0..<100 {
            let mid = (low + high) / 2
            if npv(mid) > 0 { low = mid } else { high = mid }
        }
        return (low + high) / 2 * 100
    }

    /// Monthly cashflow over rent × mortgage-rate shifts, for the
    /// sensitivity grid. Rows are rate shifts (percentage points),
    /// columns rent shifts (percent).
    static func sensitivity(_ inputs: DealInputs,
                            rentShiftsPct: [Double] = [-10, 0, 10],
                            rateShiftsPct: [Double] = [-1, 0, 1]) -> [[Double]] {
        rateShiftsPct.map { rateShift in
            rentShiftsPct.map { rentShift in
                var shifted = inputs
                shifted.monthlyRent *= 1 + rentShift / 100
                shifted.mortgageRatePct = max(inputs.mortgageRatePct + rateShift, 0)
                return result(shifted).monthlyCashflow
            }
        }
    }

    /// Buy vs rent over the same horizon, same home. Renting costs the
    /// rent (growing); buying costs the cash in, mortgage and expenses,
    /// minus net sale proceeds at exit. No return is assumed on cash a
    /// renter keeps — the UI states that, so the gap is not dressed up.
    static func buyVsRent(_ inputs: DealInputs) -> (buyNetCost: Double, rentNetCost: Double) {
        let result = result(inputs)
        let years = max(Int(inputs.exitYear.rounded()), 0)
        var rentCost = 0.0
        for year in 0..<years {
            rentCost += inputs.monthlyRent * 12
                * pow(1 + inputs.rentGrowthPct / 100, Double(year))
        }
        var buyCost = inputs.cashInvested - result.exitNetProceeds
        // Owner pays mortgage + expenses; the rent the home could
        // earn is not income when you live in it, so it is not added.
        buyCost += Double(years) * (result.monthlyPayment * 12
            + (inputs.monthlyMaintenance + inputs.monthlyInsurance) * 12)
        return (buyCost, rentCost)
    }
}

/// Explicit, user-editable comparable adjustments. The app never hides
/// a model behind these: the user sets each percent and sees the sum.
struct CompAdjustments: Equatable, Sendable {
    var floorPct = 0.0
    var agePct = 0.0
    var renovationPct = 0.0
    var parkingPct = 0.0
    var mamadPct = 0.0
    var totalPct: Double { floorPct + agePct + renovationPct + parkingPct + mamadPct }
    func adjusted(ppm: Double) -> Double { ppm * (1 + totalPct / 100) }
}

/// Momentum from the snapshot's own series: median ₪/m² change and
/// sales-volume change over 1/3/5 years, each shown only when both
/// years pass the 30-sale gate. No forecast is made from it.
struct Momentum: Equatable, Sendable {
    let years: Int
    let ppmChangePct: Double?
    let volumeChangePct: Double?
    let fromSales: Double?
    let toSales: Double?
}

extension Snapshot {
    func momentum(of town: Town, years: Int) -> Momentum {
        let toYear = meta.latestFullYear
        let from = yearRow(of: town, year: toYear - years)
        let to = yearRow(of: town, year: toYear)
        let gated = passesGate(town)
            && (from?.cleanSales ?? 0) >= Double(Gate.townSales)
            && (to?.cleanSales ?? 0) >= Double(Gate.townSales)
        guard gated, let fromPpm = from?.ppm, let toPpm = to?.ppm,
              fromPpm > 0, let fromSales = from?.cleanSales,
              let toSales = to?.cleanSales, fromSales > 0 else {
            return Momentum(years: years, ppmChangePct: nil, volumeChangePct: nil,
                            fromSales: from?.cleanSales, toSales: to?.cleanSales)
        }
        return Momentum(years: years,
                        ppmChangePct: (toPpm / fromPpm - 1) * 100,
                        volumeChangePct: (toSales / fromSales - 1) * 100,
                        fromSales: fromSales, toSales: toSales)
    }

    /// Gross yield worked out from the two published figures beside it:
    /// average rent annualised over the median sale price. This is not
    /// the pipeline's own `yield` (period not stated); both are shown
    /// labelled, never blended.
    func workedOutYieldPct(of town: Town) -> Double? {
        guard let rent = rent(of: town)?.rent, let price = town.price,
              rent > 0, price > 0, passesGate(town) else { return nil }
        return rent * 12 / price * 100
    }

    /// Neighbourhood gross yield at an assumed flat size, because the
    /// bundle holds a hood rent and a hood ₪/m² but no hood median
    /// price. The size is an explicit input, shown wherever the
    /// figure is; ranked only at 30+ hood sales.
    func hoodYieldPct(_ hood: Hood, assumedArea: Double) -> Double? {
        guard let rent = hood.rent, let ppm = hood.headlinePpm,
              rent > 0, ppm > 0, assumedArea > 0 else { return nil }
        return rent * 12 / (ppm * assumedArea) * 100
    }
}

/// Analyst chips use the shared solid green→red `HeatRamp`
/// (Hot Streets palette, landed 28 Dec 2026) — no forked palette.
/// Yield runs inverted (high green, low red); a price change
/// follows the family convention (falling green, rising red);
/// cashflow is positive green, negative red. Colour is never the
/// only signal: the figure is printed in every chip.
enum AnalystColour {
    static var green: UInt32 { HeatRamp.stops.first! }
    static var yellow: UInt32 { HeatRamp.stops[HeatRamp.stops.count / 2] }
    static var red: UInt32 { HeatRamp.stops.last! }

    /// High value green, low value red (yield).
    static func highIsGreen(value: Double, lo: Double, hi: Double) -> UInt32 {
        HeatRamp.color(value: value, scale: (lo: lo, hi: hi), inverted: true)
    }

    /// Signed price change: −bound green (falling), +bound red
    /// (rising), zero the middle stop, as on the map.
    static func change(_ pct: Double, bound: Double = 10) -> UInt32 {
        HeatRamp.color(value: pct, scale: (lo: -bound, hi: bound))
    }
}

/// Yield legend domain: colours clip at the 5th–95th percentile
/// (so a few extreme towns do not wash out the rest), but the
/// legend must say so and must cover the full range actually in
/// the list. `clipLo`/`clipHi` are the colour ends, labelled
/// "≤" / "≥" when anything is clipped; `fullLo`/`fullHi` are the
/// real extremes printed beside the legend.
struct YieldLegendScale: Equatable, Sendable {
    let clipLo: Double
    let clipHi: Double
    let fullLo: Double
    let fullHi: Double
    var clipsLow: Bool { fullLo < clipLo }
    var clipsHigh: Bool { fullHi > clipHi }

    static func of(_ values: [Double]) -> YieldLegendScale? {
        let finite = values.filter { $0.isFinite }
        guard let fullLo = finite.min(), let fullHi = finite.max(),
              let scale = HeatRamp.scale(of: finite) else { return nil }
        return YieldLegendScale(clipLo: scale.lo, clipHi: scale.hi,
                                fullLo: fullLo, fullHi: fullHi)
    }
}

/// The scenario-compare cashflow maths, in one place so the
/// screen can print every assumption it uses. Only the mortgage
/// rate and equity share are sliders there; the rest are the
/// calculator's dated starting defaults, named on screen —
/// never silently different from what is shown.
enum ScenarioMaths {
    static let mortgageYears = 25.0
    static let vacancyPct = 5.0
    static let monthlyMaintenance = 400.0
    static let monthlyInsurance = 150.0
    static let managementPct = 0.0
    /// Shown for cash-invested context; not part of monthly cashflow.
    static let purchaseTaxPct = 8.0
    static let fees = 30_000.0
    /// The flat size the scenario estimate is derived for.
    static let estimateArea = 90.0

    static func inputs(price: Double, rent: Double,
                       ratePct: Double, equityPct: Double) -> DealInputs {
        var inputs = DealInputs()
        inputs.price = price
        inputs.equity = price * equityPct / 100
        inputs.mortgageRatePct = ratePct
        inputs.mortgageYears = mortgageYears
        inputs.purchaseTaxPct = purchaseTaxPct
        inputs.fees = fees
        inputs.monthlyRent = rent
        inputs.vacancyPct = vacancyPct
        inputs.monthlyMaintenance = monthlyMaintenance
        inputs.monthlyInsurance = monthlyInsurance
        inputs.managementPct = managementPct
        return inputs
    }
}

/// A saved town or neighbourhood, on this phone only. The figure at
/// save time is kept so opening the list can say whether the bundled
/// snapshot has moved since — a local check on open, no account, no
/// push (those are gated decisions).
struct WatchItem: Codable, Equatable, Identifiable, Sendable {
    var townCode: Int
    var hoodName: String?
    var note: String = ""
    var savedPpm: Double?
    var savedDealsThrough: String
    var id: String { "\(townCode):\(hoodName ?? "")" }
}

enum WatchlistStore {
    static let key = "nadlan.watchlist.v1"

    static func load(defaults: UserDefaults = .standard) -> [WatchItem] {
        guard let data = defaults.data(forKey: key),
              let items = try? JSONDecoder().decode([WatchItem].self, from: data)
        else { return [] }
        return items
    }

    static func save(_ items: [WatchItem], defaults: UserDefaults = .standard) {
        if let data = try? JSONEncoder().encode(items) {
            defaults.set(data, forKey: key)
        }
    }

    static func toggling(_ items: [WatchItem], _ item: WatchItem) -> [WatchItem] {
        items.contains { $0.id == item.id }
            ? items.filter { $0.id != item.id }
            : items + [item]
    }
}

/// CSV the user can take away. Every file carries its source, period
/// and sample columns, so a number never travels without its caveat.
enum AnalystCSV {
    static func field(_ value: String) -> String {
        value.contains(",") || value.contains("\"") || value.contains("\n")
            ? "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
            : value
    }

    static func row(_ fields: [String]) -> String {
        fields.map(field).joined(separator: ",")
    }

    private static func num(_ value: Double?) -> String {
        value.map { String(format: "%.2f", $0) } ?? ""
    }

    static func calculator(inputs: DealInputs, result: DealResult,
                           townName: String, dealsThrough: String) -> String {
        let lines = [
            row(["section", "item", "value", "unit", "source_or_assumption"]),
            row(["context", "town", townName, "", "user choice"]),
            row(["context", "deal records to", dealsThrough, "", "Israel Tax Authority via nadlan2 bundled snapshot"]),
            row(["input", "price", num(inputs.price), "ILS", "user assumption"]),
            row(["input", "equity", num(inputs.equity), "ILS", "user assumption"]),
            row(["input", "mortgage rate", num(inputs.mortgageRatePct), "%/year", "user assumption, defaults dated \(AnalystDefaults.dated)"]),
            row(["input", "mortgage term", num(inputs.mortgageYears), "years", "user assumption"]),
            row(["input", "purchase tax", num(inputs.purchaseTaxPct), "% of price", "user assumption, not tax advice"]),
            row(["input", "fees", num(inputs.fees), "ILS", "user assumption"]),
            row(["input", "monthly rent", num(inputs.monthlyRent), "ILS/month", "user assumption"]),
            row(["input", "vacancy", num(inputs.vacancyPct), "%", "user assumption"]),
            row(["input", "maintenance", num(inputs.monthlyMaintenance), "ILS/month", "user assumption"]),
            row(["input", "insurance", num(inputs.monthlyInsurance), "ILS/month", "user assumption"]),
            row(["input", "management", num(inputs.managementPct), "% of collected rent", "user assumption"]),
            row(["input", "rent growth", num(inputs.rentGrowthPct), "%/year", "user assumption, not a forecast"]),
            row(["input", "exit year", num(inputs.exitYear), "years", "user assumption"]),
            row(["input", "appreciation", num(inputs.appreciationPct), "%/year", "user assumption, not a forecast"]),
            row(["result", "loan", num(result.loan), "ILS", "worked out"]),
            row(["result", "cash invested", num(result.cashInvested), "ILS", "worked out"]),
            row(["result", "monthly mortgage payment", num(result.monthlyPayment), "ILS/month", "worked out, annuity"]),
            row(["result", "NOI", num(result.noiAnnual), "ILS/year", "worked out"]),
            row(["result", "cap rate", num(result.capRatePct), "%", "worked out"]),
            row(["result", "monthly cashflow", num(result.monthlyCashflow), "ILS/month", "worked out"]),
            row(["result", "cash on cash", num(result.cashOnCashPct), "%/year", "worked out"]),
            row(["result", "break-even rent", num(result.breakEvenRent), "ILS/month", "worked out"]),
            row(["result", "break-even price", num(result.breakEvenPrice), "ILS", "worked out at same loan share"]),
            row(["result", "IRR to exit", num(result.irrPct), "%/year", "worked out from assumptions"]),
        ]
        return lines.joined(separator: "\n") + "\n"
    }

    static func comps(snapshot: Snapshot, town: Town,
                      adjustments: CompAdjustments, area: Double) -> String {
        var lines = [row(["town", "band_or_hood", "median_ppm_ils", "adjusted_ppm_ils",
                          "adjusted_price_ils", "sales_n", "period", "source"])]
        let source = "Israel Tax Authority closed deals via nadlan2 bundled snapshot, records to \(snapshot.meta.dealsThrough)"
        lines.append(row([town.name, "town median", num(town.ppm),
                          num(town.ppm.map { adjustments.adjusted(ppm: $0) }),
                          num(town.ppm.map { adjustments.adjusted(ppm: $0) * area }),
                          num(town.cleanSales), String(town.ppmYear), source]))
        for band in snapshot.roomBands(of: town) {
            lines.append(row([town.name, "rooms band \(band.band)", num(band.medianPpm),
                              num(adjustments.adjusted(ppm: band.medianPpm)),
                              num(adjustments.adjusted(ppm: band.medianPpm) * area),
                              String(band.sales), String(snapshot.roomBandYear ?? snapshot.meta.latestFullYear),
                              source]))
        }
        for hood in snapshot.hoods(of: town) where hood.headlinePpm != nil {
            lines.append(row([town.name, hood.name, num(hood.headlinePpm),
                              num(hood.headlinePpm.map { adjustments.adjusted(ppm: $0) }),
                              num(hood.headlinePpm.map { adjustments.adjusted(ppm: $0) * area }),
                              String(hood.deals), "last 12 months in snapshot", source]))
        }
        lines.append(row(["adjustments_pct", "floor", num(adjustments.floorPct), "", "", "", "", "user assumption"]))
        lines.append(row(["adjustments_pct", "age", num(adjustments.agePct), "", "", "", "", "user assumption"]))
        lines.append(row(["adjustments_pct", "renovation", num(adjustments.renovationPct), "", "", "", "", "user assumption"]))
        lines.append(row(["adjustments_pct", "parking", num(adjustments.parkingPct), "", "", "", "", "user assumption"]))
        lines.append(row(["adjustments_pct", "mamad", num(adjustments.mamadPct), "", "", "", "", "user assumption"]))
        return lines.joined(separator: "\n") + "\n"
    }

    static func watchlist(snapshot: Snapshot, items: [WatchItem]) -> String {
        var lines = [row(["town", "neighbourhood", "note", "ppm_at_save_ils", "ppm_now_ils",
                          "sales_n", "figure_year", "deal_records_to", "source"])]
        for item in items {
            let town = snapshot.byCode[item.townCode]
            lines.append(row([town?.name ?? String(item.townCode), item.hoodName ?? "",
                              item.note, num(item.savedPpm), num(town?.ppm),
                              num(town?.cleanSales),
                              town.map { String($0.ppmYear) } ?? "",
                              snapshot.meta.dealsThrough,
                              "Israel Tax Authority closed deals via nadlan2 bundled snapshot"]))
        }
        return lines.joined(separator: "\n") + "\n"
    }
}
