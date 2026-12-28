import XCTest
import ZiondataKit
@testable import Nadlan

final class AnalystTests: XCTestCase {
    private func snapshot() throws -> Snapshot { try Snapshot.load() }

    func testAnnuityPaymentAndBalance() {
        // ₪1,400,000 at 4.8% over 25 years.
        let payment = DealCalculator.monthlyPayment(loan: 1_400_000, ratePct: 4.8, years: 25)
        XCTAssertEqual(payment, 8_017, accuracy: 5)
        XCTAssertEqual(DealCalculator.monthlyPayment(loan: 120_000, ratePct: 0, years: 10),
                       1_000, accuracy: 0.001)
        XCTAssertEqual(DealCalculator.loanBalance(loan: 1_400_000, ratePct: 4.8,
                                                  years: 25, afterYears: 25),
                       0, accuracy: 1)
        let balance10 = DealCalculator.loanBalance(loan: 1_400_000, ratePct: 4.8,
                                                   years: 25, afterYears: 10)
        XCTAssertGreaterThan(balance10, 900_000)
        XCTAssertLessThan(balance10, 1_400_000)
    }

    func testDealResultArithmetic() {
        var inputs = DealInputs()
        inputs.price = 2_000_000
        inputs.equity = 600_000
        inputs.purchaseTaxPct = 8
        inputs.fees = 30_000
        inputs.monthlyRent = 5_500
        inputs.vacancyPct = 5
        inputs.monthlyMaintenance = 400
        inputs.monthlyInsurance = 150
        inputs.managementPct = 0
        let result = DealCalculator.result(inputs)
        XCTAssertEqual(result.loan, 1_400_000)
        XCTAssertEqual(result.cashInvested, 600_000 + 160_000 + 30_000)
        // NOI = 5,500*12*0.95 - 550*12 = 62,700 - 6,600.
        XCTAssertEqual(result.noiAnnual, 56_100, accuracy: 0.001)
        XCTAssertEqual(result.capRatePct ?? 0, 2.805, accuracy: 0.001)
        XCTAssertEqual(result.monthlyCashflow, 56_100 / 12 - result.monthlyPayment,
                       accuracy: 0.001)
        // Break-even rent really breaks even.
        var atBreakEven = inputs
        atBreakEven.monthlyRent = result.breakEvenRent ?? 0
        XCTAssertEqual(DealCalculator.result(atBreakEven).monthlyCashflow, 0, accuracy: 1)
        // Break-even price at the same loan share really breaks even.
        var atBreakEvenPrice = inputs
        let breakEvenPrice = result.breakEvenPrice ?? 0
        atBreakEvenPrice.price = breakEvenPrice
        atBreakEvenPrice.equity = breakEvenPrice * 0.3
        XCTAssertEqual(DealCalculator.result(atBreakEvenPrice).monthlyCashflow, 0, accuracy: 1)
    }

    func testIRRAndSensitivity() {
        var inputs = DealInputs()
        inputs.price = 1_000_000
        inputs.equity = 1_000_000  // no loan
        inputs.purchaseTaxPct = 0
        inputs.fees = 0
        inputs.monthlyRent = 5_000
        inputs.vacancyPct = 0
        inputs.monthlyMaintenance = 0
        inputs.monthlyInsurance = 0
        inputs.rentGrowthPct = 0
        inputs.exitYear = 10
        inputs.appreciationPct = 0
        inputs.sellingCostsPct = 0
        // 60k a year on 1m, principal back at exit: IRR is 6%.
        XCTAssertEqual(DealCalculator.result(inputs).irrPct ?? 0, 6, accuracy: 0.01)

        let grid = DealCalculator.sensitivity(DealInputs())
        XCTAssertEqual(grid.count, 3)
        XCTAssertTrue(grid.allSatisfy { $0.count == 3 })
        // Higher rent helps, higher rate hurts, centre is as entered.
        XCTAssertLessThan(grid[1][0], grid[1][1])
        XCTAssertLessThan(grid[1][1], grid[1][2])
        XCTAssertGreaterThan(grid[0][1], grid[1][1])
        XCTAssertGreaterThan(grid[1][1], grid[2][1])
        XCTAssertEqual(grid[1][1], DealCalculator.result(DealInputs()).monthlyCashflow,
                       accuracy: 0.001)
    }

    func testBuyVsRentCountsBothSides() {
        let compare = DealCalculator.buyVsRent(DealInputs())
        XCTAssertGreaterThan(compare.rentNetCost, 0)
        // Rent paid: 5,500*12 growing 2% for 10 years.
        let expected = (0..<10).reduce(0.0) {
            $0 + 5_500 * 12 * pow(1.02, Double($1))
        }
        XCTAssertEqual(compare.rentNetCost, expected, accuracy: 1)
    }

    func testCompAdjustmentsAddUpInTheOpen() {
        var adjustments = CompAdjustments()
        adjustments.floorPct = 2
        adjustments.renovationPct = 5
        adjustments.parkingPct = 3
        adjustments.mamadPct = 4
        adjustments.agePct = -6
        XCTAssertEqual(adjustments.totalPct, 8)
        XCTAssertEqual(adjustments.adjusted(ppm: 20_000), 21_600, accuracy: 0.001)
    }

    func testMomentumIsGated() throws {
        let snapshot = try snapshot()
        for town in snapshot.towns {
            for years in [1, 3, 5] {
                let momentum = snapshot.momentum(of: town, years: years)
                if momentum.ppmChangePct != nil {
                    XCTAssertTrue(snapshot.passesGate(town), town.he)
                    XCTAssertGreaterThanOrEqual(momentum.fromSales ?? 0,
                                                Double(Gate.townSales), town.he)
                    XCTAssertGreaterThanOrEqual(momentum.toSales ?? 0,
                                                Double(Gate.townSales), town.he)
                    XCTAssertNotNil(momentum.volumeChangePct)
                }
            }
        }
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        XCTAssertNotNil(snapshot.momentum(of: jerusalem, years: 1).ppmChangePct)
        XCTAssertNotNil(snapshot.momentum(of: jerusalem, years: 5).ppmChangePct)
    }

    func testWorkedOutYieldOnlyThroughGate() throws {
        let snapshot = try snapshot()
        for town in snapshot.towns where snapshot.workedOutYieldPct(of: town) != nil {
            XCTAssertTrue(snapshot.passesGate(town), town.he)
            let expected = (snapshot.rent(of: town)?.rent ?? 0) * 12 / (town.price ?? 1) * 100
            XCTAssertEqual(snapshot.workedOutYieldPct(of: town) ?? 0, expected, accuracy: 0.001)
        }
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        // 5,700*12 / 3,000,000 = 2.28%, distinct from the pipeline's 2.42%.
        XCTAssertEqual(snapshot.workedOutYieldPct(of: jerusalem) ?? 0, 2.28, accuracy: 0.01)
    }

    func testHoodYieldNeedsRentMedianAndArea() throws {
        let snapshot = try snapshot()
        var checked = 0
        for hood in snapshot.hoods {
            let yield = snapshot.hoodYieldPct(hood, assumedArea: 90)
            if hood.rent == nil || hood.headlinePpm == nil {
                XCTAssertNil(yield, hood.name)
            } else if let yield {
                checked += 1
                XCTAssertEqual(yield, (hood.rent ?? 0) * 12
                               / ((hood.headlinePpm ?? 1) * 90) * 100, accuracy: 0.001)
            }
        }
        XCTAssertGreaterThan(checked, 0)
        XCTAssertNil(snapshot.hoodYieldPct(snapshot.hoods[0], assumedArea: 0))
    }

    func testAnalystColourIsSolidGreenToRed() {
        XCTAssertEqual(AnalystColour.highIsGreen(value: 5, lo: 1, hi: 5), AnalystColour.green)
        XCTAssertEqual(AnalystColour.highIsGreen(value: 1, lo: 1, hi: 5), AnalystColour.red)
        XCTAssertEqual(AnalystColour.highIsGreen(value: 3, lo: 1, hi: 5), AnalystColour.yellow)
        XCTAssertEqual(AnalystColour.change(10), AnalystColour.red)
        XCTAssertEqual(AnalystColour.change(-10), AnalystColour.green)
        XCTAssertEqual(AnalystColour.change(0), AnalystColour.yellow)
        XCTAssertEqual(AnalystColour.green, HeatRamp.stops.first)
        XCTAssertEqual(AnalystColour.red, HeatRamp.stops.last)
    }

    func testYieldLegendCoversFullRangeAndLabelsClipping() throws {
        // Extremes beyond the 5th-95th percentile clip for colour,
        // but the legend domain must still carry the full range.
        let values = [1.0] + Array(repeating: 2.5, count: 18) + [4.8]
        let legend = try XCTUnwrap(YieldLegendScale.of(values))
        XCTAssertEqual(legend.fullLo, 1.0)
        XCTAssertEqual(legend.fullHi, 4.8)
        XCTAssertLessThan(legend.clipHi, legend.fullHi)
        XCTAssertTrue(legend.clipsHigh)
        XCTAssertGreaterThan(legend.clipLo, legend.fullLo)
        XCTAssertTrue(legend.clipsLow)
        XCTAssertNil(YieldLegendScale.of([]))
        XCTAssertNil(YieldLegendScale.of([.nan, .infinity]))
        // On the real snapshot the top town is beyond the clip end:
        // the legend must not pretend 3.83% is the maximum.
        let snapshot = try snapshot()
        let yields = snapshot.ranked.compactMap { snapshot.workedOutYieldPct(of: $0) }
        let real = try XCTUnwrap(YieldLegendScale.of(yields))
        XCTAssertEqual(real.fullHi, yields.max())
        XCTAssertEqual(real.fullLo, yields.min())
    }

    func testScenarioMathsUsesOnlyShownAssumptions() {
        let inputs = ScenarioMaths.inputs(price: 3_000_000, rent: 5_700,
                                          ratePct: 4.8, equityPct: 30)
        XCTAssertEqual(inputs.equity, 900_000)
        XCTAssertEqual(inputs.loan, 2_100_000)
        XCTAssertEqual(inputs.mortgageYears, ScenarioMaths.mortgageYears)
        XCTAssertEqual(inputs.vacancyPct, ScenarioMaths.vacancyPct)
        XCTAssertEqual(inputs.monthlyMaintenance, ScenarioMaths.monthlyMaintenance)
        XCTAssertEqual(inputs.monthlyInsurance, ScenarioMaths.monthlyInsurance)
        XCTAssertEqual(inputs.managementPct, ScenarioMaths.managementPct)
        XCTAssertEqual(inputs.purchaseTaxPct, ScenarioMaths.purchaseTaxPct)
        XCTAssertEqual(inputs.fees, ScenarioMaths.fees)
        XCTAssertEqual(ScenarioMaths.estimateArea, 90)
        // Cashflow derivation printed on screen recomputes exactly.
        let result = DealCalculator.result(inputs)
        let collected = 5_700 * (1 - ScenarioMaths.vacancyPct / 100)
        XCTAssertEqual(result.monthlyCashflow,
                       collected - ScenarioMaths.monthlyMaintenance
                           - ScenarioMaths.monthlyInsurance - result.monthlyPayment,
                       accuracy: 0.001)
    }

    func testWatchlistRoundTripAndToggle() throws {
        let suite = try XCTUnwrap(UserDefaults(suiteName: "nadlan-analyst-tests"))
        suite.removePersistentDomain(forName: "nadlan-analyst-tests")
        let item = WatchItem(townCode: 3000, hoodName: nil, note: "near, \"quoted\"",
                             savedPpm: 36_207, savedDealsThrough: "2026-09-17")
        WatchlistStore.save([item], defaults: suite)
        XCTAssertEqual(WatchlistStore.load(defaults: suite), [item])
        XCTAssertTrue(WatchlistStore.toggling([item], item).isEmpty)
        XCTAssertEqual(WatchlistStore.toggling([], item), [item])
        suite.removePersistentDomain(forName: "nadlan-analyst-tests")
    }

    func testCSVCarriesSourcePeriodAndEscapes() throws {
        let snapshot = try snapshot()
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        let inputs = DealInputs()
        let calculator = AnalystCSV.calculator(inputs: inputs,
                                               result: DealCalculator.result(inputs),
                                               townName: jerusalem.name,
                                               dealsThrough: snapshot.meta.dealsThrough)
        XCTAssertTrue(calculator.contains("deal records to"))
        XCTAssertTrue(calculator.contains(snapshot.meta.dealsThrough))
        XCTAssertTrue(calculator.contains("not tax advice"))
        XCTAssertTrue(calculator.contains("cap rate"))

        let comps = AnalystCSV.comps(snapshot: snapshot, town: jerusalem,
                                     adjustments: CompAdjustments(), area: 90)
        XCTAssertTrue(comps.contains("sales_n"))
        XCTAssertTrue(comps.contains("Israel Tax Authority closed deals"))
        XCTAssertTrue(comps.contains("adjustments_pct"))

        let item = WatchItem(townCode: 3000, hoodName: nil, note: "a,b",
                             savedPpm: 36_207, savedDealsThrough: snapshot.meta.dealsThrough)
        let watchlist = AnalystCSV.watchlist(snapshot: snapshot, items: [item])
        XCTAssertTrue(watchlist.contains("\"a,b\""))
        XCTAssertTrue(watchlist.contains("deal_records_to"))
    }
}
