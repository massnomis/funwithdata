import XCTest
@testable import Nadlan

final class NadlanTests: XCTestCase {
    private func snapshot() throws -> Snapshot { try Snapshot.load() }

    func testBundledSnapshotDecodes() throws {
        let snapshot = try snapshot()
        XCTAssertEqual(snapshot.meta.dealsThrough, "2026-09-17")
        XCTAssertEqual(snapshot.meta.latestFullYear, 2025)
        XCTAssertEqual(snapshot.towns.count, snapshot.meta.townsWithPrices)
        XCTAssertEqual(snapshot.current.count, snapshot.meta.townsReliableFullYear)
        XCTAssertEqual(snapshot.nationalLatest?.medianPpm, 19578)
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertEqual(telAviv.ppm, 55843)
        XCTAssertTrue(telAviv.reliable)
        XCTAssertEqual(snapshot.years(of: telAviv).last?.year, 2026)
    }

    /// The gating rule, checked over every town in the snapshot: a shown
    /// change always rests on reliable years on both sides.
    func testChangesAreOnlyShownWhenReliable() throws {
        let snapshot = try snapshot()
        var shown1y = 0
        var hiddenWithRawChange = 0
        for town in snapshot.towns {
            if let change = snapshot.change1y(of: town) {
                shown1y += 1
                XCTAssertEqual(change, town.chg1Y)
                XCTAssertTrue(town.reliable, town.he)
                XCTAssertEqual(town.ppmYear, snapshot.meta.latestFullYear, town.he)
                XCTAssertEqual(snapshot.yearRow(of: town, year: snapshot.meta.latestFullYear - 1)?.reliable,
                               true, town.he)
            } else if town.chg1Y != nil {
                hiddenWithRawChange += 1
            }
            if snapshot.change5y(of: town) != nil {
                XCTAssertTrue(town.chg5YComparable, town.he)
                XCTAssertTrue(town.baseReliable, town.he)
                XCTAssertGreaterThanOrEqual(town.cleanSales ?? 0, 20, town.he)
                XCTAssertGreaterThanOrEqual(town.baseCleanSales ?? 0, 20, town.he)
            }
            if !town.reliable || town.ppmYear != snapshot.meta.latestFullYear {
                XCTAssertNil(snapshot.change1y(of: town), town.he)
                XCTAssertNil(snapshot.change5y(of: town), town.he)
            }
        }
        // The snapshot really contains both cases, so the rule is exercised:
        // reliable towns with a wild raw change off an unreliable base year
        // (e.g. +108.5% on a handful of sales) must stay hidden.
        XCTAssertGreaterThan(shown1y, 100)
        XCTAssertGreaterThan(hiddenWithRawChange, 100)
        let afiqim = try XCTUnwrap(snapshot.towns.first { $0.en == "Afiqim" })
        XCTAssertEqual(afiqim.chg1Y, 108.5)
        XCTAssertNil(snapshot.change1y(of: afiqim))
    }

    func testYtdOnlyWhenPartialYearReliable() throws {
        let snapshot = try snapshot()
        for town in snapshot.towns where snapshot.ytdPpm(of: town) != nil {
            XCTAssertEqual(snapshot.yearRow(of: town, year: snapshot.meta.ytdYear)?.reliable, true, town.he)
        }
    }

    /// Same arithmetic as the nadlan2 estimator page.
    func testEstimateMatchesWebsiteFormula() throws {
        let snapshot = try snapshot()
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        let estimate = try XCTUnwrap(Estimate.make(snapshot: snapshot, town: jerusalem,
                                                   area: 80, builtYear: nil, isNew: false))
        XCTAssertTrue(estimate.usesTown)
        XCTAssertEqual(estimate.basePpm, 36207)
        XCTAssertEqual(estimate.typicalArea, 85)
        // 36207 * 85 * (80/85)^0.74, rounded to the nearest thousand.
        XCTAssertEqual(estimate.mid, 2_943_000, accuracy: 1000)
        XCTAssertLessThan(estimate.low, estimate.mid)
        XCTAssertGreaterThan(estimate.high, estimate.mid)

        let older = try XCTUnwrap(Estimate.make(snapshot: snapshot, town: jerusalem,
                                                area: 80, builtYear: 1986, isNew: false))
        XCTAssertLessThan(older.mid, estimate.mid)
        let bigger = try XCTUnwrap(Estimate.make(snapshot: snapshot, town: jerusalem,
                                                 area: 160, builtYear: nil, isNew: false))
        XCTAssertGreaterThan(bigger.mid, estimate.mid)
        // Doubling the size does not double the price (elasticity 0.74).
        XCTAssertLessThan(bigger.mid, estimate.mid * 2)
    }

    func testEstimateFallsBackToNationalForFewSalesTown() throws {
        let snapshot = try snapshot()
        let fewSales = try XCTUnwrap(snapshot.towns.first {
            !$0.reliable && $0.ppmYear == snapshot.meta.latestFullYear
        })
        let estimate = try XCTUnwrap(Estimate.make(snapshot: snapshot, town: fewSales,
                                                   area: 80, builtYear: nil, isNew: false))
        XCTAssertFalse(estimate.usesTown)
        XCTAssertEqual(estimate.basePpm, snapshot.nationalLatest?.medianPpm)
    }

    func testRampIsMonotonicAndBounded() throws {
        let snapshot = try snapshot()
        let scale = Ramp.scale(of: snapshot.current)
        XCTAssertLessThan(scale.lo, scale.hi)
        XCTAssertEqual(Ramp.color(ppm: scale.lo / 10, scale: scale), Ramp.stops.first)
        XCTAssertEqual(Ramp.color(ppm: scale.hi * 10, scale: scale), Ramp.stops.last)
        // Tel Aviv, the dearest reliable town, sits at the pale end.
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertEqual(Ramp.color(ppm: telAviv.ppm!, scale: scale), Ramp.stops.last)
    }

    func testFormatting() {
        XCTAssertEqual(Fmt.ils(1_975_000), "₪1,975,000")
        XCTAssertEqual(Fmt.pct(4.7), "+4.7%")
        XCTAssertEqual(Fmt.pct(-3.24), "-3.2%")
        XCTAssertEqual(Fmt.pct(nil), "–")
        XCTAssertTrue(Fmt.dealsThrough("2026-09-17").contains("2026"))
        XCTAssertEqual(Fmt.dealsThrough("not-a-date"), "not-a-date")
    }
}
