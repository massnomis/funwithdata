import XCTest
import ZiondataKit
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
        // The fallback range is a flat ×0.80/×1.25, not the town's middle
        // half of sales, and the copy keys off this flag.
        XCTAssertFalse(estimate.rangeIsTownPercentiles)
        XCTAssertEqual(estimate.low, (estimate.mid * 0.8 / 1000).rounded() * 1000, accuracy: 1000)
        XCTAssertEqual(estimate.high, (estimate.mid * 1.25 / 1000).rounded() * 1000, accuracy: 1000)
    }

    func testEstimateRangeIsTownPercentilesOnlyForReliableTown() throws {
        let snapshot = try snapshot()
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        XCTAssertNotNil(jerusalem.p25Ppm)
        XCTAssertNotNil(jerusalem.p75Ppm)
        let estimate = try XCTUnwrap(Estimate.make(snapshot: snapshot, town: jerusalem,
                                                   area: 80, builtYear: nil, isNew: false))
        XCTAssertTrue(estimate.rangeIsTownPercentiles)
    }

    /// Rise rankings: towns without a gated change are unranked, so they
    /// carry no rank number; every other ranking numbers every row.
    func testRiseRankNumbersOnlyForGatedRows() {
        XCTAssertEqual(Ranking.rise1y.rank(at: 0, change: 4.2), 1)
        XCTAssertEqual(Ranking.rise5y.rank(at: 9, change: -1.0), 10)
        XCTAssertNil(Ranking.rise1y.rank(at: 120, change: nil))
        XCTAssertNil(Ranking.rise5y.rank(at: 120, change: nil))
        XCTAssertEqual(Ranking.ppmHigh.rank(at: 120, change: nil), 121)
        XCTAssertEqual(Ranking.sales.rank(at: 0, change: nil), 1)
    }

    func testBuiltYearParsing() {
        XCTAssertEqual(BuiltYearInput.parse("", latestYear: 2026), .none)
        XCTAssertEqual(BuiltYearInput.parse("  ", latestYear: 2026), .none)
        XCTAssertEqual(BuiltYearInput.parse("1995", latestYear: 2026), .year(1995))
        XCTAssertEqual(BuiltYearInput.parse("1900", latestYear: 2026), .year(1900))
        XCTAssertEqual(BuiltYearInput.parse("2026", latestYear: 2026), .year(2026))
        XCTAssertEqual(BuiltYearInput.parse("1800", latestYear: 2026), .invalid)
        XCTAssertEqual(BuiltYearInput.parse("1899", latestYear: 2026), .invalid)
        XCTAssertEqual(BuiltYearInput.parse("2027", latestYear: 2026), .invalid)
        XCTAssertEqual(BuiltYearInput.parse("199", latestYear: 2026), .invalid)
        XCTAssertEqual(BuiltYearInput.parse("abcd", latestYear: 2026), .invalid)
        XCTAssertNil(BuiltYearInput.invalid.year)
        XCTAssertNil(BuiltYearInput.none.year)
    }

    /// A partial-year headline is the newest figure, not an old one.
    func testFigureAgeNoteWording() throws {
        let snapshot = try snapshot()
        let partial = try XCTUnwrap(snapshot.towns.first { $0.ppmYear > snapshot.meta.latestFullYear })
        let note = try XCTUnwrap(snapshot.figureAgeNote(of: partial))
        if AppLanguage.isHebrew {
            XCTAssertTrue(note.contains("חלקית"), note)
        } else {
            XCTAssertTrue(note.contains("partial year"), note)
            XCTAssertFalse(note.contains("old"), note)
        }
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertNil(snapshot.figureAgeNote(of: telAviv))
    }

    func testContiguousYearSegments() {
        XCTAssertEqual(contiguousYearSegments([]), [])
        XCTAssertEqual(contiguousYearSegments([2025]), [[2025]])
        XCTAssertEqual(contiguousYearSegments([2020, 2021, 2023, 2025, 2026]),
                       [[2020, 2021], [2023], [2025, 2026]])
        XCTAssertEqual(contiguousYearSegments([2026, 2025, 2025]), [[2025, 2026]])
    }

    func testSearchNormalisation() throws {
        let snapshot = try snapshot()
        let herzliyya = try XCTUnwrap(snapshot.byCode[6400])
        XCTAssertEqual(herzliyya.he, "הרצלייה")
        XCTAssertTrue(herzliyya.matches(searchQuery: "הרצליה"))
        XCTAssertTrue(herzliyya.matches(searchQuery: "הרצלייה"))
        XCTAssertTrue(herzliyya.matches(searchQuery: "herzliya"))
        XCTAssertTrue(herzliyya.matches(searchQuery: "Herzliyya"))
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        XCTAssertTrue(jerusalem.matches(searchQuery: "ירושלימ"))
        XCTAssertTrue(jerusalem.matches(searchQuery: "ירושלים"))
        XCTAssertFalse(jerusalem.matches(searchQuery: "חיפה"))
        XCTAssertTrue(jerusalem.matches(searchQuery: ""))
    }

    func testRampScaleIsNilWhenEmpty() {
        XCTAssertNil(Ramp.scale(of: []))
        // Degenerate scale must not divide by zero.
        XCTAssertEqual(Ramp.color(ppm: 100, scale: (lo: 100, hi: 100)),
                       Ramp.stops[Ramp.stops.count / 2])
    }

    func testRampIsMonotonicAndBounded() throws {
        let snapshot = try snapshot()
        let scale = try XCTUnwrap(Ramp.scale(of: snapshot.current))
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
