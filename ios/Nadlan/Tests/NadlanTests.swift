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
        // The OG 30-sale gate: 105 of the 193 current towns are
        // ranked/coloured, 88 sit below it, labelled not hidden.
        XCTAssertEqual(snapshot.ranked.count, 105)
        XCTAssertEqual(snapshot.belowGate.count, 88)
        XCTAssertTrue(snapshot.ranked.allSatisfy {
            ($0.cleanSales ?? 0) >= Double(Gate.townSales) && snapshot.passesGate($0)
        })
        XCTAssertTrue(snapshot.belowGate.allSatisfy {
            snapshot.isBelowGate($0) && ($0.cleanSales ?? 0) < Double(Gate.townSales)
        })
        XCTAssertEqual(snapshot.nationalLatest?.medianPpm, 19578)
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertEqual(telAviv.ppm, 55843)
        XCTAssertTrue(telAviv.reliable)
        XCTAssertEqual(snapshot.years(of: telAviv).last?.year, 2026)
    }

    /// The gating rule, checked over every town in the snapshot: a shown
    /// change always rests on 30+ sales on both sides.
    func testChangesAreOnlyShownWhenReliable() throws {
        let snapshot = try snapshot()
        var shown1y = 0
        var hiddenWithRawChange = 0
        for town in snapshot.towns {
            if let change = snapshot.change1y(of: town) {
                shown1y += 1
                XCTAssertEqual(change, town.chg1Y)
                XCTAssertTrue(snapshot.passesGate(town), town.he)
                XCTAssertGreaterThanOrEqual(
                    snapshot.yearRow(of: town, year: snapshot.meta.latestFullYear - 1)?.cleanSales ?? 0,
                    Double(Gate.townSales), town.he)
            } else if town.chg1Y != nil {
                hiddenWithRawChange += 1
            }
            if snapshot.change5y(of: town) != nil {
                XCTAssertTrue(town.chg5YComparable, town.he)
                XCTAssertGreaterThanOrEqual(town.cleanSales ?? 0, Double(Gate.townSales), town.he)
                XCTAssertGreaterThanOrEqual(town.baseCleanSales ?? 0, Double(Gate.townSales), town.he)
            }
            if !snapshot.passesGate(town) {
                XCTAssertNil(snapshot.change1y(of: town), town.he)
                XCTAssertNil(snapshot.change5y(of: town), town.he)
            }
        }
        // The snapshot really contains both cases, so the rule is exercised:
        // reliable towns with a wild raw change off an unreliable base year
        // (e.g. +108.5% on a handful of sales) must stay hidden.
        XCTAssertEqual(shown1y, 95)
        XCTAssertGreaterThan(hiddenWithRawChange, 100)
        let afiqim = try XCTUnwrap(snapshot.towns.first { $0.en == "Afiqim" })
        XCTAssertEqual(afiqim.chg1Y, 108.5)
        XCTAssertNil(snapshot.change1y(of: afiqim))
    }

    func testYtdOnlyWhenPartialYearPassesGate() throws {
        let snapshot = try snapshot()
        var shown = 0
        for town in snapshot.towns where snapshot.ytdPpm(of: town) != nil {
            shown += 1
            XCTAssertGreaterThanOrEqual(
                snapshot.yearRow(of: town, year: snapshot.meta.ytdYear)?.cleanSales ?? 0,
                Double(Gate.townSales), town.he)
        }
        XCTAssertEqual(shown, 85)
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

    /// A town with 5–29 sales is below the gate: the estimate must
    /// fall back to the national median, not its own thin median.
    func testEstimateFallsBackBelowGate() throws {
        let snapshot = try snapshot()
        let below = try XCTUnwrap(snapshot.belowGate.first)
        XCTAssertGreaterThanOrEqual(below.cleanSales ?? 0, 5)
        let estimate = try XCTUnwrap(Estimate.make(snapshot: snapshot, town: below,
                                                   area: 80, builtYear: nil, isNew: false))
        XCTAssertFalse(estimate.usesTown)
        XCTAssertEqual(estimate.basePpm, snapshot.nationalLatest?.medianPpm)
        XCTAssertFalse(estimate.rangeIsTownPercentiles)
        XCTAssertNotNil(snapshot.figureAgeNote(of: below))
    }

    func testEstimateRangeIsTownPercentilesOnlyForGatePassingTown() throws {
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
        XCTAssertNil(Ranking.rent.rank(at: 96, change: nil))
        XCTAssertEqual(Ranking.yield.rank(at: 0, change: 2.7), 1)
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
        XCTAssertEqual(Ramp.color(value: 100, scale: (lo: 100, hi: 100)),
                       Ramp.stops[Ramp.stops.count / 2])
    }

    /// Canonical colours (2026-12-28): solid green (cheap /
    /// falling / high yield) to red (dear / rising / low yield),
    /// solid grey no-data, 5th–95th percentile domain over
    /// gate-passing towns.
    func testRampIsCanonicalGreenToRed() throws {
        XCTAssertEqual(Ramp.stops, HeatRamp.stops)
        XCTAssertEqual(Ramp.stops.first, 0x0F7A45)
        XCTAssertEqual(Ramp.stops.last, 0xD63B3B)
        XCTAssertEqual(Ramp.divergingStops, HeatRamp.stops)
        XCTAssertEqual(Ramp.grey, 0x8A8A8A)
        let snapshot = try snapshot()
        let scale = try XCTUnwrap(snapshot.mapScale)
        XCTAssertEqual(scale.lo, 8573, accuracy: 1)
        XCTAssertEqual(scale.hi, 35371, accuracy: 1)
        XCTAssertEqual(Ramp.color(value: scale.lo / 10, scale: scale), Ramp.stops.first)
        XCTAssertEqual(Ramp.color(value: scale.hi * 10, scale: scale), Ramp.stops.last)
        // Tel Aviv, the dearest gate-passing town, sits at the red end.
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertEqual(Ramp.color(value: telAviv.ppm!, scale: scale), Ramp.stops.last)
        // Change domain is symmetric; zero is the yellow middle,
        // falling is green, rising is red.
        let changeScale = try XCTUnwrap(MapMetric.change1y.scale(in: snapshot))
        XCTAssertEqual(changeScale.lo, -changeScale.hi, accuracy: 0.001)
        XCTAssertEqual(Ramp.color(value: 0, scale: changeScale, diverging: true),
                       Ramp.divergingStops[2])
        XCTAssertEqual(Ramp.color(value: changeScale.lo, scale: changeScale, diverging: true),
                       Ramp.stops.first)
        XCTAssertEqual(Ramp.color(value: changeScale.hi, scale: changeScale, diverging: true),
                       Ramp.stops.last)
        // Yield is inverted: high yield green, low yield red.
        // Rent is not: dear rent is red.
        XCTAssertTrue(MapMetric.yield.inverted)
        XCTAssertFalse(MapMetric.rent.inverted)
        XCTAssertFalse(MapMetric.ppm.inverted)
        let yieldScale = try XCTUnwrap(MapMetric.yield.scale(in: snapshot))
        XCTAssertEqual(Ramp.color(value: yieldScale.hi, scale: yieldScale,
                                  inverted: MapMetric.yield.inverted),
                       Ramp.stops.first)
        XCTAssertEqual(Ramp.color(value: yieldScale.lo, scale: yieldScale,
                                  inverted: MapMetric.yield.inverted),
                       Ramp.stops.last)
        XCTAssertEqual(MapMetric.ppm.colouredCount(in: snapshot), 98)
        XCTAssertEqual(MapMetric.change1y.colouredCount(in: snapshot), 92)
        XCTAssertEqual(MapMetric.rent.colouredCount(in: snapshot), 95)
        XCTAssertEqual(MapMetric.yield.colouredCount(in: snapshot), 93)
        // A below-gate town is never coloured, whatever the metric.
        let below = try XCTUnwrap(snapshot.belowGate.first)
        for metric in MapMetric.allCases {
            XCTAssertNil(metric.value(of: below, in: snapshot), metric.rawValue)
        }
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

extension NadlanTests {
    /// Polygons: outlines bundle, every shaped town is drawn (grey when
    /// it has no reliable figure), hoods appear only for the selected
    /// town at city zoom, and a hood under 5 sales never headlines a
    /// figure. Counts pin the bundled join coverage: 917 of 982 towns
    /// have an outline. The loose name join (maqaf/dash variants,
    /// doubled letters) recovered Tel Aviv, Herzliya, Nahariya,
    /// Shoham and nine Kiryat towns; only five reliable towns still
    /// stay dots, and no shape is invented for them.
    func testPolygonsAndHoodGating() throws {
        let snapshot = try snapshot()
        XCTAssertEqual(snapshot.townShapes.count, 917)
        XCTAssertEqual(snapshot.hoods.count, 1352)
        XCTAssertEqual(Set(snapshot.hoods.map(\.townCode)).count, 105)
        XCTAssertEqual(snapshot.hoods.filter(\.reliable).count, 1005)
        for hood in snapshot.hoods {
            if hood.deals < Hood.minSales {
                XCTAssertNil(hood.headlinePpm, hood.name)
            } else {
                XCTAssertEqual(hood.headlinePpm, hood.ppm, hood.name)
            }
        }
        // The wildest bundled hood (₪258,844/m² on 1 sale) stays figureless.
        let wild = try XCTUnwrap(snapshot.hoods.max { ($0.ppm ?? 0) < ($1.ppm ?? 0) })
        XCTAssertEqual(wild.deals, 1)
        XCTAssertNil(wild.headlinePpm)

        let country = snapshot.mapPolygons(selectedTown: nil, selectedHood: nil)
        XCTAssertEqual(country.count, 917)
        XCTAssertFalse(country.contains { $0.id.hasPrefix("hood:") })
        // Grey towns are drawn, not omitted: of the 917 shaped
        // towns, 98 gate-passing apartment towns are coloured and
        // the other 819 are solid no-data grey (below the 30-sale
        // gate, no figure, or large-homes not comparable).
        XCTAssertEqual(country.filter { $0.style.fill == Ramp.grey }.count, 819)
        XCTAssertEqual(country.filter { $0.style.fill != Ramp.grey }.count, 98)
        // Solid shading everywhere: no half-transparent fills,
        // grey included; white edge on every town outline.
        XCTAssertTrue(country.allSatisfy { $0.style.fillAlpha == 1.0 })
        XCTAssertTrue(country.allSatisfy {
            $0.style.stroke == 0xFFFFFF && abs($0.style.strokeAlpha - 0.8) < 0.001
        })
        // Rent view colours only gate-passing towns with a rent
        // figure, and hides the hood layer.
        let rentMap = snapshot.mapPolygons(selectedTown: snapshot.byCode[3000],
                                           selectedHood: nil, metric: .rent)
        XCTAssertFalse(rentMap.contains { $0.id.hasPrefix("hood:") })
        XCTAssertEqual(rentMap.filter { $0.style.fill != Ramp.grey }.count,
                       snapshot.ranked.filter {
                           snapshot.townShapes[$0.code] != nil
                               && MapMetric.rent.value(of: $0, in: snapshot) != nil
                       }.count)

        // Jerusalem has both an outline and neighbourhoods.
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        let city = snapshot.mapPolygons(selectedTown: jerusalem, selectedHood: nil)
        let hoodPolys = city.filter { $0.id.hasPrefix("hood:") }
        XCTAssertEqual(hoodPolys.count, snapshot.hoods(of: jerusalem).count)
        XCTAssertGreaterThan(hoodPolys.count, 10)
        XCTAssertTrue(city.contains { $0.id == "town:3000" && $0.selected })
        // At country zoom the hood layer hides; the town outline stays.
        let zoomedOut = snapshot.mapPolygons(selectedTown: jerusalem,
                                             selectedHood: nil, showHoods: false)
        XCTAssertFalse(zoomedOut.contains { $0.id.hasPrefix("hood:") })
        XCTAssertTrue(zoomedOut.contains { $0.id == "town:3000" && $0.selected })
        // Tap hit-test: Jerusalem's centre selects a hood or the town,
        // never a neighbouring town.
        let hit = MapPolygon.hitTest(lat: 31.7767, lon: 35.2345, in: city)
        XCTAssertTrue(hit?.id.hasPrefix("hood:") == true || hit?.id == "town:3000",
                      hit?.id ?? "nil")

        // Tel Aviv, Herzliya, Nahariya, Shoham and the Kiryat towns
        // used to lose their outlines to spelling variants in the
        // name join (תל־אביב–יפו, הרצליה, קרית…); they shade now,
        // and Tel Aviv's 60 hoods still shade on top at city zoom.
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertNotNil(snapshot.townShapes[telAviv.code])
        for code in [6400, 9100, 1304, 6800, 9500, 2630, 9600, 1137, 8200, 1034, 469, 2800] {
            XCTAssertNotNil(snapshot.townShapes[code], "town \(code) outline")
        }
        let telAvivCity = snapshot.mapPolygons(selectedTown: telAviv, selectedHood: nil)
        XCTAssertTrue(telAvivCity.contains { $0.id == "town:5000" && $0.selected })
        XCTAssertEqual(telAvivCity.filter { $0.id.hasPrefix("hood:") }.count, 60)
        let dotTowns = snapshot.current.filter { snapshot.townShapes[$0.code] == nil }
        XCTAssertEqual(Set(dotTowns.map(\.code)), [66, 340, 959, 1056, 1141])
    }
}

extension NadlanTests {
    /// Rent, rooms, quarters and hood extras decode from the
    /// bundled nadlan2 files, with their gates intact and no
    /// figure shown below them.
    func testRentRoomsQuartersAndHoodExtras() throws {
        let snapshot = try snapshot()
        XCTAssertEqual(snapshot.rent.count, 180)
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        let rent = try XCTUnwrap(snapshot.rent(of: jerusalem))
        XCTAssertEqual(rent.rent, 5700)
        XCTAssertEqual(rent.yield, 2.42)
        XCTAssertEqual(rent.rooms["4"], 7200)

        XCTAssertEqual(snapshot.roomBands.count, 112)
        XCTAssertEqual(snapshot.roomBandYear, 2025)
        let bands = snapshot.roomBands(of: jerusalem)
        XCTAssertEqual(bands.count, 4)
        XCTAssertTrue(bands.allSatisfy { $0.sales >= Gate.roomSales })
        for town in snapshot.towns {
            XCTAssertTrue(snapshot.roomBands(of: town)
                .allSatisfy { $0.sales >= Gate.roomSales }, town.he)
        }

        XCTAssertEqual(snapshot.quarters.count, 189)
        XCTAssertEqual(snapshot.quarterLabels.count, 12)
        XCTAssertTrue(snapshot.quartersPartialLast)
        let quarters = snapshot.quarters(of: jerusalem)
        XCTAssertEqual(quarters.count, 12)
        XCTAssertEqual(snapshot.quarterLabel(quarters[quarters.count - 1]), "2026Q3")
        XCTAssertTrue(quarters.allSatisfy { $0.sales >= Gate.roomSales })

        // Hood extras cover every polygon; 592 hoods carry a rent.
        XCTAssertEqual(snapshot.hoods.filter { $0.rent != nil }.count, 592)
        XCTAssertTrue(snapshot.hoods.allSatisfy { !$0.amenities.isEmpty })
        // Hood list is most-sales first, not dearest first.
        let hoods = snapshot.hoods(of: jerusalem)
        XCTAssertEqual(hoods.map(\.deals), hoods.map(\.deals).sorted(by: >))
    }
}

extension NadlanTests {
    func testPpmRankOnlyForComparableRankedTowns() throws {
        let snapshot = try snapshot()
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        XCTAssertEqual(snapshot.ppmRank(of: telAviv)?.rank, 1)
        XCTAssertEqual(snapshot.ppmRank(of: telAviv)?.of, 98)
        let jerusalem = try XCTUnwrap(snapshot.byCode[3000])
        XCTAssertEqual(snapshot.ppmRank(of: jerusalem)?.rank, 5)
        // Below-gate and large-homes towns are never given a rank.
        for town in snapshot.towns where town.largeHomes || !snapshot.passesGate(town) {
            XCTAssertNil(snapshot.ppmRank(of: town), town.he)
        }
    }

    /// The place-card benchmark: only a gate-passing, comparable town
    /// in the latest full year is compared with the national median.
    func testNationalGapOnlyForComparableGatedTowns() throws {
        let snapshot = try snapshot()
        let telAviv = try XCTUnwrap(snapshot.byCode[5000])
        let gap = try XCTUnwrap(snapshot.nationalGap(of: telAviv))
        let national = try XCTUnwrap(snapshot.nationalLatest?.medianPpm)
        XCTAssertEqual(gap, (55843.0 / national - 1) * 100, accuracy: 0.0001)
        for town in snapshot.towns where snapshot.nationalGap(of: town) != nil {
            XCTAssertTrue(snapshot.passesGate(town))
            XCTAssertEqual(town.ppmYear, snapshot.meta.latestFullYear)
            XCTAssertFalse(town.largeHomes)
        }
        let below = try XCTUnwrap(snapshot.belowGate.first)
        XCTAssertNil(snapshot.nationalGap(of: below))
    }

    func testSnapshotAgeDays() {
        let parser = DateFormatter()
        parser.locale = Locale(identifier: "en_US_POSIX")
        parser.dateFormat = "yyyy-MM-dd"
        let now = parser.date(from: "2026-12-27")!
        XCTAssertEqual(Fmt.snapshotAgeDays(dealsThrough: "2026-09-17", now: now), 101)
        XCTAssertEqual(Fmt.snapshotAgeDays(dealsThrough: "2026-12-27", now: now), 0)
        XCTAssertNil(Fmt.snapshotAgeDays(dealsThrough: "not a date", now: now))
    }
}
