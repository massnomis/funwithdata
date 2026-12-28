import XCTest
import ZiondataKit
@testable import Bus2

final class DecodingTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try APIClient.decoder().decode(T.self, from: Data(contentsOf: url))
    }

    func testBusesAndStops() throws {
        let area: BusFeed = try fixture("area")
        XCTAssertEqual(area.buses.count, 4)
        XCTAssertNotNil(Format.date(area.buses[0].at))
        let near: Stops = try fixture("nearby")
        XCTAssertNotNil(near.stops.first?.walk?.minutes)
        XCTAssertNotNil(near.stops.first?.distanceM)
        let search: Stops = try fixture("stops")
        XCTAssertEqual(search.stops.count, 3)
    }

    func testNaNLineIsNotShownAndOperatorsDecode() throws {
        let json = #"{"id": "v", "lat": 1, "lon": 2, "line": "NaN"}"#
        XCTAssertNil(try APIClient.decoder().decode(Bus.self, from: Data(json.utf8)).lineName)
        // Internal line references are not public line numbers.
        for internalRef in ["39163", "2255", "45246"] {
            let ref = #"{"id": "v", "lat": 1, "lon": 2, "line": "\#(internalRef)"}"#
            XCTAssertNil(try APIClient.decoder().decode(Bus.self, from: Data(ref.utf8)).lineName, internalRef)
        }
        for publicLine in ["5", "480", "161"] {
            let ref = #"{"id": "v", "lat": 1, "lon": 2, "line": "\#(publicLine)"}"#
            XCTAssertEqual(try APIClient.decoder().decode(Bus.self, from: Data(ref.utf8)).lineName, publicLine)
        }
        let operators: Operators = try fixture("operators")
        XCTAssertFalse(operators.operators.isEmpty)
    }

    func testStopBoardAndRoutes() throws {
        let board: StopBoard = try fixture("board")
        XCTAssertNotNil(board.departures.first?.operatorName)
        XCTAssertNotNil(Format.date(board.departures.first?.depart))
        let line: LineRoute = try fixture("line")
        XCTAssertTrue(line.found)
        XCTAssertEqual(line.shape?.stops.first?.coordinates.count, 2)
        let shapes: Shapes = try fixture("shapes")
        XCTAssertEqual(shapes.shapes.count, 2)
        // Fixtures declare no geometry: geometry missing, nothing drawn
        // as a street until the server declares gtfs_shape.
        XCTAssertEqual(line.routeGeometry, .missing)
        XCTAssertTrue(line.mapPath.isEmpty)
        XCTAssertTrue(shapes.shapes.allSatisfy { shapes.mapPath($0).isEmpty })
    }

    func testDelaysStatusAndChanges() throws {
        let delays: Delays = try fixture("delays")
        XCTAssertEqual(delays.delays?.count, 3)
        XCTAssertNotNil(delays.delays?.first?.lateMin)
        XCTAssertNotNil(delays.unusual?.first?.line)
        let status: FeedStatus = try fixture("status")
        XCTAssertNotNil(status.feedNewestPing)
        let none: RouteChanges = try fixture("routechanges")
        XCTAssertEqual(none.status, "ready")
        XCTAssertFalse(none.unavailable)
        // A comparison that could not run is unavailable, not "nothing changed".
        let down: RouteChanges = try fixture("routechanges_unavailable")
        XCTAssertTrue(down.unavailable)
        XCTAssertEqual(down.linesChecked, 0)
        let some: RouteChanges = try fixture("routechanges_filled")
        XCTAssertEqual(some.changes?.first?.stopsAdded?.count, 1)
    }

    func testDelayDescriptionsInHebrew() {
        func delay(_ description: String) -> Delay {
            Delay(busId: "v", lateMin: nil, kind: "delayed", description: description,
                  lat: nil, lon: nil, lineRef: nil, operatorRef: nil, line: nil, at: nil)
        }
        let cases: [(String, String)] = [
            ("Left its first stop 63 min late", "יצא מהתחנה הראשונה באיחור של 63 דק׳"),
            ("Still at its first stop 20 min after its scheduled start",
             "עדיין בתחנה הראשונה, 20 דק׳ אחרי שעת היציאה המתוכננת"),
            ("First seen 60 min after its scheduled start",
             "נראה לראשונה 60 דק׳ אחרי שעת היציאה המתוכננת"),
            ("Running about 9 min ahead of its timetable", "מקדים את לוח הזמנים בכ־9 דק׳"),
            ("654 m apart", "במרחק 654 מטר זה מזה"),
            ("284 m apart, 3 min between reports", "במרחק 284 מטר זה מזה, 3 דק׳ בין הדיווחים"),
            ("Stood 14 min in one place mid-route", "עמד 14 דק׳ במקום אחד באמצע המסלול"),
            ("Stood 14 min in one place mid-route, still there",
             "עמד 14 דק׳ במקום אחד באמצע המסלול, עדיין שם"),
            ("900 m from its route, off it for 11 min", "במרחק 900 מטר מהמסלול, מחוץ לו כבר 11 דק׳"),
        ]
        for (english, hebrew) in cases {
            XCTAssertEqual(delay(english).localizedDescription(hebrew: true), hebrew, english)
            XCTAssertEqual(delay(english).localizedDescription(hebrew: false), english)
        }
        // A shape this build does not know is shown as the server wrote
        // it, in either language, rather than guessed at.
        let unknown = "Something new 42"
        XCTAssertEqual(delay(unknown).localizedDescription(hebrew: true), unknown)
    }

    func testTripPlanDecodes() throws {
        let plan: TripPlan = try fixture("trips")
        XCTAssertEqual(plan.trips.first?.minutes, 25)
        XCTAssertEqual(plan.connections.first?.legs.count, 2)
        XCTAssertEqual(plan.connections.first?.changeStop?.name, "Arlozorov")
        // Nearby expansion: the connection boards a minute's walk from
        // the picked stop, and says so; the direct ride is exact.
        XCTAssertEqual(plan.expanded, true)
        XCTAssertEqual(plan.searchRadiusM, 500)
        XCTAssertEqual(plan.trips.first?.board?.name, "A")
        XCTAssertEqual(plan.trips.first?.walkFrom?.minutes, 0)
        XCTAssertEqual(plan.connections.first?.board?.name, "A nearby")
        XCTAssertEqual(plan.connections.first?.walkFrom?.minutes, 1)
        XCTAssertEqual(plan.connections.first?.walkFrom?.toStopId, 11)
        XCTAssertEqual(plan.connections.first?.totalMinutes, 51)
        XCTAssertEqual(plan.connections.first?.expanded, true)
    }

    func testTripPlanDefaultsMissingArrays() throws {
        let plan = try APIClient.decoder().decode(
            TripPlan.self, from: Data(#"{"searched_rides": 0}"#.utf8))
        XCTAssertTrue(plan.trips.isEmpty)
        XCTAssertTrue(plan.connections.isEmpty)
        XCTAssertNil(plan.expanded)
    }

    func testTilesCoverTheViewNearestFirst() {
        let squares = Tiles.covering(south: 32.05, north: 32.15, west: 34.75, east: 34.85)
        XCTAssertEqual(squares.count, 4)
        XCTAssertTrue(squares.contains(.init(y: 320, x: 347)))
        XCTAssertEqual(Tiles.covering(south: 29, north: 33, west: 34, east: 36).count, 9)
    }

    private func bus(_ id: String, _ lat: Double, _ lon: Double, _ speed: Double?) -> Bus {
        Bus(id: id, lat: lat, lon: lon, speed: speed, line: "5", lineRef: nil,
            operatorRef: nil, operatorName: nil, from: nil, to: nil, at: nil, delayMin: nil)
    }

    func testTrafficDiscsNeedEnoughMovingBuses() {
        // Same shape as OG test_speed_grid_needs_enough_moving_buses.
        let discs = TrafficSpeed.discs(from: [
            bus("a", 32.080, 34.780, 20),
            bus("b", 32.0801, 34.7801, 25),
            bus("c", 32.0802, 34.7802, 30),
            bus("d", 32.090, 34.790, 40),   // other cell, too few
            bus("e", 32.080, 34.780, 1),    // stopped: ignored
            bus("f", 32.080, 34.780, nil),  // no speed: ignored
        ])
        XCTAssertEqual(discs.count, 1)
        XCTAssertEqual(discs.first?.vehicles, 3)
        XCTAssertEqual(discs.first?.kmh, 25)
        // Centre is the mean position of the moving buses, as in OG,
        // not the geometric centre of the grid cell.
        XCTAssertEqual(discs.first?.lat ?? 0, 32.0801, accuracy: 0.000_001)
        XCTAssertEqual(discs.first?.lon ?? 0, 34.7801, accuracy: 0.000_001)
        // Even count: median is the mean of the middle pair (25),
        // not the upper-middle value (30).
        let even = TrafficSpeed.discs(from: [
            bus("a", 32.080, 34.780, 10), bus("b", 32.080, 34.780, 20),
            bus("c", 32.080, 34.780, 30), bus("d", 32.080, 34.780, 40),
        ])
        XCTAssertEqual(even.first?.kmh, 25)
        XCTAssertEqual(TrafficSpeed.discs(from: []).count, 0)
        XCTAssertEqual(TrafficSpeed.discs(from: [bus("a", 32.08, 34.78, 2),
                                                 bus("b", 32.08, 34.78, 2),
                                                 bus("c", 32.08, 34.78, 2)]).count, 0)
    }

    func testTrafficColoursGoGreenToRed() {
        // Canonical green→red: fast green, 15 km/h yellow, slow red.
        XCTAssertEqual(TrafficSpeed.colour(kmh: 40), 0x0F7A45)
        XCTAssertEqual(TrafficSpeed.colour(kmh: 30), 0x0F7A45)
        XCTAssertEqual(TrafficSpeed.colour(kmh: 15), 0xF2C14E)
        XCTAssertEqual(TrafficSpeed.colour(kmh: 10), 0xF09C4D)
        XCTAssertEqual(TrafficSpeed.colour(kmh: 0), 0xD63B3B)
        // Even-count median is the mean of the middle pair, as in OG.
        XCTAssertEqual(TrafficSpeed.median([10, 20, 30, 40]), 25)
    }

    func testStopAddressIsOnlyWhatTheSourceSends() throws {
        // Today's server shape: name/city/code/lat/lon, no address field.
        let today = #"{"id": 1, "code": "20700", "name": "Ibn Gabirol/Arlozorov", "city": "Tel Aviv-Yafo", "lat": 32.0849, "lon": 34.7818}"#
        let stop = try APIClient.decoder().decode(Stop.self, from: Data(today.utf8))
        XCTAssertNil(stop.streetAddress)
        XCTAssertNil(stop.addressLine)
        XCTAssertEqual(stop.cityName, "Tel Aviv-Yafo")
        // Blank city (the feed's railway stations) is unknown, not "".
        let blank = #"{"id": 2, "code": "3700", "name": "Railway station", "city": "", "lat": 32.0, "lon": 34.8}"#
        let station = try APIClient.decoder().decode(Stop.self, from: Data(blank.utf8))
        XCTAssertNil(station.cityName)
        XCTAssertNil(station.addressLine)
        // When a source does send a street address, it is shown with the city.
        let addressed = #"{"id": 3, "code": "1", "name": "X", "city": "Haifa", "address": "Herzl 12", "lat": 32.8, "lon": 35.0}"#
        let withAddress = try APIClient.decoder().decode(Stop.self, from: Data(addressed.utf8))
        XCTAssertEqual(withAddress.addressLine, "Herzl 12, Haifa")
        let streetOnly = #"{"id": 4, "name": "X", "city": " ", "street": "Herzl", "lat": 32.8, "lon": 35.0}"#
        let street = try APIClient.decoder().decode(Stop.self, from: Data(streetOnly.utf8))
        XCTAssertEqual(street.addressLine, "Herzl")
        XCTAssertNil(street.cityName)
        // Route halts: blank city reads as unknown, never empty or invented.
        let halt = try APIClient.decoder().decode(
            LineRoute.Shape.Halt.self,
            from: Data(#"{"name": "Railway station", "city": "", "coordinates": [34.8, 32.0]}"#.utf8))
        XCTAssertNil(halt.cityName)
        XCTAssertFalse(halt.locationText.isEmpty)
        XCTAssertTrue(["City unknown", "העיר לא ידועה"].contains(halt.locationText))
    }

    func testLiveMapRules() {
        // Clustering hysteresis: on past 0.10, off only below 0.07, so
        // hovering at one zoom does not flip every pin back and forth.
        XCTAssertFalse(LiveMapRules.clusters(span: 0.09, filterEmpty: true, current: false))
        XCTAssertTrue(LiveMapRules.clusters(span: 0.11, filterEmpty: true, current: false))
        XCTAssertTrue(LiveMapRules.clusters(span: 0.08, filterEmpty: true, current: true))
        XCTAssertFalse(LiveMapRules.clusters(span: 0.06, filterEmpty: true, current: true))
        XCTAssertFalse(LiveMapRules.clusters(span: 0.20, filterEmpty: false, current: true))
        XCTAssertEqual(LiveMapRules.cap(span: 0.05, filterEmpty: true), 350)
        XCTAssertEqual(LiveMapRules.cap(span: 0.10, filterEmpty: true), 200)
        XCTAssertEqual(LiveMapRules.cap(span: 0.20, filterEmpty: true), 120)
        XCTAssertEqual(LiveMapRules.cap(span: 0.20, filterEmpty: false), 350)
        // As-of is the server's fetch time, never later than receipt.
        let received = Format.date("2026-12-26T20:20:00+00:00")!
        XCTAssertEqual(LiveMapRules.tileAsOf(fetchedAt: "2026-12-26T20:18:11+00:00", receivedAt: received),
                       Format.date("2026-12-26T20:18:11+00:00"))
        XCTAssertEqual(LiveMapRules.tileAsOf(fetchedAt: nil, receivedAt: received), received)
        XCTAssertEqual(LiveMapRules.tileAsOf(fetchedAt: "2026-12-26T20:25:00+00:00", receivedAt: received), received)
        // Labels close in or for one filtered line only.
        XCTAssertTrue(LiveMapRules.showsLabels(span: 0.05, filterEmpty: true))
        XCTAssertFalse(LiveMapRules.showsLabels(span: 0.20, filterEmpty: true))
        XCTAssertTrue(LiveMapRules.showsLabels(span: 0.20, filterEmpty: false))
    }

    func testFeedFreshnessFieldsDecodeAndOldAnswersStillWork() throws {
        let json = #"{"fetched_at": "2026-12-27T19:11:00+00:00", "count": 1, "late": 0, "stale": true, "cache_age_s": 87.5, "newest_ping_at": "2026-12-27T19:10:20+00:00", "median_ping_age_s": 232, "buses": []}"#
        let feed = try APIClient.decoder().decode(BusFeed.self, from: Data(json.utf8))
        XCTAssertEqual(feed.stale, true)
        XCTAssertEqual(feed.cacheAgeS, 87.5)
        XCTAssertEqual(feed.medianPingAgeS, 232)
        XCTAssertNotNil(Format.date(feed.newestPingAt))
        let old = try APIClient.decoder().decode(
            BusFeed.self, from: Data(#"{"fetched_at": null, "buses": []}"#.utf8))
        XCTAssertNil(old.stale)
        XCTAssertNil(old.medianPingAgeS)
    }

    func testPingAgeFadeAndDrop() throws {
        let now = Format.date("2026-12-27T19:16:00+00:00")!
        func bus(at: String?) throws -> Bus {
            let atJSON = at.map { #", "at": "\#($0)""# } ?? ""
            return try APIClient.decoder().decode(
                Bus.self, from: Data(#"{"id": "v", "lat": 32, "lon": 34.8\#(atJSON)}"#.utf8))
        }
        XCTAssertEqual(LiveMapRules.pingAge(try bus(at: "2026-12-27T19:13:00+00:00"), now: now), 180)
        XCTAssertNil(LiveMapRules.pingAge(try bus(at: nil), now: now))
        // Full opacity to 180s, fading after, dropped past 600s.
        XCTAssertEqual(LiveMapRules.opacity(ageSeconds: 0), 1)
        XCTAssertEqual(LiveMapRules.opacity(ageSeconds: 180), 1)
        XCTAssertEqual(LiveMapRules.opacity(ageSeconds: 390), 0.65, accuracy: 0.001)  // stepped fade
        XCTAssertEqual(LiveMapRules.opacity(ageSeconds: 600), 0.25)
        XCTAssertEqual(LiveMapRules.opacity(ageSeconds: nil), 0.5)
        XCTAssertFalse(LiveMapRules.isDropped(ageSeconds: 600))
        XCTAssertTrue(LiveMapRules.isDropped(ageSeconds: 601))
        XCTAssertFalse(LiveMapRules.isDropped(ageSeconds: nil))
    }

    func testOnRouteKeepsOnlyThisLineAndOperator() throws {
        func bus(_ id: String, _ lineRef: Int, _ op: String) throws -> Bus {
            let json = #"{"id": "\#(id)", "lat": 32, "lon": 34.8, "line_ref": \#(lineRef), "operator_ref": "\#(op)"}"#
            return try APIClient.decoder().decode(Bus.self, from: Data(json.utf8))
        }
        let buses = try [bus("b", 10, "5"), bus("a", 10, "5"), bus("c", 10, "3"), bus("d", 11, "5")]
        XCTAssertEqual(LiveMapRules.onRoute(buses, lineRef: 10, operatorRef: "5").map(\.id), ["a", "b"])
    }

    func testLiveMapKPIsAndHebrewSuffixLine() throws {
        func bus(_ id: String, _ line: String, _ op: String, _ speed: Double) throws -> Bus {
            let json = #"{"id": "\#(id)", "lat": 32, "lon": 34.8, "line": "\#(line)", "operator_ref": "\#(op)", "speed": \#(speed)}"#
            return try APIClient.decoder().decode(Bus.self, from: Data(json.utf8))
        }
        // A Hebrew-suffix line is a public line number, not an internal ref.
        XCTAssertEqual(try bus("x", "5א", "5", 10).lineName, "5א")
        let buses = try [bus("a", "5", "5", 0), bus("b", "5", "5", 20),
                         bus("c", "5א", "3", 40), bus("d", "480", "3", 2)]
        let kpis = LiveMapRules.kpis(buses)
        XCTAssertEqual(kpis.lines, 3)
        XCTAssertEqual(kpis.operators, 2)
        XCTAssertEqual(kpis.movingShare, 50)  // 20 and 40 km/h of four buses
        XCTAssertEqual(kpis.medianMovingKmh, 30)
        XCTAssertEqual(LiveMapRules.kpis([]).movingShare, 0)
        XCTAssertNil(LiveMapRules.kpis([]).medianMovingKmh)
    }

    // MARK: - Latency honesty

    private func agedBus(_ id: String, ageSeconds: Double, now: Date,
                         lat: Double = 32.08, lon: Double = 34.78, line: String = "5") -> Bus {
        let at = ISO8601DateFormatter().string(from: now.addingTimeInterval(-ageSeconds))
        return Bus(id: id, lat: lat, lon: lon, speed: 20, line: line, lineRef: nil,
                   operatorRef: nil, operatorName: nil, from: nil, to: nil, at: at, delayMin: nil)
    }

    func testQuietBusesHiddenUnlessFeedBehind() {
        let now = Date()
        // One fresh bus, one quiet for 20 minutes: the quiet one is a
        // finished ride posing as a live position.
        let mixed = [agedBus("a", ageSeconds: 120, now: now),
                     agedBus("b", ageSeconds: 1200, now: now)]
        let result = LiveMapRules.freshEnough(mixed, now: now)
        XCTAssertEqual(result.kept.map(\.id), ["a"])
        XCTAssertEqual(result.dropped, 1)
        // Feed itself behind (newest report 10 min old): show everything,
        // the age label tells the truth instead of an empty map.
        let behind = [agedBus("a", ageSeconds: 600, now: now),
                      agedBus("b", ageSeconds: 1800, now: now)]
        XCTAssertEqual(LiveMapRules.freshEnough(behind, now: now).kept.count, 2)
        XCTAssertEqual(LiveMapRules.freshEnough([], now: now).kept.count, 0)
    }

    func testMedianReportAge() {
        let now = Date()
        let buses = [agedBus("a", ageSeconds: 60, now: now),
                     agedBus("b", ageSeconds: 180, now: now),
                     agedBus("c", ageSeconds: 300, now: now)]
        XCTAssertEqual(LiveMapRules.medianReportAgeSeconds(buses, now: now) ?? 0, 180, accuracy: 2)
        XCTAssertNil(LiveMapRules.medianReportAgeSeconds([], now: now))
    }

    func testCountryCellsGroupAndCount() {
        let now = Date()
        let buses = [
            agedBus("a", ageSeconds: 60, now: now, lat: 32.08, lon: 34.78, line: "5"),
            agedBus("b", ageSeconds: 60, now: now, lat: 32.09, lon: 34.79, line: "161"),
            agedBus("c", ageSeconds: 60, now: now, lat: 31.78, lon: 35.21, line: "480"),
        ]
        let cells = CountryClusters.cells(from: buses)
        XCTAssertEqual(cells.count, 2)
        XCTAssertEqual(cells.first?.count, 2)  // busiest first
        XCTAssertEqual(cells.first?.sampleLines, ["5", "161"])
        XCTAssertEqual(CountryClusters.cells(from: []).count, 0)
    }

    func testFeedAgeFieldsDecodeAndOldShapeStillWorks() throws {
        let fresh = #"{"fetched_at":"2026-12-27T19:17:00+00:00","count":1,"stale":false,"window_min":6,"truncated":false,"newest_ping":"2026-12-27T19:16:30+00:00","median_ping_age_s":158,"quiet_dropped":12,"buses":[]}"#
        let feed = try APIClient.decoder().decode(BusFeed.self, from: Data(fresh.utf8))
        XCTAssertEqual(feed.medianPingAgeS, 158)
        XCTAssertEqual(feed.windowMin, 6)
        XCTAssertEqual(feed.quietDropped, 12)
        // The currently deployed server sends none of these.
        let old = #"{"fetched_at":"2026-12-27T19:17:00+00:00","count":0,"buses":[]}"#
        let oldFeed = try APIClient.decoder().decode(BusFeed.self, from: Data(old.utf8))
        XCTAssertNil(oldFeed.medianPingAgeS)
        let traces = #"{"fetched_at":"2026-12-27T19:17:00+00:00","geometry":"stop-to-stop","traces":[{"line":"5","line_ref":10,"operator_ref":"5","path":[[34.78,32.08],[34.79,32.09]]}],"routes_in_square":3,"missing":2,"truncated":false}"#
        let decoded = try APIClient.decoder().decode(Traces.self, from: Data(traces.utf8))
        XCTAssertEqual(decoded.geometry, "stop-to-stop")
        XCTAssertEqual(decoded.traces.first?.path.count, 2)
        XCTAssertEqual(decoded.missing, 2)
        // Stop-to-stop traces are geometry missing: not drawn.
        XCTAssertTrue(decoded.effectiveTraces[0].mapPath.isEmpty)
        // Declared gtfs_shape traces are drawn (payload or per trace).
        let gtfs = #"{"geometry":"gtfs_shape","traces":[{"line":"5","path":[[34.78,32.08],[34.79,32.09]]},{"line":"6","geometry":"stop_to_stop","path":[[34.78,32.08],[34.79,32.09]]}]}"#
        let drawn = try APIClient.decoder().decode(Traces.self, from: Data(gtfs.utf8))
        XCTAssertEqual(drawn.effectiveTraces[0].mapPath.count, 2)
        XCTAssertTrue(drawn.effectiveTraces[1].mapPath.isEmpty)
    }
}
