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

    func testTripPlanDecodes() throws {
        let plan: TripPlan = try fixture("trips")
        XCTAssertEqual(plan.trips.first?.minutes, 25)
        XCTAssertEqual(plan.connections.first?.legs.count, 2)
        XCTAssertEqual(plan.connections.first?.changeStop?.name, "Arlozorov")
    }

    func testTilesCoverTheViewNearestFirst() {
        let squares = Tiles.covering(south: 32.05, north: 32.15, west: 34.75, east: 34.85)
        XCTAssertEqual(squares.count, 4)
        XCTAssertTrue(squares.contains(.init(y: 320, x: 347)))
        XCTAssertEqual(Tiles.covering(south: 29, north: 33, west: 34, east: 36).count, 9)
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

    func testOnRouteKeepsOnlyThisLineAndOperator() throws {
        func bus(_ id: String, _ lineRef: Int, _ op: String) throws -> Bus {
            let json = #"{\"id\": \"\#(id)\", \"lat\": 32, \"lon\": 34.8, \"line_ref\": \#(lineRef), \"operator_ref\": \"\#(op)\"}"#
            return try APIClient.decoder().decode(Bus.self, from: Data(json.utf8))
        }
        let buses = try [bus("b", 10, "5"), bus("a", 10, "5"), bus("c", 10, "3"), bus("d", 11, "5")]
        XCTAssertEqual(LiveMapRules.onRoute(buses, lineRef: 10, operatorRef: "5").map(\.id), ["a", "b"])
    }

    func testTrafficCellsNeedThreeMovingBusesAndUseTheMedian() throws {
        func bus(_ id: String, _ speed: Double) throws -> Bus {
            let json = #"{\"id\": \"\#(id)\", \"lat\": 32.075, \"lon\": 34.79, \"speed\": \#(speed)}"#
            return try APIClient.decoder().decode(Bus.self, from: Data(json.utf8))
        }
        // Two moving + one stopped: no disc. Three moving: median speed.
        XCTAssertTrue(LiveMapRules.trafficCells(try [bus("a", 10), bus("b", 20), bus("c", 0)]).isEmpty)
        let cells = LiveMapRules.trafficCells(try [bus("a", 10), bus("b", 20), bus("c", 40), bus("d", 1)])
        XCTAssertEqual(cells.count, 1)
        XCTAssertEqual(cells.first?.speed, 20)
        XCTAssertEqual(cells.first?.buses, 3)
    }
}
