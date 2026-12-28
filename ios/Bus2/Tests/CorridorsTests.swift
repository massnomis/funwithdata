import XCTest
import ZiondataKit
@testable import Bus2

final class CorridorsTests: XCTestCase {
    private func fixture() throws -> CorridorsResponse {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "corridors", withExtension: "json"))
        return try APIClient.decoder().decode(CorridorsResponse.self, from: Data(contentsOf: url))
    }

    func testDecodesMorningCorridors() throws {
        let answer = try fixture()
        XCTAssertEqual(answer.basis, "scheduled")
        XCTAssertEqual(answer.windowLabel, "07:00–09:00")
        XCTAssertEqual(answer.windowHours, 2)
        XCTAssertEqual(answer.corridors.count, 3)

        let busiest = answer.corridors[0]
        XCTAssertEqual(busiest.id, "101-102-3")
        XCTAssertEqual(busiest.lines, ["5", "18", "72"])
        XCTAssertEqual(busiest.distinctLines, 3)
        XCTAssertEqual(busiest.departures, 84)
        XCTAssertEqual(busiest.departuresPerHour, 42)
        XCTAssertEqual(busiest.score, 7.8)
        XCTAssertEqual(busiest.scoreBasis, "morning_peak_departures")
        XCTAssertEqual(busiest.headwayMinutes, 1.4)
        XCTAssertEqual(busiest.colorHex, "#d9c93a")
        XCTAssertEqual(CorridorRules.serverColour(busiest), 0xD9C93A)
        XCTAssertEqual(busiest.bearingDeg, 4)
        XCTAssertNotNil(busiest.directionText)
        XCTAssertEqual(busiest.fromStopID, 101)
        XCTAssertEqual(busiest.toStop?.name, "Ibn Gvirol/Nordau")
        // The fixture declares geometry stop_to_stop: listed, but
        // geometry missing — its path is not drawn as a street.
        XCTAssertEqual(answer.geometry, "stop_to_stop")
        XCTAssertEqual(busiest.routeGeometry, .missing)
        XCTAssertFalse(busiest.hasStreetPath)
        XCTAssertTrue(busiest.mapPath.isEmpty)
    }

    func testDecodesAlternateSpellings() throws {
        let answer = try fixture()
        let allenby = answer.corridors[1]
        XCTAssertEqual(allenby.departures, 30)
        XCTAssertEqual(allenby.departuresPerHour, 15)
        XCTAssertEqual(allenby.lines, ["4", "16"])
        XCTAssertEqual(allenby.fromLat ?? 0, 32.064, accuracy: 0.0001)
        XCTAssertEqual(allenby.fromLon ?? 0, 34.7705, accuracy: 0.0001)

        // Lines as objects, departures only, no ids or geometry.
        let quiet = answer.corridors[2]
        XCTAssertEqual(quiet.lines, ["9"])
        XCTAssertEqual(quiet.id, "Quiet Street→Calm Avenue")
        XCTAssertNil(quiet.fromStop)
        XCTAssertTrue(quiet.mapPath.isEmpty)
        XCTAssertNil(quiet.directionText)
    }

    func testDecodesBareArrayAndAlternateSpellings() throws {
        // trips/per_hour, comma-joined lines, a bare direction string:
        // the Streamlit corridors spellings still decode.
        let json = """
        [{"from_name": "A", "to_name": "B", "lines": "5, 18, 18",
          "trips": 20, "per_hour": 10.0, "direction": "eastbound",
          "score": 5.4, "score_basis": "morning_peak_departures"}]
        """
        let answer = try APIClient.decoder().decode(
            CorridorsResponse.self, from: Data(json.utf8))
        XCTAssertEqual(answer.corridors.count, 1)
        XCTAssertEqual(answer.corridors[0].lines, ["5", "18"])
        XCTAssertEqual(answer.corridors[0].departures, 20)
        XCTAssertEqual(answer.corridors[0].directionText, "eastbound")
        // The server score is 0-10; ranking normalises it to 0-100
        // and the rider reads it as sent.
        XCTAssertEqual(CorridorRules.score(answer.corridors[0], windowHours: 2,
                                           busiestPerHour: 10), 54)
        XCTAssertTrue(CorridorRules.scoreText(answer.corridors[0], windowHours: 2,
                                              busiestPerHour: 10)?.contains("5.4/10") == true)
    }

    func testGTFSGeometryAcceptedStraightRefused() throws {
        let path = "[[34.78,32.08],[34.785,32.085],[34.79,32.09]]"
        // Top-level gtfs_shape: drawn.
        var json = "{\"geometry\":\"gtfs_shape\",\"corridors\":[{\"name\":\"A\",\"departures\":10,\"path\":\(path)}]}"
        var answer = try APIClient.decoder().decode(CorridorsResponse.self, from: Data(json.utf8))
        XCTAssertEqual(answer.corridors[0].routeGeometry, .gtfsShape)
        XCTAssertEqual(answer.corridors[0].mapPath.count, 3)
        // Per-corridor gtfs_shape beats a stop_to_stop payload.
        json = "{\"geometry\":\"stop_to_stop\",\"corridors\":[{\"name\":\"A\",\"departures\":10,\"geometry\":\"gtfs_shape\",\"path\":\(path)}]}"
        answer = try APIClient.decoder().decode(CorridorsResponse.self, from: Data(json.utf8))
        XCTAssertEqual(answer.corridors[0].mapPath.count, 3)
        // Geometry box with coordinates.
        json = "{\"corridors\":[{\"name\":\"A\",\"departures\":10,\"geometry\":{\"kind\":\"gtfs_shape\",\"coordinates\":\(path)}}]}"
        answer = try APIClient.decoder().decode(CorridorsResponse.self, from: Data(json.utf8))
        XCTAssertEqual(answer.corridors[0].mapPath.count, 3)
        // Undeclared / schematic / ends only: geometry missing, no line.
        for payload in [
            "{\"corridors\":[{\"name\":\"A\",\"departures\":10,\"path\":\(path)}]}",
            "{\"geometry\":\"schematic\",\"corridors\":[{\"name\":\"A\",\"departures\":10,\"path\":\(path)}]}",
            "{\"geometry\":\"gtfs_shape\",\"corridors\":[{\"name\":\"A\",\"departures\":10,\"from\":{\"coordinates\":[34.78,32.08]},\"to\":{\"coordinates\":[34.79,32.09]}}]}",
        ] {
            answer = try APIClient.decoder().decode(CorridorsResponse.self, from: Data(payload.utf8))
            XCTAssertTrue(answer.corridors[0].mapPath.isEmpty, payload)
        }
        XCTAssertEqual(RouteGeometry(serverValue: "GTFS street shape"), .gtfsShape)
        XCTAssertEqual(RouteGeometry(serverValue: "stop-to-stop"), .missing)
        XCTAssertEqual(RouteGeometry(serverValue: nil), .missing)
    }

    func testFrequencyFromDeparturesAndWindow() {
        let corridor = Corridor(id: "x", departures: 30)
        XCTAssertEqual(CorridorRules.perHour(corridor, windowHours: 2), 15)
        XCTAssertEqual(CorridorRules.windowHours(from: "07:00", to: "09:00"), 2)
        XCTAssertNil(CorridorRules.windowHours(from: "09:00", to: "07:00"))
        XCTAssertNil(CorridorRules.windowHours(from: nil, to: "09:00"))
        // Nothing sent, nothing shown.
        XCTAssertNil(CorridorRules.perHour(Corridor(id: "y"), windowHours: 2))
        XCTAssertEqual(CorridorRules.frequencyText(42), "42")
        XCTAssertEqual(CorridorRules.frequencyText(12.5), "12.5")
    }

    func testFallbackScoreIsSquareRootScaled() {
        XCTAssertEqual(CorridorRules.localScore(perHour: 42, busiestPerHour: 42), 100)
        // A quarter of the busiest frequency scores half, not a quarter.
        XCTAssertEqual(CorridorRules.localScore(perHour: 10.5, busiestPerHour: 42), 50)
        XCTAssertNil(CorridorRules.localScore(perHour: nil, busiestPerHour: 42))
        XCTAssertNil(CorridorRules.localScore(perHour: 10, busiestPerHour: 0))
    }

    func testRankingIsBusiestFirst() throws {
        let answer = try fixture()
        let ranked = CorridorRules.ranked(answer.corridors, windowHours: answer.windowHours)
        XCTAssertEqual(ranked.map(\.id), ["101-102-3", "201-202-2", "Quiet Street→Calm Avenue"])
        // The quiet corridor has no server score: the fallback ranks it
        // below both scored/frequent ones, from its 2 buses an hour.
        let busiest = CorridorRules.busiestPerHour(ranked, windowHours: 2)
        XCTAssertEqual(busiest, 42)
        let quietScore = CorridorRules.score(ranked[2], windowHours: 2, busiestPerHour: busiest)
        XCTAssertEqual(quietScore ?? -1, 100 * sqrt(2.0 / 42.0), accuracy: 0.001)
    }

    func testColourRampRunsRedToGreen() {
        XCTAssertEqual(CorridorRules.colour(perHour: 0, busiestPerHour: 42), 0xFF6469)
        XCTAssertEqual(CorridorRules.colour(perHour: 42, busiestPerHour: 42), 0x4CCB7A)
        XCTAssertEqual(CorridorRules.colour(perHour: nil, busiestPerHour: 42), 0x8A8A8A)
        XCTAssertGreaterThan(CorridorRules.width(score: 100), CorridorRules.width(score: 0))
    }

    func testRacePairingNeedsNamedEnds() throws {
        let answer = try fixture()
        XCTAssertEqual(CorridorRules.raceIDs(answer.corridors[0], answer.corridors[1]),
                       [101, 102, 201, 202])
        // No stop ids: no race is offered rather than a guessed one.
        XCTAssertNil(CorridorRules.raceIDs(answer.corridors[0], answer.corridors[2]))
        let loop = Corridor(id: "loop", fromStopID: 7, toStopID: 7)
        XCTAssertNil(CorridorRules.raceIDs(loop, answer.corridors[0]))
    }

    func testDirectionFallsBackToStretchBearing() {
        // Due north stretch, no server direction at all.
        let north = Corridor(id: "n", fromLat: 32.0, fromLon: 34.8,
                             toLat: 32.01, toLon: 34.8)
        XCTAssertEqual(north.endpointBearing ?? -1, 0, accuracy: 0.001)
        XCTAssertNotNil(north.directionText)
        // Server words win over geometry.
        let labelled = Corridor(id: "l", fromLat: 32.0, fromLon: 34.8,
                                toLat: 32.01, toLon: 34.8,
                                directionLabel: "towards the station")
        XCTAssertEqual(labelled.directionText, "towards the station")
    }
}
