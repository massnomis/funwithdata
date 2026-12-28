import XCTest
@testable import ZiondataKit

private struct Answer: Decodable, Sendable { let lateMin: Int }

private final class StubTransport: HTTPTransport, @unchecked Sendable {
    var body = Data()
    var status = 200
    var fail = false
    var lastCachePolicy: URLRequest.CachePolicy?

    func data(for request: URLRequest) async throws -> (Data, URLResponse) {
        lastCachePolicy = request.cachePolicy
        if fail { throw URLError(.notConnectedToInternet) }
        return (body, HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: nil, headerFields: nil)!)
    }
}

final class KitTests: XCTestCase {
    private func client(_ stub: StubTransport) -> APIClient {
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        return APIClient(baseURL: URL(string: "https://example.test")!, transport: stub, cacheDirectory: cache)
    }

    func testServesTheLastGoodAnswerWhenOffline() async throws {
        let stub = StubTransport()
        stub.body = Data(#"{"late_min": 7}"#.utf8)
        let api = client(stub)
        let fresh: Loaded<Answer> = try await api.get("/api/x")
        XCTAssertFalse(fresh.fromCache)
        stub.fail = true
        let cached: Loaded<Answer> = try await api.get("/api/x")
        XCTAssertTrue(cached.fromCache)
        XCTAssertEqual(cached.value.lateMin, 7)
        XCTAssertNotNil(cached.error)
    }

    func testReportsTheServerMessageWithoutACache() async {
        let stub = StubTransport()
        stub.status = 404
        stub.body = Data(#"{"detail": "Not saved yet"}"#.utf8)
        do {
            let _: Loaded<Answer> = try await client(stub).get("/api/x")
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error.localizedDescription, "Not saved yet")
        }
    }

    func testABadAnswerDoesNotReplaceTheCache() async throws {
        let stub = StubTransport()
        stub.body = Data(#"{"late_min": 3}"#.utf8)
        let api = client(stub)
        let _: Loaded<Answer> = try await api.get("/api/x")
        stub.body = Data("<html>".utf8)
        let again: Loaded<Answer> = try await api.get("/api/x")
        XCTAssertTrue(again.fromCache)
        XCTAssertEqual(again.value.lateMin, 3)
    }

    func testDatesWithAndWithoutSeconds() {
        let a = Format.date("2026-12-23T14:18+00:00")
        let b = Format.date("2026-12-23T16:18:00+02:00")
        XCTAssertNotNil(a)
        XCTAssertEqual(a, b)
        XCTAssertNotNil(Format.date("2026-12-23T14:18:00.123456+00:00"))
        XCTAssertEqual(Format.clock(a), "16:18")
        // Fast-path shapes the servers also send, and rejects.
        XCTAssertEqual(Format.date("2026-12-23T14:18:00Z"), a)
        XCTAssertEqual(Format.date("2026-12-23T11:18:00-03:00"), a)
        XCTAssertEqual(Format.date("2026-12-23T16:18:00+0200"), a)
        XCTAssertNil(Format.date("2026-13-23T14:18:00Z"))
        XCTAssertNil(Format.date("not a date"))
        XCTAssertNil(Format.date(nil))
    }

    func testWorldSnapshotRowsAndThinning() throws {
        let json = #"{"fetched_at": null, "fields": ["hex","flight","lat","lon","alt_baro","gs","track","country"], "aircraft": [["abc","LY1 ",32.0,34.8,1000,200,90,"Israel"], ["def",null,null,1,null,null,null,""]]}"#
        let planes = try APIClient.decoder().decode(WorldSnapshot.self, from: Data(json.utf8)).planes()
        XCTAssertEqual(planes.map(\.flight), ["LY1"])
        XCTAssertEqual(WorldSnapshot.thin(planes, to: .israel).count, 1)
        XCTAssertEqual(WorldSnapshot.thin(planes, to: MapArea(lat: 0, lon: 0, latSpan: 1, lonSpan: 1)).count, 0)
    }

    func testRequestsIgnoreTheURLCache() async throws {
        let stub = StubTransport()
        stub.body = Data(#"{"late_min": 1}"#.utf8)
        let _: Loaded<Answer> = try await client(stub).get("/api/x")
        XCTAssertEqual(stub.lastCachePolicy, .reloadIgnoringLocalCacheData)
    }

    func testAsOfAgeLevels() {
        XCTAssertEqual(AsOfBar.ageLevel(ageSeconds: 90), .fresh)
        XCTAssertEqual(AsOfBar.ageLevel(ageSeconds: 91), .ageing)
        XCTAssertEqual(AsOfBar.ageLevel(ageSeconds: 300), .ageing)
        XCTAssertEqual(AsOfBar.ageLevel(ageSeconds: 301), .stale)
        XCTAssertTrue(AsOfBar.ageText(ageSeconds: 42).contains("42"))
        XCTAssertTrue(AsOfBar.ageText(ageSeconds: 145).contains("2"))
        XCTAssertEqual(AsOfBar.tickInterval(ageSeconds: 10), 1)
        XCTAssertEqual(AsOfBar.tickInterval(ageSeconds: 120), 5)
        XCTAssertEqual(AsOfBar.tickInterval(ageSeconds: 900), 15)
    }

    func testFittingArea() {
        let area = MapArea.fitting([.init(latitude: 31, longitude: 34), .init(latitude: 33, longitude: 36)], padding: 1)
        XCTAssertEqual(area, MapArea(lat: 32, lon: 35, latSpan: 2, lonSpan: 2))
        XCTAssertNil(MapArea.fitting([]))
    }
}
