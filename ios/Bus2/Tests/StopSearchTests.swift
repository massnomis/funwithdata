import XCTest
@testable import Bus2

/// Typeahead matching: the cases that used to find nothing because the
/// server only does exact substring over Hebrew names.
final class StopSearchTests: XCTestCase {
    private func stop(_ id: Int, _ name: String, city: String? = nil, code: String? = nil,
                      distanceM: Int? = nil) -> Stop {
        Stop(id: id, code: code, name: name, city: city, address: nil, street: nil,
             lat: nil, lon: nil, distanceM: distanceM, walk: nil)
    }

    private var pool: [Stop] {
        [
            stop(1, "אבן גבירול/ארלוזורוב", city: "תל אביב יפו", code: "20700"),
            stop(2, "ארלוזורוב/בן יהודה", city: "הרצליה", code: "3206"),
            stop(3, "ת. רכבת תל אביב - סבידור", city: "תל אביב יפו", code: "27997"),
            stop(4, "הרצל/אחד העם", city: "תל אביב יפו", code: "20501"),
            stop(5, "יפו/המלך ג'ורג'", city: "ירושלים", code: "6101"),
            stop(6, "תחנה מרכזית", city: "חיפה", code: "41001"),
        ]
    }

    func testHebrewPrefixAndPartial() {
        XCTAssertEqual(StopMatcher.rank(pool, query: "ארלוזו").map(\.id).sorted(), [1, 2])
        XCTAssertEqual(StopMatcher.rank(pool, query: "ארלוזורוב בן").first?.id, 2)
        // Word order does not matter.
        XCTAssertEqual(StopMatcher.rank(pool, query: "בן ארלוזורוב").first?.id, 2)
    }

    func testEnglishFindsHebrewNames() {
        let arlozorov = StopMatcher.rank(pool, query: "arlozorov")
        XCTAssertEqual(Set(arlozorov.map(\.id)), [1, 2])
        XCTAssertEqual(StopMatcher.rank(pool, query: "Arloz").map(\.id).sorted(), [1, 2])
        XCTAssertTrue(StopMatcher.rank(pool, query: "tel aviv").map(\.id).contains(3))
        XCTAssertTrue(StopMatcher.rank(pool, query: "haifa").map(\.id).contains(6))
        XCTAssertTrue(StopMatcher.rank(pool, query: "herzl").map(\.id).contains(4))
    }

    func testTyposStillMatch() {
        // Missing final letter, swapped letters, English typo.
        XCTAssertTrue(StopMatcher.rank(pool, query: "ארלוזורב").map(\.id).contains(1))
        XCTAssertTrue(StopMatcher.rank(pool, query: "ארלזורוב").map(\.id).contains(1))
        XCTAssertTrue(StopMatcher.rank(pool, query: "arlozorv").map(\.id).contains(1))
        XCTAssertTrue(StopMatcher.rank(pool, query: "באר שבע").isEmpty)  // not in pool, no invention
    }

    func testFinalLettersAndGereshFold() {
        // ם typed as מ, and the geresh in ג'ורג' ignored either way.
        XCTAssertTrue(StopMatcher.rank(pool, query: "תחנה מרכזית").map(\.id).contains(6))
        XCTAssertTrue(StopMatcher.rank(pool, query: "גורג").map(\.id).contains(5))
        XCTAssertEqual(StopMatcher.normalize("ת.רק''ל ארלוזורוב"), "ת רק ל ארלוזורוב")
    }

    func testStopCodeExactBeatsName() {
        XCTAssertEqual(StopMatcher.rank(pool, query: "20700").first?.id, 1)
        XCTAssertEqual(StopMatcher.rank(pool, query: "207").first?.id, 1)
    }

    func testNoMatchIsEmptyAndCapHolds() {
        XCTAssertTrue(StopMatcher.rank(pool, query: "zzzzzz").isEmpty)
        XCTAssertTrue(StopMatcher.rank(pool, query: "   ").isEmpty)
        let many = (0..<30).map { stop(100 + $0, "ארלוזורוב/\($0)", city: "תל אביב יפו") }
        XCTAssertEqual(StopMatcher.rank(many, query: "ארלוזורוב").count, StopMatcher.suggestionLimit)
        // Duplicates from several server questions collapse to one row.
        XCTAssertEqual(StopMatcher.rank(pool + pool, query: "ארלוזורוב").count, 2)
        // Twin feed records (same name/city/number, other id) too.
        let twin = stop(99, "ארלוזורוב/בן יהודה", city: "הרצליה", code: "3206")
        XCTAssertEqual(StopMatcher.rank(pool + [twin], query: "ארלוזורוב").count, 2)
    }

    func testNearbyWinsTiesOnly() {
        let near = stop(7, "ארלוזורוב/הקרוב", city: "תל אביב יפו", distanceM: 50)
        let far = stop(8, "ארלוזורוב/הרחוק", city: "תל אביב יפו", distanceM: 700)
        XCTAssertEqual(StopMatcher.rank([far, near], query: "ארלוזורוב").first?.id, 7)
        // A code match still beats a nearby name match.
        XCTAssertEqual(StopMatcher.rank([near] + pool, query: "20700").first?.id, 1)
    }

    func testSkeletonFoldsAmbiguousLetters() {
        XCTAssertEqual(StopMatcher.skeleton("tel aviv"), StopMatcher.skeleton("תל אביב"))
        XCTAssertTrue(StopMatcher.skeleton("ארלוזורוב").hasPrefix(StopMatcher.skeleton("arlozorov")))
        XCTAssertEqual(StopMatcher.skeleton("haifa"), "hp")
    }

    func testServerQuestionsWidenTheSearch() {
        // English becomes a Hebrew question the substring server can answer.
        XCTAssertTrue(StopQueryExpansion.primaryQueries(for: "arlozorov").contains("ארלוזורוב"))
        XCTAssertTrue(StopQueryExpansion.primaryQueries(for: "tel aviv").contains("תל אביב"))
        XCTAssertTrue(StopQueryExpansion.primaryQueries(for: "jerusalem").contains("ירושלים"))
        XCTAssertTrue(StopQueryExpansion.fallbackQueries(for: "herzl").contains("הרצל"))
        // Hebrew stays itself first; typos get truncated fallbacks.
        XCTAssertEqual(StopQueryExpansion.primaryQueries(for: "ארלוזורוב").first, "ארלוזורוב")
        XCTAssertTrue(StopQueryExpansion.fallbackQueries(for: "ארלוזורב").contains("ארלוזור"))
        XCTAssertTrue(StopQueryExpansion.fallbackQueries(for: "ארלוזורוב בן יהודה").contains("ארלוזורוב"))
    }

    func testRecentsAreMostRecentFirstAndCapped() {
        var recents: [Stop] = []
        for id in 1...10 { recents = Recents.merged(recents, adding: stop(id, "S\(id)")) }
        XCTAssertEqual(recents.map(\.id), Array((3...10).reversed()))
        recents = Recents.merged(recents, adding: stop(5, "S5 again"))
        XCTAssertEqual(recents.first?.id, 5)
        XCTAssertEqual(recents.filter { $0.id == 5 }.count, 1)
    }

    @MainActor
    func testModelRanksMergedCandidatesAndDropsStale() async {
        let model = StopSearchModel()
        let candidates = pool
        await model.search(query: "arlozorov", localPool: []) { _ in candidates }
        XCTAssertEqual(Set(model.suggestions.map(\.id)), [1, 2])
        XCTAssertFalse(model.isLoading)
        XCTAssertNil(model.error)
        // Nothing found anywhere: honest empty, not a spinner forever.
        await model.search(query: "zzzzzz", localPool: []) { _ in [] }
        XCTAssertTrue(model.suggestions.isEmpty)
        XCTAssertEqual(model.answeredQuery, "zzzzzz")
        // Server down but a local stop matches: show it, no error.
        await model.search(query: "ארלוזורוב", localPool: pool) { _ in
            throw APIErrorForTest()
        }
        XCTAssertFalse(model.suggestions.isEmpty)
        XCTAssertNil(model.error)
    }
}

private struct APIErrorForTest: LocalizedError {
    var errorDescription: String? { "offline" }
}
