import SwiftUI
import ZiondataKit

/// Typeahead for stop names.
///
/// The server's `/api/stops?q=` is exact substring over Hebrew name, city
/// and stop code, first 25 in feed order: an English spelling
/// ("arlozorov"), a typo ("ארלוזורב") or a partial word in the wrong
/// order finds nothing, which read as "no autocomplete". There is no
/// endpoint that lists every stop, so the app cannot cache the whole
/// network (tens of thousands of stops) and filter locally. Instead it
/// asks the server a few widened questions (the typed text, its Hebrew
/// transliteration, a known city name, a truncated term for typos),
/// merges those candidates with the stops already on the phone (saved,
/// recent, nearby), and ranks them here: exact code first, then word
/// prefixes, substrings, transliteration skeletons and small typos.
/// Every field that picks a stop uses this, so trip planner and stop
/// search behave the same.
enum StopMatcher {
    static let suggestionLimit = 8

    /// Lowercase, accents folded, Hebrew final letters folded to their
    /// regular form, punctuation (including the geresh in ת.רק''ל and
    /// the slash in "street / cross street") turned into spaces.
    static func normalize(_ text: String) -> String {
        let folded = text.folding(options: [.diacriticInsensitive, .caseInsensitive], locale: nil)
        var out = ""
        for scalar in folded.unicodeScalars {
            switch scalar {
            case "ך": out.append("כ")
            case "ם": out.append("מ")
            case "ן": out.append("נ")
            case "ף": out.append("פ")
            case "ץ": out.append("צ")
            default:
                if CharacterSet.alphanumerics.contains(scalar) { out.unicodeScalars.append(scalar) }
                else { out.append(" ") }
            }
        }
        return out.split(separator: " ").joined(separator: " ")
    }

    /// Hebrew written in Latin letters, roughly as a rider would type it.
    /// Vowels are mostly unwritten in Hebrew names, so this is only ever
    /// compared through `skeleton`, never shown.
    static func latinized(_ text: String) -> String {
        let map: [Character: String] = [
            "א": "a", "ב": "b", "ג": "g", "ד": "d", "ה": "h", "ו": "o",
            "ז": "z", "ח": "h", "ט": "t", "י": "y", "כ": "k", "ך": "k",
            "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n", "ס": "s",
            "ע": "a", "פ": "p", "ף": "p", "צ": "tz", "ץ": "tz", "ק": "k",
            "ר": "r", "ש": "sh", "ת": "t",
        ]
        var out = ""
        for character in normalize(text) {
            if let latin = map[character] { out += latin } else { out.append(character) }
        }
        return out
    }

    /// Consonants only, with the letters Hebrew spelling leaves ambiguous
    /// folded together (ב is b or v, ו is the vowel o/u, פ is p or f,
    /// צ is tz or z, ש is sh or s, ח/ה both h). "arlozorov" and
    /// ארלוזורוב are both "rlzrb"; "tel aviv" and תל אביב are "tlbb".
    static func skeleton(_ text: String) -> String {
        var latin = latinized(text)
        latin = latin.replacingOccurrences(of: "sh", with: "s")
            .replacingOccurrences(of: "tz", with: "z")
            .replacingOccurrences(of: "ts", with: "z")
            .replacingOccurrences(of: "ch", with: "h")
            .replacingOccurrences(of: "kh", with: "h")
            .replacingOccurrences(of: "ph", with: "p")
        var out = ""
        for character in latin {
            switch character {
            case "a", "e", "i", "o", "u", "y", " ": continue
            case "v": out.append("b")
            case "f": out.append("p")
            case "j": out.append("g")
            default: out.append(character)
            }
        }
        return out
    }

    /// Best score for one typed term against one stop, 0 for no match.
    /// Every term of a multi-word query must match somewhere.
    static func termScore(_ term: String, stop: Stop) -> Int {
        let needle = normalize(term)
        guard !needle.isEmpty else { return 0 }
        var best = 0
        if let code = stop.codeText {
            if code == needle { best = max(best, 100) }
            else if needle.allSatisfy(\.isNumber), code.hasPrefix(needle) { best = max(best, 80) }
        }
        let fields = [stop.name, stop.cityName ?? ""]
        for field in fields where !field.isEmpty {
            let haystack = normalize(field)
            let words = haystack.split(separator: " ").map(String.init)
            if words.contains(where: { $0.hasPrefix(needle) }) { best = max(best, 70) }
            else if haystack.contains(needle) { best = max(best, 50) }
            let needleSkeleton = skeleton(needle)
            if needleSkeleton.count >= 2 {
                let wordSkeletons = words.map { skeleton($0) }
                if wordSkeletons.contains(where: { $0.hasPrefix(needleSkeleton) }) { best = max(best, 62) }
                else if skeleton(field).contains(needleSkeleton) { best = max(best, 45) }
            }
            // A typo or two in a word of the name/city, in either script.
            let allowed = needle.count >= 7 ? 2 : needle.count >= 4 ? 1 : 0
            if allowed > 0 {
                for word in words where abs(word.count - needle.count) <= allowed {
                    let distance = editDistance(needle, word, limit: allowed)
                    if distance <= allowed { best = max(best, 42 - distance * 6) }
                }
                if needleSkeleton.count >= 4 {
                    for word in words {
                        let wordSkeleton = skeleton(word)
                        guard abs(wordSkeleton.count - needleSkeleton.count) <= allowed else { continue }
                        let distance = editDistance(needleSkeleton, wordSkeleton, limit: allowed)
                        if distance <= allowed { best = max(best, 40 - distance * 6) }
                    }
                }
            }
        }
        return best
    }

    static func score(query: String, stop: Stop) -> Int? {
        let terms = normalize(query).split(separator: " ").map(String.init)
        guard !terms.isEmpty else { return nil }
        var total = 0
        for term in terms {
            let value = termScore(term, stop: stop)
            guard value > 0 else { return nil }
            total += value
        }
        if normalize(stop.name).hasPrefix(normalize(query)) { total += 15 }
        // A stop the rider is standing near wins ties, never beats a
        // clearly better name match.
        if let metres = stop.distanceM { total += max(0, 8 - metres / 100) }
        return total
    }

    /// Ranked, de-duplicated suggestions, best first, capped.
    static func rank(_ stops: [Stop], query: String, limit: Int = suggestionLimit) -> [Stop] {
        var seen = Set<Int>()
        var seenRows = Set<String>()
        let scored = stops.compactMap { stop -> (Stop, Int)? in
            // The feed carries twin records (same name, city and stop
            // number, different internal id); showing both is a duplicate
            // row the rider cannot tell apart.
            let row = "\(stop.name)|\(stop.cityName ?? "")|\(stop.codeText ?? "")"
            guard seen.insert(stop.id).inserted, seenRows.insert(row).inserted,
                  let value = score(query: query, stop: stop) else { return nil }
            return (stop, value)
        }
        return scored.sorted {
            if $0.1 != $1.1 { return $0.1 > $1.1 }
            if $0.0.name.count != $1.0.name.count { return $0.0.name.count < $1.0.name.count }
            return $0.0.name < $1.0.name
        }.prefix(limit).map(\.0)
    }

    /// Levenshtein distance, giving up past `limit`.
    static func editDistance(_ a: String, _ b: String, limit: Int) -> Int {
        let a = Array(a), b = Array(b)
        if abs(a.count - b.count) > limit { return limit + 1 }
        var previous = Array(0...b.count)
        for i in 1...max(a.count, 1) where !a.isEmpty {
            var current = [i] + Array(repeating: 0, count: b.count)
            var rowBest = current[0]
            for j in 1...max(b.count, 1) where !b.isEmpty {
                current[j] = min(previous[j] + 1, current[j - 1] + 1,
                                 previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1))
                rowBest = min(rowBest, current[j])
            }
            if rowBest > limit { return limit + 1 }
            previous = current
        }
        return previous[b.count]
    }
}

/// Turning what was typed into the questions worth asking the server,
/// whose search is exact substring over Hebrew names.
enum StopQueryExpansion {
    /// Cities riders type in English whose Hebrew spelling a letter-by-
    /// letter transliteration would miss. Values are the feed's city
    /// names, so the substring search can find them.
    static let cities: [(english: String, hebrew: String)] = [
        ("tel aviv", "תל אביב"), ("jerusalem", "ירושלים"), ("haifa", "חיפה"),
        ("beer sheva", "באר שבע"), ("beersheba", "באר שבע"), ("netanya", "נתניה"),
        ("ashdod", "אשדוד"), ("ashkelon", "אשקלון"), ("rishon lezion", "ראשון לציון"),
        ("petah tikva", "פתח תקווה"), ("holon", "חולון"), ("bat yam", "בת ים"),
        ("ramat gan", "רמת גן"), ("bnei brak", "בני ברק"), ("herzliya", "הרצליה"),
        ("kfar saba", "כפר סבא"), ("raanana", "רעננה"), ("rehovot", "רחובות"),
        ("lod", "לוד"), ("ramla", "רמלה"), ("nazareth", "נצרת"), ("acre", "עכו"),
        ("akko", "עכו"), ("eilat", "אילת"), ("tiberias", "טבריה"), ("safed", "צפת"),
        ("nahariya", "נהריה"), ("hadera", "חדרה"), ("modiin", "מודיעין"),
        ("beit shemesh", "בית שמש"), ("givatayim", "גבעתיים"), ("kiryat gat", "קרית גת"),
        ("afula", "עפולה"), ("dimona", "דימונה"), ("arad", "ערד"), ("sderot", "שדרות"),
        ("karmiel", "כרמיאל"), ("yokneam", "יקנעם"), ("caesarea", "קיסריה"),
        ("jaffa", "יפו"), ("yafo", "יפו"),
    ]

    /// Approximate Hebrew spelling of a Latin-typed name, the way the
    /// feed usually writes it: "arlozorov" -> ארלוזורוב, "tel aviv" ->
    /// תל אביב. Ambiguous letters also produce one alternate spelling
    /// (z as צ, h as ה, s as ש, k as ק, t as ט): "herzl" needs הרצל.
    static func hebrewSpellings(of query: String) -> [String] {
        let text = StopMatcher.normalize(query)
        guard text.contains(where: { $0.isLetter && $0.isASCII }) else { return [] }
        func spell(alternate: Bool) -> String {
            var out = ""
            var index = text.startIndex
            var atWordStart = true
            while index < text.endIndex {
                let rest = text[index...]
                let pair = String(rest.prefix(2))
                let digraphs: [String: String] = [
                    "sh": "ש", "ch": alternate ? "צ" : "ח", "tz": "צ", "ts": "צ",
                    "kh": "ח", "ph": "פ", "th": "ת", "zh": "ז",
                ]
                if let hebrew = digraphs[pair] {
                    out += hebrew
                    index = text.index(index, offsetBy: 2)
                    atWordStart = false
                    continue
                }
                let character = text[index]
                let next = text.index(after: index)
                let atWordEnd = next == text.endIndex || text[next] == " "
                switch character {
                case " ": out.append(" "); atWordStart = true
                case "a": out += atWordStart ? "א" : (atWordEnd ? "ה" : "")
                case "e": if atWordStart { out += "א" }
                case "i": out += "י"
                case "o", "u": out += "ו"
                case "y": out += "י"
                case "b": out += "ב"
                case "v": out += atWordEnd || atWordStart ? "ב" : "ו"
                case "g": out += "ג"
                case "d": out += "ד"
                case "h": out += alternate ? "ה" : "ח"
                case "z": out += alternate ? "צ" : "ז"
                case "t": out += alternate ? "ט" : "ת"
                case "k", "q": out += alternate ? "ק" : "כ"
                case "l": out += "ל"
                case "m": out += atWordEnd ? "ם" : "מ"
                case "n": out += atWordEnd ? "ן" : "נ"
                case "s": out += alternate ? "ש" : "ס"
                case "p": out += atWordEnd ? "ף" : "פ"
                case "f": out += atWordEnd ? "ף" : "פ"
                case "r": out += "ר"
                case "j": out += "ג"
                case "c": out += "כ"
                case "w": out += "ו"
                case "x": out += "קס"
                default: out.append(character)
                }
                if character != " " { atWordStart = false }
                index = next
            }
            return out.split(separator: " ").joined(separator: " ")
        }
        var spellings: [String] = []
        for candidate in [spell(alternate: false), spell(alternate: true)] where candidate.count >= 2 {
            if !spellings.contains(candidate) { spellings.append(candidate) }
        }
        return spellings
    }

    /// First questions: the typed text itself, a known city, and the
    /// Hebrew spellings of a Latin query.
    static func primaryQueries(for query: String) -> [String] {
        let trimmed = query.trimmingCharacters(in: .whitespaces)
        var queries = [trimmed]
        let normalized = StopMatcher.normalize(trimmed)
        for city in cities where city.english == normalized || city.english.hasPrefix(normalized + " ") {
            queries.append(city.hebrew)
        }
        // One Hebrew spelling up front; the alternate is a fallback, so
        // a keystroke pause does not fan out more than it must against
        // a single-worker server the rest of the app is also using.
        queries += Array(hebrewSpellings(of: trimmed).prefix(1))
        return deduped(queries)
    }

    /// Wider questions, asked only when the first ones found little:
    /// each word on its own (one word may be mistyped) and the longest
    /// word with its last letter or two dropped (a typo at the end,
    /// ארלוזורב, still reaches ארלוזורוב through ארלוזור).
    static func fallbackQueries(for query: String) -> [String] {
        var queries = hebrewSpellings(of: query)
        let bases = primaryQueries(for: query)
        for base in bases {
            let terms = base.split(separator: " ").map(String.init)
            if terms.count > 1 { queries += terms.filter { $0.count >= 3 } }
            if let longest = terms.max(by: { $0.count < $1.count }) {
                if longest.count >= 5 { queries.append(String(longest.dropLast())) }
                if longest.count >= 7 { queries.append(String(longest.dropLast(2))) }
            }
        }
        return deduped(queries).filter { !bases.contains($0) }
    }

    private static func deduped(_ queries: [String]) -> [String] {
        var seen = Set<String>()
        return queries.filter { $0.count >= 2 && seen.insert($0).inserted }
    }
}

/// Recently picked stops/lines, most recent first, kept on the phone.
enum Recents {
    static let limit = 8

    static func merged<Element: Identifiable>(_ existing: [Element], adding element: Element) -> [Element] {
        Array(([element] + existing.filter { $0.id != element.id }).prefix(limit))
    }
}

/// Fetches and ranks suggestions for one search field. Stale answers
/// for text the rider has already typed past are dropped.
@MainActor @Observable
final class StopSearchModel {
    private(set) var suggestions: [Stop] = []
    private(set) var isLoading = false
    private(set) var error: String?
    /// The query `suggestions` answer; empty until the first search.
    private(set) var answeredQuery = ""
    /// The server returned a full page, so more stops may match than shown.
    private(set) var mayHaveMore = false
    @ObservationIgnored private var generation = 0

    func clear() {
        generation += 1
        suggestions = []
        isLoading = false
        error = nil
        answeredQuery = ""
        mayHaveMore = false
    }

    /// Local stops answer instantly; server candidates join them after a
    /// short pause in typing. `fetch` asks `/api/stops` one question.
    func search(query: String, localPool: [Stop],
                fetch: @escaping @Sendable (String) async throws -> [Stop]) async {
        generation += 1
        let mine = generation
        let trimmed = query.trimmingCharacters(in: .whitespaces)
        guard trimmed.count >= 2 else {
            suggestions = trimmed.isEmpty ? [] : StopMatcher.rank(localPool, query: trimmed)
            answeredQuery = trimmed
            isLoading = false
            error = nil
            mayHaveMore = false
            return
        }
        // What is already on the phone shows at once, while typing.
        suggestions = StopMatcher.rank(localPool, query: trimmed)
        answeredQuery = trimmed
        error = nil
        isLoading = true
        try? await Task.sleep(for: .milliseconds(250))
        guard mine == generation, !Task.isCancelled else { return }

        var candidates = localPool
        var failure: String?
        var fullPage = false
        func ask(_ questions: [String]) async {
            await withTaskGroup(of: Result<[Stop], Error>.self) { group in
                for question in questions {
                    group.addTask {
                        do { return .success(try await fetch(question)) }
                        catch { return .failure(error) }
                    }
                }
                for await result in group {
                    switch result {
                    case .success(let stops):
                        candidates += stops
                        if stops.count >= 25 { fullPage = true }
                        // Show each answer as it lands; one slow question
                        // must not hold back suggestions already found.
                        if mine == generation {
                            suggestions = StopMatcher.rank(candidates, query: trimmed)
                        }
                    case .failure(let problem):
                        if !(problem is CancellationError) { failure = problem.localizedDescription }
                    }
                }
            }
        }
        await ask(StopQueryExpansion.primaryQueries(for: trimmed))
        guard mine == generation, !Task.isCancelled else { return }
        suggestions = StopMatcher.rank(candidates, query: trimmed)
        // Wider questions only when almost nothing matched and the
        // server answered: after a timeout they just add to the queue.
        if suggestions.count < 3 && failure == nil {
            let wider = StopQueryExpansion.fallbackQueries(for: trimmed)
            if !wider.isEmpty {
                await ask(Array(wider.prefix(4)))
                guard mine == generation, !Task.isCancelled else { return }
                suggestions = StopMatcher.rank(candidates, query: trimmed)
            }
        }
        // Only call it an error when nothing at all could be shown;
        // local suggestions with a dead server are still useful.
        error = suggestions.isEmpty ? failure : nil
        mayHaveMore = fullPage
        isLoading = false
    }
}

/// The shared stop typeahead: field, suggestions as you type, recent
/// and saved stops and (when location is already allowed) nearby stops
/// before typing. Used by the trip planner's From/To picker and the
/// Stops tab, so both complete the same way.
struct StopSearchList: View {
    @Environment(Buses.self) private var buses
    /// VoiceOver hint for a suggestion row, e.g. "Choose this stop".
    let pickHint: String
    var showNearLink = false
    let pick: (Stop) -> Void

    @State private var query = Launch.value("q") ?? ""
    @State private var model = StopSearchModel()
    @State private var location = LocationProvider()
    @State private var nearby = Resource<Stops>()
    @FocusState private var fieldFocused: Bool

    private var trimmed: String { query.trimmingCharacters(in: .whitespaces) }
    private var typing: Bool { !trimmed.isEmpty }

    private var localPool: [Stop] {
        buses.recentStops.items + buses.savedStops.items + (nearby.value?.stops ?? [])
    }

    var body: some View {
        VStack(spacing: 0) {
            searchField
            List {
                if typing { suggestionSections } else { idleSections }
            }
            .ziondataList()
            .scrollDismissesKeyboard(.interactively)
        }
        .toolbar {
            ToolbarItemGroup(placement: .keyboard) {
                Spacer()
                Button(tr("Done", "סיום")) { fieldFocused = false }
            }
        }
        .task(id: query) {
            let api = buses.api
            await model.search(query: query, localPool: localPool) { question in
                let loaded: Loaded<Stops> = try await api.get("api/stops", query: ["q": question], timeout: 30)
                return loaded.value.stops
            }
        }
        .onAppear {
            // Nearby suggestions only when permission is already granted;
            // typing in a search field must never trigger the prompt.
            if location.isAllowed { location.request() }
        }
        .onChange(of: location.location?.timestamp) { _, _ in
            guard let here = location.location else { return }
            Task {
                await nearby.load {
                    try await buses.api.get("api/nearby", query: [
                        "lat": String(format: "%.4f", here.coordinate.latitude),
                        "lon": String(format: "%.4f", here.coordinate.longitude),
                        "limit": "8",
                    ])
                }
            }
        }
    }

    private var searchField: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(Theme.ink2)
                .accessibilityHidden(true)
            TextField(tr("Stop name, city or number", "שם תחנה, עיר או מספר"), text: $query)
                .focused($fieldFocused)
                // Place names: capitalise words, let iOS autocorrect
                // offer its guesses, but never force a keyboard or
                // fight Hebrew typing.
                .textInputAutocapitalization(.words)
                .autocorrectionDisabled(false)
                .keyboardType(.default)
                .submitLabel(.search)
                .onSubmit { fieldFocused = false }
                .accessibilityLabel(tr("Search stops by name, city or number",
                                       "חיפוש תחנות לפי שם, עיר או מספר"))
                .accessibilityHint(tr("Suggestions appear as you type, in English or Hebrew",
                                      "הצעות מופיעות תוך כדי הקלדה, בעברית או באנגלית"))
            if typing {
                Button {
                    query = ""
                    fieldFocused = true
                } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.ink2)
                }
                .accessibilityLabel(tr("Clear search", "ניקוי החיפוש"))
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .padding(.horizontal)
        .padding(.vertical, 8)
    }

    @ViewBuilder private var suggestionSections: some View {
        Section {
            ForEach(model.suggestions) { stop in
                Button { choose(stop) } label: { StopRow(stop: stop, query: trimmed) }
                    .accessibilityHint(pickHint)
            }
            if model.isLoading {
                HStack { ProgressView(); Text(tr("Searching…", "מחפש…")).foregroundStyle(Theme.ink2) }
            } else if model.suggestions.isEmpty, model.answeredQuery == trimmed {
                if let error = model.error {
                    Text(error).foregroundStyle(Theme.amber)
                } else if trimmed.count < 2 {
                    Text(tr("Keep typing — suggestions start at two letters.",
                            "המשיכו להקליד — ההצעות מתחילות משתי אותיות."))
                        .foregroundStyle(Theme.ink2)
                } else {
                    Text(tr("No stop matches “\(trimmed)”. Try a street, a city or a stop number.",
                            "אין תחנה שמתאימה ל״\(trimmed)״. נסו רחוב, עיר או מספר תחנה."))
                        .foregroundStyle(Theme.ink2)
                }
            }
        } header: {
            Text(tr("Suggestions", "הצעות"))
        } footer: {
            if model.mayHaveMore && !model.suggestions.isEmpty {
                Text(tr("Showing the best matches. Add a street or stop number to narrow it down.",
                        "מוצגות ההתאמות הטובות ביותר. הוסיפו רחוב או מספר תחנה לצמצום."))
            }
        }
    }

    @ViewBuilder private var idleSections: some View {
        // Nearby first: what is around the rider is the likeliest tap,
        // and it needs no account or saved state.
        if let stops = nearby.value?.stops, !stops.isEmpty {
            Section {
                ForEach(stops) { stop in
                    Button { choose(stop) } label: { StopRow(stop: stop) }
                        .accessibilityHint(pickHint)
                }
            } header: {
                Text(tr("Near you", "לידכם"))
            } footer: {
                Text(tr("Closest stops first, from the device's location. Your position is used only for this list and is not saved.",
                        "התחנות הקרובות ביותר קודם, לפי מיקום המכשיר. המיקום משמש רק לרשימה הזאת ולא נשמר."))
            }
        }
        Section {
            if buses.savedStops.items.isEmpty {
                Text(tr("Search for a stop by name, city or number, then tap the star on its board.",
                        "חפשו תחנה לפי שם, עיר או מספר, ולחצו על הכוכב בלוח התחנה."))
                    .foregroundStyle(Theme.ink2)
            }
            ForEach(buses.savedStops.items) { stop in
                Button { choose(stop) } label: { StopRow(stop: stop) }
                    .accessibilityHint(pickHint)
            }
        } header: {
            Text(tr("Saved stops", "תחנות שמורות"))
        } footer: {
            Text(tr("Saved on this device only — no account needed.",
                    "נשמרות במכשיר הזה בלבד — בלי חשבון."))
        }
        if !buses.recentStops.items.isEmpty {
            Section {
                ForEach(buses.recentStops.items) { stop in
                    Button { choose(stop) } label: { StopRow(stop: stop) }
                        .accessibilityHint(pickHint)
                }
            } header: {
                HStack {
                    Text(tr("Recent stops", "תחנות אחרונות"))
                    Spacer()
                    Button(tr("Clear", "ניקוי")) { buses.recentStops.replaceAll([]) }
                        .font(.caption)
                        .accessibilityLabel(tr("Clear recent stops", "ניקוי התחנות האחרונות"))
                }
            }
        }
        if showNearLink {
            Section {
                NavigationLink(tr("Stops near me", "תחנות לידי")) { NearScreen(pick: pick) }
            }
        }
    }

    private func choose(_ stop: Stop) {
        buses.recordRecent(stop)
        fieldFocused = false
        pick(stop)
    }
}
