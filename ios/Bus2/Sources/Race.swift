import SwiftUI
import ZiondataKit

/// The answer of bus2's `api/race`: two trips judged by who arrives first.
struct RaceResult: Decodable, Sendable {
    /// The server sends 1, 2, "tie" or null.
    enum Winner: Decodable, Sendable, Equatable {
        case racer(Int)
        case tie

        init(from decoder: Decoder) throws {
            let box = try decoder.singleValueContainer()
            if let number = try? box.decode(Int.self) {
                self = .racer(number)
            } else if try box.decode(String.self) == "tie" {
                self = .tie
            } else {
                throw DecodingError.dataCorruptedError(in: box, debugDescription: "Unknown race winner")
            }
        }
    }

    struct Place: Decodable, Sendable {
        let id: Int
        let name: String?
        let city: String?
    }

    struct Option: Decodable, Sendable {
        let kind: String
        let depart: String
        let arrive: String
        let minutes: Int
        let waitMinutes: Int
        let journeyMinutes: Int
        let changes: Int
        let changeStop: String?
        let lines: [String]
        let legs: [TripPlan.Leg]
        var geometry: String? = nil
    }

    struct Racer: Decodable, Sendable {
        let racer: Int
        let fromStop: Place?
        let toStop: Place?
        let option: Option?
    }

    let basis: String
    let winner: Winner?
    let reason: String
    let marginMinutes: Int?
    let racers: [Racer]
    /// Additive server fields; optional so older answers still decode.
    var closeCall: Bool? = nil
    var generatedAt: String? = nil
    /// Declared route geometry for the legs ("gtfs_shape", …), if sent.
    var geometry: String? = nil
    var geometryLabel: String? = nil

    /// The headline, in the rider's language.
    var banner: String {
        switch winner {
        case .tie:
            return tr("It's a tie: both arrive at the same time", "תיקו: שניהם מגיעים באותה שעה")
        case .racer(let number):
            if reason == "only_option" {
                return tr("Racer \(number) wins: the only one with a ride",
                          "מתחרה \(number) מנצח: רק לו יש נסיעה")
            }
            let margin = marginMinutes ?? 0
            // Under half a minute rounds to 0, which would read as a tie.
            if margin == 0 {
                return tr("Racer \(number) wins by less than a minute",
                          "מתחרה \(number) מנצח בפחות מדקה")
            }
            return tr("Racer \(number) wins by \(margin) min", "מתחרה \(number) מנצח ב־\(margin) דק׳")
        case nil:
            return tr("No winner: neither has a ride in the next hours",
                      "אין מנצח: לאף אחד אין נסיעה בשעות הקרובות")
        }
    }
}

/// Race two trips (A to B against C to D). Pushed from the trip planner,
/// so it has no NavigationStack of its own.
///
/// Live layer (RaceLive.swift): re-checks `api/race` every minute while
/// shown, ticking scheduled countdowns, a handicap for racer 2,
/// confidence from the margin, rematch shapes, a shareable web link,
/// and optional local notifications. The basis stays scheduled: the
/// server legs carry no vehicle, so no live delay is invented.
struct RaceScreen: View {
    @Environment(Buses.self) private var buses
    /// Stop ids from a shared link / tapped notification, if any.
    var initialIDs: [Int]? = nil
    /// Prefilled slots (from 1, to 1, from 2, to 2), e.g. "Race this
    /// trip" from the planner fills racer 1 and leaves racer 2 to pick.
    var initialStops: [Stop?]? = nil
    /// From 1, to 1, from 2, to 2.
    @State private var stops: [Stop?] = [nil, nil, nil, nil]
    @State private var picking: Slot?
    @State private var race = Resource<RaceResult>()
    @State private var handicap = 0
    @State private var watching = false
    @State private var focusRacer: Int?
    @State private var notifyNote: String?
    @State private var lastStanding: RaceStanding?
    @State private var now = Date()
    @State private var started = false

    struct Slot: Identifiable {
        let id: Int
    }

    /// The query for `api/race`, or nil until both racers have two different stops.
    nonisolated static func query(_ ids: [Int?]) -> [String: String]? {
        let chosen = ids.compactMap { $0 }
        guard chosen.count == 4, chosen[0] != chosen[1], chosen[2] != chosen[3] else { return nil }
        return ["from1": "\(chosen[0])", "to1": "\(chosen[1])", "from2": "\(chosen[2])", "to2": "\(chosen[3])"]
    }

    private var ids: [Int]? {
        let chosen = stops.compactMap { $0?.id }
        return RaceLink.valid(chosen) ? chosen : nil
    }
    private var query: [String: String]? { Self.query(stops.map { $0?.id }) }
    private var standing: RaceStanding? {
        race.value.map { RaceStanding.of($0, handicapMinutes: handicap) }
    }

    var body: some View {
        List {
            racerSection(1)
            racerSection(2)
            Section {
                Button {
                    Task { await load() }
                } label: {
                    Label(tr("Race", "התחילו מרוץ"), systemImage: "flag.checkered")
                }
                .disabled(query == nil || race.isLoading)
                if race.isLoading { ProgressView() }
                if let error = race.error { Text(error).foregroundStyle(Theme.amber) }
            } footer: {
                Text(tr("Scheduled timetable times, re-checked every minute. Live delays are not included: the race has no vehicle to track yet.",
                        "זמני לוח זמנים, נבדקים מחדש כל דקה. עיכובים בזמן אמת אינם כלולים: למרוץ עדיין אין רכב לעקוב אחריו."))
            }
            if let result = race.value, let standing {
                resultSections(result, standing)
            }
        }
        .ziondataList()
        .safeAreaInset(edge: .bottom) { AsOfBar(asOf: race.asOf, cached: race.isCached) }
        .navigationTitle(tr("Race", "מרוץ"))
        .sheet(item: $picking) { slot in
            StopPicker(title: title(slot.id)) { stop in
                buses.recordRecent(stop)
                stops[slot.id] = stop
                race.clear()  // old results belong to the old stops
                lastStanding = nil
                picking = nil
            }
        }
        .task {
            guard !started else { return }
            started = true
            if let initialIDs, RaceLink.valid(initialIDs) {
                apply(ids: initialIDs)
                await load()
            } else if let initialStops, initialStops.count == 4 {
                stops = initialStops
            }
        }
        .task(id: "\(ids?.map(String.init).joined(separator: ",") ?? "")-\(race.value != nil)") {
            // Live re-check while the race is on screen. The server
            // caches trips, so a minute cadence is one cheap answer.
            guard ids != nil, race.value != nil else { return }
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(60))
                if Task.isCancelled { return }
                await load()
            }
        }
        .onChange(of: handicap) { _, _ in
            // A handicap change is the user's doing, not a lead change.
            lastStanding = standing
        }
        .task {
            while !Task.isCancelled {
                now = Date()
                try? await Task.sleep(for: .seconds(15))
            }
        }
    }

    @ViewBuilder
    private func resultSections(_ result: RaceResult, _ standing: RaceStanding) -> some View {
        Section {
            Label(handicap == 0 ? result.banner : standing.banner,
                  systemImage: standing.winner == nil && !standing.isTie ? "questionmark.circle" : "trophy.fill")
                .font(.title3.bold())
                .foregroundStyle(standing.winner == nil && !standing.isTie ? Theme.amber : Theme.ink)
                .accessibilityElement(children: .combine)
                .accessibilityAddTraits(.isHeader)
            if handicap != 0 {
                Text(tr("With a \(handicap) min handicap for racer 2. Without it: \(result.banner)",
                        "עם הנדיקאפ של \(handicap) דק׳ למתחרה 2. בלעדיו: \(result.banner)"))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            Label(standing.confidence.label,
                  systemImage: standing.confidence == .low ? "exclamationmark.triangle" : "checkmark.seal")
                .foregroundStyle(standing.confidence == .low ? Theme.amber : Theme.ink2)
                .accessibilityLabel(standing.confidence.label)
            if let tying = standing.tyingHandicapMinutes, tying != 0 {
                Text(tying > 0
                    ? tr("A \(tying) min handicap for racer 2 makes it a tie.",
                         "הנדיקאפ של \(tying) דק׳ למתחרה 2 הופך את זה לתיקו.")
                    : tr("A \(-tying) min handicap for racer 1 makes it a tie.",
                         "הנדיקאפ של \(-tying) דק׳ למתחרה 1 הופך את זה לתיקו."))
                    .font(.caption).foregroundStyle(Theme.ink2)
            }
            Stepper(value: $handicap, in: -30...30) {
                Text(tr("Handicap for racer 2: \(handicap) min", "הנדיקאפ למתחרה 2: \(handicap) דק׳"))
            }
            .accessibilityLabel(tr("Handicap for racer 2, \(handicap) minutes",
                                   "הנדיקאפ למתחרה 2, \(handicap) דקות"))
        }
        ForEach(result.racers, id: \.racer) { racer in
            resultSection(racer, won: standing.winner == racer.racer)
        }
        raceGeometrySection(result)
        Section(tr("Rematch & share", "משחק חוזר ושיתוף")) {
            Button {
                Task { await load() }
            } label: {
                Label(tr("Rematch now", "מרוץ חוזר עכשיו"), systemImage: "arrow.clockwise")
            }
            .disabled(race.isLoading)
            Button {
                if let ids { apply(ids: RaceLink.swapped(ids)); Task { await load() } }
            } label: {
                Label(tr("Swap racers", "החלפת מתחרים"), systemImage: "arrow.left.arrow.right")
            }
            .disabled(ids == nil || race.isLoading)
            Button {
                if let ids { apply(ids: RaceLink.reversed(ids)); Task { await load() } }
            } label: {
                Label(tr("Return race (both go back)", "מרוץ חזרה (שניהם חוזרים)"),
                      systemImage: "arrow.uturn.backward")
            }
            .disabled(ids == nil || race.isLoading)
            if let ids, let url = RaceLink.webURL(ids: ids) {
                ShareLink(item: url) {
                    Label(tr("Share race link", "שיתוף קישור למרוץ"), systemImage: "square.and.arrow.up")
                }
                .accessibilityLabel(tr("Share race link", "שיתוף קישור למרוץ"))
            }
        }
        Section {
            Picker(tr("Alerts for", "התראות עבור"), selection: $focusRacer) {
                Text(tr("Both racers", "שני המתחרים")).tag(Int?.none)
                Text(tr("Racer 1", "מתחרה 1")).tag(Int?.some(1))
                Text(tr("Racer 2", "מתחרה 2")).tag(Int?.some(2))
            }
            if watching {
                Button(role: .destructive) {
                    watching = false
                    notifyNote = tr("Race alerts off.", "התראות המרוץ כובו.")
                    Task { await RaceNotifier.shared.cancelRaceAlerts() }
                } label: {
                    Label(tr("Stop race alerts", "הפסקת התראות מרוץ"), systemImage: "bell.slash")
                }
            } else {
                Button {
                    Task { await startWatching(result) }
                } label: {
                    Label(tr("Notify me: leave now, approaching, finish",
                             "הודיעו לי: צאו עכשיו, מתקרב, סיום"), systemImage: "bell")
                }
            }
            if let notifyNote {
                Text(notifyNote).font(.caption).foregroundStyle(Theme.ink2)
            }
        } header: {
            Text(tr("Race alerts", "התראות מרוץ"))
        } footer: {
            Text(tr("Local notifications on this phone only, no push server. Leave/approaching/finish are set now and fire even if the app is closed. A lead change is only spotted while the app is running and re-checking.",
                    "התראות מקומיות בטלפון הזה בלבד, בלי שרת דחיפה. צאו עכשיו/מתקרב/סיום נקבעות עכשיו ויופיעו גם אם האפליקציה סגורה. החלפת הובלה מתגלה רק כשהאפליקציה רצה ובודקת מחדש."))
        }
    }

    /// Route geometry: GTFS street shapes drawn solid; anything else is
    /// geometry missing, labelled and not drawn as a straight schematic.
    @ViewBuilder
    private func raceGeometrySection(_ result: RaceResult) -> some View {
        let legs = result.racers.flatMap { racer in
            (racer.option?.legs ?? []).map { leg in
                (racer: racer.racer, leg: leg,
                 payload: racer.option?.geometry ?? result.geometry)
            }
        }
        let drawn = legs.filter { !$0.leg.mapPath(payload: $0.payload).isEmpty }
        let missing = legs.count - drawn.count
        Section(tr("Route map", "מפת המסלול")) {
            if drawn.isEmpty {
                Text(tr("Geometry missing: the server sent no GTFS street shape (geometry: gtfs_shape) for these rides, so no route line is drawn — a straight schematic would not be the street.",
                        "הגאומטריה חסרה: השרת לא שלח צורת רחובות של GTFS (geometry: gtfs_shape) לנסיעות האלה, אז לא מצויר קו מסלול — קו סכמטי ישר לא יהיה הרחוב."))
                    .font(.footnote).foregroundStyle(Theme.amber)
            } else {
                let lines = drawn.enumerated().map { index, entry in
                    MapLine(id: "race-\(entry.racer)-\(index)",
                            path: entry.leg.mapPath(payload: entry.payload),
                            color: entry.racer == 1 ? 0x4CCB7A : 0x6EA8FF, width: 5)
                }
                ZiondataMap(items: [], lines: lines,
                            initial: MapArea.fitting(lines.flatMap(\.coordinates)) ?? .israel)
                    .frame(height: 260)
                    .listRowInsets(EdgeInsets())
                Text(missing > 0
                     ? tr("Solid lines follow GTFS street shapes (geometry: gtfs_shape). Geometry missing for \(missing) of \(legs.count) rides — those are not drawn as straight schematic lines.",
                          "קווים מלאים עוקבים אחר צורות רחובות של GTFS (geometry: gtfs_shape). הגאומטריה חסרה עבור \(missing) מתוך \(legs.count) נסיעות — הן לא מצוירות כקווים סכמטיים ישרים.")
                     : tr("Lines follow GTFS street shapes (geometry: gtfs_shape).",
                          "הקווים עוקבים אחר צורות רחובות של GTFS (geometry: gtfs_shape)."))
                    .font(.caption2).foregroundStyle(Theme.ink2)
            }
            if let label = Stop.cleaned(result.geometryLabel) {
                Text(label).font(.footnote).foregroundStyle(Theme.ink2)
            }
        }
    }

    private func title(_ slot: Int) -> String {
        let number = slot / 2 + 1
        return slot % 2 == 0
            ? tr("Racer \(number) from", "מתחרה \(number) מ־")
            : tr("Racer \(number) to", "מתחרה \(number) אל")
    }

    private func racerSection(_ number: Int) -> some View {
        let first = (number - 1) * 2
        return Section(tr("Racer \(number)", "מתחרה \(number)")) {
            ForEach([first, first + 1], id: \.self) { slot in
                Button {
                    picking = Slot(id: slot)
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(slot == first ? tr("From", "מ־") : tr("To", "אל"))
                            .font(.caption).foregroundStyle(Theme.ink2)
                        Text(stops[slot]?.name ?? tr("Choose a stop", "בחירת תחנה"))
                            .foregroundStyle(stops[slot] == nil ? Theme.ink2 : Theme.ink)
                    }
                }
                .accessibilityLabel("\(title(slot)): \(stops[slot]?.name ?? tr("Choose a stop", "בחירת תחנה"))")
            }
            if let from = stops[first], let to = stops[first + 1], from.id == to.id {
                Text(tr("Start and destination are the same stop.", "התחנה ההתחלתית והיעד זהים."))
                    .foregroundStyle(Theme.amber)
            }
        }
    }

    private func resultSection(_ racer: RaceResult.Racer, won: Bool) -> some View {
        Section {
            VStack(alignment: .leading, spacing: 6) {
                Text("\(racer.fromStop?.name ?? "") → \(racer.toStop?.name ?? "")")
                    .font(.caption).foregroundStyle(Theme.ink2)
                if let option = racer.option {
                    Text("\(Format.clock(option.depart)) → \(Format.clock(option.arrive))")
                        .font(.headline).monospacedDigit()
                    Text(tr("Lines \(option.lines.joined(separator: " → "))",
                            "קווים \(option.lines.joined(separator: " ← "))"))
                    if let change = option.changeStop {
                        Text(tr("Change at \(change)", "החלפה ב־\(change)"))
                    }
                    Text(tr("\(option.minutes) min ride, \(option.journeyMinutes) min from now",
                            "\(option.minutes) דק׳ נסיעה, \(option.journeyMinutes) דק׳ מעכשיו"))
                        .foregroundStyle(Theme.ink2)
                    let phase = RacePhase.of(option, now: now)
                    Label(phase.label, systemImage: "clock")
                        .font(.subheadline.bold())
                        .foregroundStyle(phase == .finished ? Theme.ink2 : Theme.green)
                    if case .enRoute(let progress, _) = phase {
                        ProgressView(value: progress)
                            .accessibilityLabel(phase.label)
                    }
                    Text(tr("Scheduled", "לפי לוח זמנים"))
                        .font(.caption.bold()).foregroundStyle(Theme.amber)
                } else {
                    Text(tr("No rides found in the next hours.", "לא נמצאו נסיעות בשעות הקרובות."))
                        .foregroundStyle(Theme.ink2)
                }
            }
            .accessibilityElement(children: .combine)
        } header: {
            Text(won
                ? tr("Racer \(racer.racer) · winner", "מתחרה \(racer.racer) · מנצח")
                : tr("Racer \(racer.racer)", "מתחרה \(racer.racer)"))
        }
    }

    /// Put stop ids on screen (shared link, rematch shapes). Names are
    /// placeholders until the race answer names the stops.
    private func apply(ids newIDs: [Int]) {
        let known = Dictionary(stops.compactMap { $0 }.map { ($0.id, $0) },
                               uniquingKeysWith: { first, _ in first })
        stops = newIDs.map { id in
            known[id] ?? Stop(id: id, code: nil, name: tr("Stop \(id)", "תחנה \(id)"),
                              city: nil, address: nil, street: nil, lat: nil, lon: nil,
                              distanceM: nil, walk: nil)
        }
        lastStanding = nil
    }

    private func load() async {
        guard let query, let ids else { return }
        await race.load {
            try await buses.api.get("api/race", query: query, timeout: 90)
        }
        guard let result = race.value else { return }
        // Name the stops from the answer, so placeholders do not linger.
        for racer in result.racers {
            let first = (racer.racer - 1) * 2
            if let place = racer.fromStop, let name = place.name, !name.isEmpty {
                stops[first] = Stop(id: place.id, code: stops[first]?.code, name: name,
                                    city: place.city, address: nil, street: nil,
                                    lat: stops[first]?.lat, lon: stops[first]?.lon,
                                    distanceM: nil, walk: nil)
            }
            if let place = racer.toStop, let name = place.name, !name.isEmpty {
                stops[first + 1] = Stop(id: place.id, code: stops[first + 1]?.code, name: name,
                                        city: place.city, address: nil, street: nil,
                                        lat: stops[first + 1]?.lat, lon: stops[first + 1]?.lon,
                                        distanceM: nil, walk: nil)
            }
        }
        let current = RaceStanding.of(result, handicapMinutes: handicap)
        if watching {
            if let change = RaceNotificationPlan.leadChange(from: lastStanding, to: current) {
                notifyNote = change
                await RaceNotifier.shared.notifyNow(
                    title: tr("Bus race", "מרוץ אוטובוסים"), body: change, ids: ids)
            }
            // Times may have rolled forward: re-set the timetable alerts.
            await RaceNotifier.shared.schedule(
                RaceNotificationPlan.plan(result: result, ids: ids, now: Date(),
                                          handicapMinutes: handicap, focusRacer: focusRacer),
                ids: ids)
        }
        lastStanding = current
    }

    private func startWatching(_ result: RaceResult) async {
        guard let ids else { return }
        guard await RaceNotifier.shared.requestAuthorization() else {
            notifyNote = tr("Notifications are off for Bus2 in Settings, so no race alerts were set.",
                            "ההתראות ל־Bus2 כבויות בהגדרות, לכן לא נקבעו התראות מרוץ.")
            return
        }
        let plan = RaceNotificationPlan.plan(result: result, ids: ids, now: Date(),
                                             handicapMinutes: handicap, focusRacer: focusRacer)
        await RaceNotifier.shared.schedule(plan, ids: ids)
        watching = true
        notifyNote = plan.isEmpty
            ? tr("Watching: no timetable moments are left to alert on, but a lead change will still show while the app runs.",
                 "עוקב: לא נשארו רגעי לוח זמנים להתריע עליהם, אבל החלפת הובלה עדיין תופיע כשהאפליקציה רצה.")
            : tr("Race alerts set (\(plan.count)). They fire on this phone even if the app is closed.",
                 "התראות המרוץ נקבעו (\(plan.count)). הן יופיעו בטלפון הזה גם אם האפליקציה סגורה.")
    }
}
