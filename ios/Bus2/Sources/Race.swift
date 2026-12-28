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
struct RaceScreen: View {
    @Environment(Buses.self) private var buses
    /// From 1, to 1, from 2, to 2.
    @State private var stops: [Stop?] = [nil, nil, nil, nil]
    @State private var picking: Slot?
    @State private var race = Resource<RaceResult>()

    struct Slot: Identifiable {
        let id: Int
    }

    /// The query for `api/race`, or nil until both racers have two different stops.
    nonisolated static func query(_ ids: [Int?]) -> [String: String]? {
        let chosen = ids.compactMap { $0 }
        guard chosen.count == 4, chosen[0] != chosen[1], chosen[2] != chosen[3] else { return nil }
        return ["from1": "\(chosen[0])", "to1": "\(chosen[1])", "from2": "\(chosen[2])", "to2": "\(chosen[3])"]
    }

    private var query: [String: String]? { Self.query(stops.map { $0?.id }) }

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
                Text(tr("Scheduled timetable times. Live delays are not included.",
                        "זמני לוח זמנים. עיכובים בזמן אמת אינם כלולים."))
            }
            if let result = race.value {
                Section {
                    Label(result.banner, systemImage: result.winner == nil ? "questionmark.circle" : "trophy.fill")
                        .font(.title3.bold())
                        .foregroundStyle(result.winner == nil ? Theme.amber : Theme.ink)
                        .accessibilityElement(children: .combine)
                        .accessibilityAddTraits(.isHeader)
                }
                ForEach(result.racers, id: \.racer) { racer in
                    resultSection(racer, won: result.winner == .racer(racer.racer))
                }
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
                picking = nil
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

    private func load() async {
        guard let query else { return }
        await race.load {
            try await buses.api.get("api/race", query: query, timeout: 90)
        }
    }
}
