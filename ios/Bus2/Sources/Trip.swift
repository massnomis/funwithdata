import SwiftUI
import ZiondataKit

/// Trip planner, as on the bus2 website: pick a start and destination
/// stop, get direct rides and rides with one change, soonest first.
/// Times are the timetable's, Israel time.
struct TripScreen: View {
    @Environment(Buses.self) private var buses
    @State private var path: [String] = []

    var body: some View {
        NavigationStack(path: $path) {
            TripPlanner()
                .navigationDestination(for: String.self) { id in
                    if id == "corridors" { CorridorsScreen() }
                }
        }
        .onChange(of: buses.pendingCorridors) { _, pending in
            // The live map's Busy corridors chip lands here.
            if pending {
                buses.pendingCorridors = false
                if path.last != "corridors" { path.append("corridors") }
            }
        }
        .task {
            if buses.pendingCorridors {
                buses.pendingCorridors = false
                path.append("corridors")
            }
        }
    }
}

/// The planner itself, without a NavigationStack, so a corridor can
/// push it prefilled with that corridor's end stops.
struct TripPlanner: View {
    @Environment(Buses.self) private var buses
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @State private var from: Stop?
    @State private var to: Stop?
    @State private var picking: Picking? = Picking(rawValue: Launch.value("pick") ?? "")
    @State private var plan = Resource<TripPlan>()
    /// The prominent Busy corridors entry; hidden when the planner was
    /// pushed from a corridor, where it would loop back on itself.
    var showCorridorsEntry = true

    init(initialFrom: Stop? = nil, initialTo: Stop? = nil,
         showCorridorsEntry: Bool = true) {
        _from = State(initialValue: initialFrom)
        _to = State(initialValue: initialTo)
        self.showCorridorsEntry = showCorridorsEntry
    }

    enum Picking: String, Identifiable {
        case from, to
        var id: String { rawValue }
    }

    var body: some View {
            List {
                if showCorridorsEntry {
                    Section {
                        NavigationLink {
                            CorridorsScreen()
                        } label: {
                            VStack(alignment: .leading, spacing: 3) {
                                Label(tr("Busy corridors", "מסדרונות עמוסים"),
                                      systemImage: "chart.bar.fill")
                                    .font(.headline).foregroundStyle(Theme.green)
                                Text(tr("Where morning buses run most often: frequency, lines and direction, ranked.",
                                        "איפה אוטובוסי הבוקר נוסעים הכי הרבה: תדירות, קווים וכיוון, מדורג."))
                                    .font(.caption).foregroundStyle(Theme.ink2)
                            }
                        }
                        .accessibilityHint(tr("Opens the busy corridors map and ranking",
                                              "פותח את מפת המסדרונות העמוסים והדירוג"))
                    }
                }
                Section {
                    stopButton(tr("From", "מ־"), stop: from) { picking = .from }
                    stopButton(tr("To", "אל"), stop: to) { picking = .to }
                    Button {
                        let old = from; from = to; to = old
                        plan.clear()
                    } label: {
                        Label(tr("Swap start and destination", "החלפת התחלה ויעד"), systemImage: "arrow.up.arrow.down")
                    }
                    .disabled(from == nil && to == nil)
                    if from != nil && to != nil && from?.id == to?.id {
                        Text(tr("Start and destination are the same stop.", "התחנה ההתחלתית והיעד זהים."))
                            .foregroundStyle(Theme.amber)
                    }
                    Button {
                        Task { await load() }
                    } label: {
                        Label(tr("Find rides", "חיפוש נסיעות"), systemImage: "magnifyingglass")
                    }
                    .disabled(from == nil || to == nil || from?.id == to?.id || plan.isLoading)
                    if from == nil && to == nil {
                        Button {
                            Task { await sampleTrip() }
                        } label: {
                            Label(tr("Try a sample trip", "נסו נסיעה לדוגמה"), systemImage: "sparkles")
                        }
                        .disabled(plan.isLoading)
                    }
                    if plan.isLoading { ProgressView() }
                    if let error = plan.error { Text(error).foregroundStyle(Theme.amber) }
                } header: {
                    Text(tr("Your trip", "הנסיעה שלכם"))
                } footer: {
                    Text(tr("Direct rides and rides with one change, including nearby stops within 500 m of each end; walk times are estimates. Timetable times, Israel time.",
                            "נסיעות ישירות ונסיעות עם החלפה אחת, כולל תחנות קרובות עד 500 מ׳ מכל קצה; זמני ההליכה הם הערכה. זמני לוח זמנים, שעון ישראל."))
                }
                Section {
                    if let from, let to, from.id != to.id {
                        NavigationLink {
                            RaceScreen(initialStops: [from, to, nil, nil])
                        } label: {
                            Label(tr("Race this trip", "מרוץ לנסיעה הזו"), systemImage: "flag.checkered")
                        }
                        .accessibilityHint(tr("Opens the race with this trip as racer 1; pick racer 2 there",
                                              "פותח את המרוץ עם הנסיעה הזו כמתחרה 1; בחרו שם את מתחרה 2"))
                    }
                    NavigationLink {
                        RaceScreen()
                    } label: {
                        Label(tr("Race two trips", "מרוץ בין שתי נסיעות"), systemImage: "flag.checkered")
                    }
                    if let pending = buses.pendingRaceIDs {
                        NavigationLink {
                            RaceScreen(initialIDs: pending)
                        } label: {
                            Label(tr("Open shared race", "פתיחת המרוץ המשותף"),
                                  systemImage: "flag.checkered")
                        }
                        .accessibilityLabel(tr("Open shared race", "פתיחת המרוץ המשותף"))
                    }
                }
                if let value = plan.value {
                    if value.trips.isEmpty && value.connections.isEmpty {
                        Section {
                            Text(tr("No rides found in the next hours from these stops or nearby stops within 500 m. Try swapping start and destination, or choosing a different stop.",
                                    "לא נמצאו נסיעות בשעות הקרובות מהתחנות האלה או מתחנות קרובות עד 500 מ׳. נסו להחליף התחלה ויעד, או לבחור תחנה אחרת."))
                                .foregroundStyle(Theme.ink2)
                        }
                    }
                    if !value.trips.isEmpty {
                        Section(tr("Direct", "ישיר")) {
                            ForEach(Array(value.trips.enumerated()), id: \.offset) { _, trip in
                                NavigationLink {
                                    RouteScreen(line: trip.line ?? "", lineRef: trip.lineRef, operatorRef: trip.operatorRef)
                                } label: {
                                    VStack(alignment: .leading, spacing: 4) {
                                        row(line: trip.line, depart: trip.depart, arrive: trip.arrive,
                                            minutes: trip.totalMinutes ?? trip.minutes,
                                            note: [trip.operatorName,
                                                   [trip.board?.name, trip.alight?.name]
                                                       .compactMap { $0 }
                                                       .joined(separator: " → ")]
                                                .compactMap { $0 }.filter { !$0.isEmpty }
                                                .joined(separator: " · "))
                                        walkCaptions(walkFrom: trip.walkFrom, board: trip.board,
                                                     walkTo: trip.walkTo, alight: trip.alight)
                                    }
                                }
                            }
                        }
                    }
                    if !value.connections.isEmpty {
                        Section(tr("One change", "החלפה אחת")) {
                            ForEach(Array(value.connections.enumerated()), id: \.offset) { _, connection in
                                VStack(alignment: .leading, spacing: 6) {
                                    row(line: connection.legs.first?.line, depart: connection.depart,
                                        arrive: connection.arrive,
                                        minutes: connection.totalMinutes ?? connection.minutes,
                                        note: connection.changeStop?.name.map {
                                            tr("Change at \($0)", "החלפה ב־\($0)")
                                        })
                                    walkCaptions(walkFrom: connection.walkFrom,
                                                 board: connection.board ?? connection.legs.first?.board,
                                                 walkTo: connection.walkTo,
                                                 alight: connection.alight ?? connection.legs.last?.alight)
                                    ForEach(Array(connection.legs.enumerated()), id: \.offset) { _, leg in
                                        NavigationLink {
                                            RouteScreen(line: leg.line ?? "", lineRef: leg.lineRef, operatorRef: leg.operatorRef)
                                        } label: {
                                            Text("\(leg.line ?? "") · \(Format.clock(leg.depart)) \(leg.board?.name ?? "") → \(Format.clock(leg.arrive)) \(leg.alight?.name ?? "")")
                                                .font(.caption).foregroundStyle(Theme.ink2)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: plan.asOf, cached: plan.isCached) }
            .navigationTitle(tr("Trip planner", "תכנון נסיעה"))
            .sheet(item: $picking) { which in
                StopPicker(title: which == .from ? tr("From", "מ־") : tr("To", "אל")) { stop in
                    buses.recordRecent(stop)
                    if which == .from { from = stop } else { to = stop }
                    plan.clear()  // old results belong to the old stops
                    picking = nil
                }
            }
            .task {
                // Pushed prefilled from a corridor: answer straight away.
                if from != nil, to != nil, from?.id != to?.id, plan.value == nil {
                    await load()
                }
            }
    }

    private func stopButton(_ title: String, stop: Stop?, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            // At accessibility text sizes the side-by-side label breaks
            // the stop name into fragments; stack it instead.
            if dynamicTypeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).foregroundStyle(Theme.ink2)
                    HStack {
                        Text(stop?.name ?? tr("Choose a stop", "בחירת תחנה"))
                            .foregroundStyle(stop == nil ? Theme.ink2 : Theme.ink)
                        Spacer()
                        Image(systemName: "chevron.forward").font(.caption).foregroundStyle(Theme.ink2)
                    }
                }
            } else {
                HStack {
                    Text(title).foregroundStyle(Theme.ink2).frame(minWidth: 44, alignment: .leading).lineLimit(1)
                    Text(stop?.name ?? tr("Choose a stop", "בחירת תחנה"))
                        .foregroundStyle(stop == nil ? Theme.ink2 : Theme.ink)
                    Spacer()
                    Image(systemName: "chevron.forward").font(.caption).foregroundStyle(Theme.ink2)
                }
            }
        }
    }

    private func row(line: String?, depart: String?, arrive: String?, minutes: Int?, note: String?) -> some View {
        HStack(spacing: 12) {
            Text(line ?? "–").font(.headline).monospacedDigit().foregroundStyle(.black)
                .frame(minWidth: 44).padding(.vertical, 4)
                .background(Theme.green, in: Capsule())
            VStack(alignment: .leading) {
                Text("\(Format.clock(depart)) → \(Format.clock(arrive))").font(.headline)
                if let note, !note.isEmpty {
                    Text(note).font(.caption).foregroundStyle(Theme.ink2).lineLimit(1)
                }
            }
            Spacer()
            if let minutes {
                Text(tr("\(minutes) min", "\(minutes) דק׳")).foregroundStyle(Theme.ink2)
            }
        }
        .accessibilityElement(children: .combine)
    }

    /// Honest walk labels when a ride uses a nearby stop instead of
    /// the picked one; nothing when it uses the picked stops.
    @ViewBuilder
    private func walkCaptions(walkFrom: TripPlan.WalkLeg?, board: TripPlan.Leg.Place?,
                              walkTo: TripPlan.WalkLeg?, alight: TripPlan.Leg.Place?) -> some View {
        if let minutes = walkFrom?.minutes, minutes > 0 {
            Label(tr("Walk \(minutes) min to \(board?.name ?? "")",
                     "הליכה של \(minutes) דק׳ אל \(board?.name ?? "")"),
                  systemImage: "figure.walk")
                .font(.caption).foregroundStyle(Theme.ink2)
        }
        if let minutes = walkTo?.minutes, minutes > 0 {
            Label(tr("Walk \(minutes) min from \(alight?.name ?? "")",
                     "הליכה של \(minutes) דק׳ מ־\(alight?.name ?? "")"),
                  systemImage: "figure.walk")
                .font(.caption).foregroundStyle(Theme.ink2)
        }
    }

    private func load() async {
        guard let from, let to else { return }
        await plan.load {
            // nearby=1: the server searches nearby stops too; the
            // parameter also keeps older cached answers out.
            try await buses.api.get("api/trips",
                                    query: ["from": "\(from.id)", "to": "\(to.id)", "nearby": "1"],
                                    timeout: 90)
        }
    }

    /// The OG planner's sample trip, so a first-time rider sees a
    /// worked answer before learning the picker: Ibn Gvirol/Arlozorov
    /// to Savidor station, looked up by stop number each time (the
    /// feed's internal ids change; stop numbers do not).
    private func sampleTrip() async {
        func stop(code: String) async -> Stop? {
            let loaded: Loaded<Stops>? = try? await buses.api.get("api/stops", query: ["q": code], timeout: 30)
            return loaded?.value.stops.first { $0.codeText == code }
        }
        async let start = stop(code: "20700")
        async let end = stop(code: "27997")
        guard let start = await start, let end = await end else { return }
        from = start
        to = end
        await load()
    }
}

struct StopPicker: View {
    let title: String
    let pick: (Stop) -> Void

    var body: some View {
        NavigationStack {
            StopSearchList(pickHint: tr("Choose this stop", "בחירת התחנה הזו"),
                           showNearLink: true, pick: pick)
                .navigationTitle(title)
                .navigationBarTitleDisplayMode(.inline)
        }
    }
}
