import Foundation
import UserNotifications
import ZiondataKit

/// Live layer over the scheduled race (`api/race`).
///
/// Honest basis: the server race is timetable-only and its legs carry no
/// vehicle/line reference, so there is no per-bus live delay to apply.
/// "Live" here means the race is re-checked every minute (departures roll
/// forward, the winner can flip), countdowns tick locally, and local
/// notifications are pre-scheduled for the known timetable moments.
/// There is no push server and no APNs: time-based alerts fire even if
/// the app is closed because iOS holds them, but a lead-change/flip can
/// only be detected while the app is running and polling.

extension RaceResult.Option {
    var departDate: Date? { Format.date(depart) }
    var arriveDate: Date? { Format.date(arrive) }
}

/// Who is ahead once a handicap is applied, and how much to trust it.
struct RaceStanding: Equatable, Sendable {
    enum Confidence: String, Equatable, Sendable {
        case high, medium, low, none

        var label: String {
            switch self {
            case .high: return tr("High confidence", "ביטחון גבוה")
            case .medium: return tr("Medium confidence", "ביטחון בינוני")
            case .low: return tr("Low confidence: too close to call", "ביטחון נמוך: צמוד מדי")
            case .none: return tr("No call", "אין הכרעה")
            }
        }
    }

    /// 1, 2, or nil for a tie / no race. `isTie` separates the two.
    let winner: Int?
    let isTie: Bool
    /// Adjusted margin in whole minutes (0 for a tie).
    let marginMinutes: Int
    let confidence: Confidence
    /// Handicap (minutes credited to racer 2) that would make it a tie,
    /// or nil when either racer has no ride. Negative means racer 1
    /// would need the credit instead.
    let tyingHandicapMinutes: Int?

    /// `handicapMinutes` is credited to racer 2: a positive value moves
    /// racer 2's arrival that many minutes earlier (a head start).
    static func of(_ result: RaceResult, handicapMinutes: Int = 0) -> RaceStanding {
        let options = result.racers.sorted { $0.racer < $1.racer }.map(\.option)
        guard options.count == 2 else {
            return RaceStanding(winner: nil, isTie: false, marginMinutes: 0,
                                confidence: .none, tyingHandicapMinutes: nil)
        }
        switch (options[0], options[1]) {
        case (nil, nil):
            return RaceStanding(winner: nil, isTie: false, marginMinutes: 0,
                                confidence: .none, tyingHandicapMinutes: nil)
        case (.some, nil):
            return RaceStanding(winner: 1, isTie: false, marginMinutes: 0,
                                confidence: .medium, tyingHandicapMinutes: nil)
        case (nil, .some):
            return RaceStanding(winner: 2, isTie: false, marginMinutes: 0,
                                confidence: .medium, tyingHandicapMinutes: nil)
        case let (.some(first), .some(second)):
            guard let arrive1 = first.arriveDate, let arrive2 = second.arriveDate else {
                return RaceStanding(winner: nil, isTie: false, marginMinutes: 0,
                                    confidence: .none, tyingHandicapMinutes: nil)
            }
            // Seconds racer 2 arrives after racer 1, before any handicap.
            let rawGap = arrive2.timeIntervalSince(arrive1)
            let adjustedGap = rawGap - Double(handicapMinutes) * 60
            let margin = Int((abs(adjustedGap) / 60).rounded())
            let winner: Int? = adjustedGap > 0 ? 1 : adjustedGap < 0 ? 2 : nil
            // A change of bus is a missed-connection risk the timetable
            // margin does not price in, so it caps confidence.
            let changes = first.changes + second.changes
            let confidence: Confidence
            if margin <= 3 {
                confidence = .low
            } else if margin >= 10 && changes == 0 {
                confidence = .high
            } else {
                confidence = .medium
            }
            return RaceStanding(
                winner: winner, isTie: adjustedGap == 0, marginMinutes: margin,
                confidence: confidence,
                tyingHandicapMinutes: Int((rawGap / 60).rounded()))
        }
    }

    var banner: String {
        if isTie { return tr("It's a tie: both arrive at the same time",
                              "תיקו: שניהם מגיעים באותה שעה") }
        guard let winner else {
            return tr("No winner: neither has a ride in the next hours",
                      "אין מנצח: לאף אחד אין נסיעה בשעות הקרובות")
        }
        if marginMinutes == 0 {
            return tr("Racer \(winner) wins by less than a minute",
                      "מתחרה \(winner) מנצח בפחות מדקה")
        }
        return tr("Racer \(winner) wins by \(marginMinutes) min",
                  "מתחרה \(winner) מנצח ב־\(marginMinutes) דק׳")
    }
}

/// Where one racer is in their scheduled trip right now.
enum RacePhase: Equatable, Sendable {
    case noRide
    /// Minutes until the scheduled departure (at least 0).
    case waiting(departInMinutes: Int)
    /// Fraction of the scheduled ride elapsed, minutes to arrival.
    case enRoute(progress: Double, arriveInMinutes: Int)
    case finished

    static func of(_ option: RaceResult.Option?, now: Date) -> RacePhase {
        guard let option, let depart = option.departDate, let arrive = option.arriveDate else {
            return .noRide
        }
        if now < depart {
            return .waiting(departInMinutes: Int(ceil(depart.timeIntervalSince(now) / 60)))
        }
        if now >= arrive { return .finished }
        let span = arrive.timeIntervalSince(depart)
        let progress = span > 0 ? min(1, max(0, now.timeIntervalSince(depart) / span)) : 1
        return .enRoute(progress: progress,
                        arriveInMinutes: Int(ceil(arrive.timeIntervalSince(now) / 60)))
    }

    var label: String {
        switch self {
        case .noRide:
            return tr("No ride found in the next hours.", "לא נמצאו נסיעות בשעות הקרובות.")
        case .waiting(let minutes) where minutes <= 0:
            return tr("Leave now: the bus is due", "צאו עכשיו: האוטובוס אמור להגיע")
        case .waiting(let minutes):
            return tr("Departs in \(minutes) min (scheduled)", "יוצא בעוד \(minutes) דק׳ (לפי לוח זמנים)")
        case .enRoute(_, let minutes):
            return tr("On the way: arrives in \(minutes) min (scheduled)",
                      "בדרך: מגיע בעוד \(minutes) דק׳ (לפי לוח זמנים)")
        case .finished:
            return tr("Scheduled arrival has passed", "שעת ההגעה המתוכננת עברה")
        }
    }
}

/// Shareable race links. The web link is the one to send people: it opens
/// the same race on bus2.ziondata.link (`?race=from1,to1,from2,to2`, the
/// format the website restores). The `bus2://` form opens this app; a
/// universal link would need associated-domains signing plus a file on
/// the website, which this change deliberately does not touch.
enum RaceLink {
    static func webURL(ids: [Int]) -> URL? {
        guard valid(ids) else { return nil }
        var parts = URLComponents(string: "https://bus2.ziondata.link/")!
        parts.queryItems = [URLQueryItem(name: "race", value: ids.map(String.init).joined(separator: ","))]
        return parts.url
    }

    static func appURL(ids: [Int]) -> URL? {
        guard valid(ids) else { return nil }
        return URL(string: "bus2://race/\(ids.map(String.init).joined(separator: ","))")
    }

    static func valid(_ ids: [Int]) -> Bool {
        ids.count == 4 && ids.allSatisfy { $0 > 0 } && ids[0] != ids[1] && ids[2] != ids[3]
    }

    /// Parse a web `?race=` link or a `bus2://race/...` link.
    static func parse(_ url: URL) -> [Int]? {
        let raw: String?
        if url.scheme == "bus2" {
            raw = url.pathComponents.last
        } else {
            raw = URLComponents(url: url, resolvingAgainstBaseURL: false)?
                .queryItems?.first { $0.name == "race" }?.value
        }
        guard let raw else { return nil }
        let ids = raw.split(separator: ",").compactMap { Int($0) }
        return valid(ids) ? ids : nil
    }

    /// Rematch shapes, on stop ids in from1,to1,from2,to2 order.
    static func swapped(_ ids: [Int]) -> [Int] {
        ids.count == 4 ? [ids[2], ids[3], ids[0], ids[1]] : ids
    }

    /// The return race: both racers travel back the way they came.
    static func reversed(_ ids: [Int]) -> [Int] {
        ids.count == 4 ? [ids[1], ids[0], ids[3], ids[2]] : ids
    }
}

/// One local notification to pre-schedule with iOS.
struct PlannedRaceNotification: Equatable, Sendable {
    enum Kind: String, Sendable {
        case leaveNow, approaching, finish
    }

    let id: String
    let kind: Kind
    let fireAt: Date
    let title: String
    let body: String
}

enum RaceNotificationPlan {
    static let idPrefix = "bus2-race-"
    /// Warn this long before departure / arrival.
    static let leadMinutes = 5

    /// Time-based alerts for the known timetable moments. Moments already
    /// past are dropped, except a departure inside the lead window, which
    /// becomes an immediate "leave now". `focusRacer` (1 or 2) limits the
    /// leave/approaching alerts to that racer; nil alerts for both. The
    /// finish alert is one message at the later scheduled arrival.
    static func plan(result: RaceResult, ids: [Int], now: Date,
                     handicapMinutes: Int = 0, focusRacer: Int? = nil) -> [PlannedRaceNotification] {
        var planned: [PlannedRaceNotification] = []
        let standing = RaceStanding.of(result, handicapMinutes: handicapMinutes)
        var lastArrival: Date?
        for racer in result.racers.sorted(by: { $0.racer < $1.racer }) {
            guard let option = racer.option,
                  let depart = option.departDate, let arrive = option.arriveDate else { continue }
            lastArrival = max(lastArrival ?? arrive, arrive)
            guard focusRacer == nil || focusRacer == racer.racer else { continue }
            let line = option.lines.joined(separator: " → ")
            let leaveAt = depart.addingTimeInterval(-Double(leadMinutes) * 60)
            if depart > now {
                planned.append(PlannedRaceNotification(
                    id: "\(idPrefix)leave-\(racer.racer)", kind: .leaveNow,
                    fireAt: max(leaveAt, now.addingTimeInterval(5)),
                    title: tr("Leave now, racer \(racer.racer)", "צאו עכשיו, מתחרה \(racer.racer)"),
                    body: tr("Line \(line) is scheduled to leave \(racer.fromStop?.name ?? "") at \(Format.clock(depart)).",
                             "קו \(line) אמור לצאת מ־\(racer.fromStop?.name ?? "") ב־\(Format.clock(depart)).")))
            }
            let approachingAt = arrive.addingTimeInterval(-Double(leadMinutes) * 60)
            if approachingAt > now {
                planned.append(PlannedRaceNotification(
                    id: "\(idPrefix)approaching-\(racer.racer)", kind: .approaching,
                    fireAt: approachingAt,
                    title: tr("Racer \(racer.racer) is approaching", "מתחרה \(racer.racer) מתקרב"),
                    body: tr("Scheduled arrival at \(racer.toStop?.name ?? "") at \(Format.clock(arrive)).",
                             "הגעה מתוכננת ל־\(racer.toStop?.name ?? "") ב־\(Format.clock(arrive)).")))
            }
        }
        if let lastArrival, lastArrival > now {
            planned.append(PlannedRaceNotification(
                id: "\(idPrefix)finish", kind: .finish, fireAt: lastArrival,
                title: tr("Race finished (scheduled)", "המרוץ הסתיים (לפי לוח זמנים)"),
                body: standing.banner))
        }
        _ = ids  // carried in userInfo by the notifier, not in the plan text
        return planned.sorted { $0.fireAt < $1.fireAt }
    }

    /// A lead change between two checks, for an immediate alert while the
    /// app is running. Nil when the leader is unchanged.
    static func leadChange(from previous: RaceStanding?, to current: RaceStanding) -> String? {
        guard let previous, previous.winner != current.winner || previous.isTie != current.isTie else {
            return nil
        }
        if let winner = current.winner {
            return tr("Lead change: racer \(winner) is now ahead by \(current.marginMinutes) min",
                      "ההובלה התחלפה: מתחרה \(winner) מוביל עכשיו ב־\(current.marginMinutes) דק׳")
        }
        if current.isTie {
            return tr("Lead change: the race is now tied", "ההובלה התחלפה: עכשיו תיקו")
        }
        return tr("Lead change: neither racer has a ride now", "ההובלה התחלפה: לאף מתחרה אין נסיעה עכשיו")
    }
}

/// Schedules/cancels the local race alerts. No server, no APNs token,
/// nothing leaves the phone.
@MainActor
final class RaceNotifier: NSObject, UNUserNotificationCenterDelegate {
    static let shared = RaceNotifier()
    /// Set by the app: a tapped race alert carries the four stop ids.
    var onOpenRace: (([Int]) -> Void)?

    private var center: UNUserNotificationCenter { .current() }

    func requestAuthorization() async -> Bool {
        center.delegate = self
        return (try? await center.requestAuthorization(options: [.alert, .sound])) ?? false
    }

    /// Replace any pending race alerts with this plan.
    func schedule(_ plan: [PlannedRaceNotification], ids: [Int]) async {
        center.delegate = self
        await cancelRaceAlerts()
        for item in plan {
            let content = UNMutableNotificationContent()
            content.title = item.title
            content.body = item.body
            content.sound = .default
            content.userInfo = ["raceIDs": ids]
            let interval = max(1, item.fireAt.timeIntervalSinceNow)
            let trigger = UNTimeIntervalNotificationTrigger(timeInterval: interval, repeats: false)
            try? await center.add(UNNotificationRequest(identifier: item.id, content: content, trigger: trigger))
        }
    }

    func cancelRaceAlerts() async {
        let pending = await center.pendingNotificationRequests()
        let ours = pending.map(\.identifier).filter { $0.hasPrefix(RaceNotificationPlan.idPrefix) }
        center.removePendingNotificationRequests(withIdentifiers: ours)
    }

    /// Immediate alert (lead change/flip seen while polling).
    func notifyNow(title: String, body: String, ids: [Int]) async {
        center.delegate = self
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = .default
        content.userInfo = ["raceIDs": ids]
        let trigger = UNTimeIntervalNotificationTrigger(timeInterval: 1, repeats: false)
        try? await center.add(UNNotificationRequest(
            identifier: "\(RaceNotificationPlan.idPrefix)lead-\(Int(Date().timeIntervalSince1970))",
            content: content, trigger: trigger))
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification
    ) async -> UNNotificationPresentationOptions {
        [.banner, .sound]
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse
    ) async {
        let ids = response.notification.request.content.userInfo["raceIDs"] as? [Int]
        guard let ids, RaceLink.valid(ids) else { return }
        await MainActor.run { self.onOpenRace?(ids) }
    }
}
