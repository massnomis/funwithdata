import Foundation
import ZiondataKit

/// What kind of time a departure row on a stop board shows.
///
/// The stop board is built from the bus operators' timetable (GTFS)
/// only: there is no realtime arrival forecast per departure, so every
/// row honestly reads Scheduled. Live and Estimated exist for the day
/// the source sends a realtime forecast; they are never inferred from
/// the timetable, never guessed, and never shown by colour alone.
enum DepartureBasis: String, CaseIterable {
    case live, estimated, scheduled

    /// Plain-text badge, English beside Hebrew through tr().
    var label: String {
        switch self {
        case .live: return tr("Live", "חי")
        case .estimated: return tr("Estimated", "משוער")
        case .scheduled: return tr("Scheduled", "לפי לוח הזמנים")
        }
    }

    /// One sentence saying what the badge does and does not claim.
    var explanation: String {
        switch self {
        case .live:
            return tr("Live: the operator reports this bus's position now.",
                      "חי: המפעיל מדווח על מיקום האוטובוס עכשיו.")
        case .estimated:
            return tr("Estimated: projected from the bus's last report, not a report of where it is now.",
                      "משוער: הוקרן מהדיווח האחרון של האוטובוס, לא דיווח על מקומו עכשיו.")
        case .scheduled:
            return tr("Scheduled: from the timetable. The feed does not say where this bus is now; it may run early or late.",
                      "לפי לוח הזמנים: מהלוח. הנתונים לא אומרים איפה האוטובוס עכשיו; הוא עשוי להקדים או לאחר.")
        }
    }
}

enum BoardRules {
    /// A stop-board row's basis. The answer carries scheduled times only,
    /// so every row is Scheduled — never upgraded to Live or Estimated
    /// without a realtime forecast in the answer itself.
    static func basis(for departure: Departure) -> DepartureBasis { .scheduled }

    /// Trust strip under the board: Source · Data as of · Coverage ·
    /// Caveat, plain text. It also states how old the newest live
    /// position report is, so a stale position feed reads as a number
    /// rather than as a silent omission.
    static func trustStrip(asOf: String?, feedAgeSeconds: Double?) -> String {
        let asOfText = asOf.map { Format.clock($0) } ?? tr("unknown", "לא ידוע")
        let ping = feedAgeSeconds.map { AsOfBar.ageText(ageSeconds: $0) } ?? tr("unknown", "לא ידוע")
        return tr("Source: bus operators' timetable (GTFS) · Data as of: \(asOfText) · Coverage: this stop, next 90 minutes · Caveat: scheduled times, not live positions — a bus may run early or late. Newest live position report: \(ping).",
                  "מקור: לוח הזמנים של מפעילי האוטובוסים (GTFS) · הנתונים נכון ל: \(asOfText) · כיסוי: התחנה הזאת, 90 הדקות הקרובות · הסתייגות: זמנים מתוכננים, לא מיקומים חיים — האוטובוס עשוי להקדים או לאחר. הדיווח החי האחרון על מיקום: \(ping).")
    }
}
