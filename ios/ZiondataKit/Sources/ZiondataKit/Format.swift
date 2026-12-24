import Foundation

public enum Format {
    public static let israel = TimeZone(identifier: "Asia/Jerusalem")!

    /// The sites send "2026-12-23T14:18+00:00", with and without seconds or fractions.
    public static func date(_ text: String?) -> Date? {
        guard let text, !text.isEmpty else { return nil }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        for pattern in ["yyyy-MM-dd'T'HH:mm:ssXXXXX", "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXXXX",
                        "yyyy-MM-dd'T'HH:mmXXXXX", "yyyy-MM-dd'T'HH:mm:ss.SSSXXXXX"] {
            formatter.dateFormat = pattern
            if let date = formatter.date(from: text) { return date }
        }
        return nil
    }

    /// Clock time in Israel.
    public static func clock(_ date: Date?) -> String {
        guard let date else { return "–" }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_GB")
        formatter.timeZone = israel
        formatter.dateFormat = "HH:mm"
        return formatter.string(from: date)
    }

    public static func clock(_ text: String?) -> String { clock(date(text)) }

    public static func shekels(_ amount: Double?) -> String {
        guard let amount else { return "–" }
        return "₪" + String(format: "%.2f", amount)
    }

    public static func number(_ value: Int?) -> String {
        guard let value else { return "–" }
        return value.formatted(.number.locale(AppLanguage.locale))
    }
}
