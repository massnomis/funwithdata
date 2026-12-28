import Foundation

public enum Format {
    public static let israel = TimeZone(identifier: "Asia/Jerusalem")!

    /// The sites send "2026-12-23T14:18+00:00", with and without seconds or
    /// fractions. Parsed by hand: the live bus map asks for the age of
    /// hundreds of reports every few seconds, and building a DateFormatter
    /// (then trying up to four patterns) for each one was the map's biggest
    /// repeated cost. Anything the fast path cannot read falls back to a
    /// formatter, so a new server shape still parses, just slower.
    public static func date(_ text: String?) -> Date? {
        guard let text, !text.isEmpty else { return nil }
        if let fast = parseISO(text) { return fast }
        return fallbackDate(text)
    }

    /// `yyyy-MM-dd'T'HH:mm[:ss[.fraction]](Z|±HH[:MM]|±HHMM)`, nothing else.
    static func parseISO(_ text: String) -> Date? {
        let bytes = Array(text.utf8)
        func number(_ range: Range<Int>) -> Int? {
            guard range.upperBound <= bytes.count else { return nil }
            var value = 0
            for index in range {
                let byte = bytes[index]
                guard (48...57).contains(byte) else { return nil }
                value = value * 10 + Int(byte - 48)
            }
            return value
        }
        guard bytes.count >= 17,
              bytes[4] == 45, bytes[7] == 45, bytes[10] == 84, bytes[13] == 58,
              let year = number(0..<4), let month = number(5..<7),
              let day = number(8..<10), let hour = number(11..<13),
              let minute = number(14..<16),
              (1...12).contains(month), (1...31).contains(day),
              hour < 24, minute < 60 else { return nil }
        var index = 16
        var second = 0
        var fraction = 0.0
        if index < bytes.count, bytes[index] == 58 {
            guard let parsed = number((index + 1)..<(index + 3)), parsed < 60 else { return nil }
            second = parsed
            index += 3
            if index < bytes.count, bytes[index] == 46 {
                var digits = 0
                var scale = 0.1
                index += 1
                while index < bytes.count, (48...57).contains(bytes[index]) {
                    if digits < 6 {
                        fraction += Double(bytes[index] - 48) * scale
                        scale /= 10
                    }
                    digits += 1
                    index += 1
                }
                guard digits > 0 else { return nil }
            }
        }
        guard index < bytes.count else { return nil }
        var offsetSeconds = 0
        if bytes[index] == 90 {
            index += 1
        } else if bytes[index] == 43 || bytes[index] == 45 {
            let sign = bytes[index] == 45 ? -1 : 1
            guard let offsetHour = number((index + 1)..<(index + 3)), offsetHour <= 14 else { return nil }
            index += 3
            var offsetMinute = 0
            if index < bytes.count, bytes[index] == 58 { index += 1 }
            if index < bytes.count {
                guard let parsed = number(index..<(index + 2)), parsed < 60 else { return nil }
                offsetMinute = parsed
                index += 2
            }
            offsetSeconds = sign * (offsetHour * 3600 + offsetMinute * 60)
        } else {
            return nil
        }
        guard index == bytes.count else { return nil }
        let shiftedYear = month <= 2 ? year - 1 : year
        let era = (shiftedYear >= 0 ? shiftedYear : shiftedYear - 399) / 400
        let yearOfEra = shiftedYear - era * 400
        let dayOfYear = (153 * (month > 2 ? month - 3 : month + 9) + 2) / 5 + day - 1
        let dayOfEra = yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear
        let days = era * 146097 + dayOfEra - 719468
        let epoch = Double(days) * 86400
            + Double(hour * 3600 + minute * 60 + second - offsetSeconds) + fraction
        return Date(timeIntervalSince1970: epoch)
    }

    private static let fallbackLock = NSLock()
    private static let fallbackFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        return formatter
    }()

    private static func fallbackDate(_ text: String) -> Date? {
        fallbackLock.lock()
        defer { fallbackLock.unlock() }
        for pattern in ["yyyy-MM-dd'T'HH:mm:ssXXXXX", "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXXXX",
                        "yyyy-MM-dd'T'HH:mmXXXXX", "yyyy-MM-dd'T'HH:mm:ss.SSSXXXXX"] {
            fallbackFormatter.dateFormat = pattern
            if let date = fallbackFormatter.date(from: text) { return date }
        }
        return nil
    }

    private static let clockLock = NSLock()
    private static let clockFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_GB")
        formatter.timeZone = israel
        formatter.dateFormat = "HH:mm"
        return formatter
    }()

    /// Clock time in Israel.
    public static func clock(_ date: Date?) -> String {
        guard let date else { return "–" }
        clockLock.lock()
        defer { clockLock.unlock() }
        return clockFormatter.string(from: date)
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
