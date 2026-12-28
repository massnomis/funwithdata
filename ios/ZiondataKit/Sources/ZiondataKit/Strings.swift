import Foundation
import SwiftUI

public enum AppLanguage {
    /// True when iOS picked Hebrew for this app (system or per-app language).
    /// Read once: the language cannot change while the app runs, and
    /// `tr` is called for every label on every render.
    public static let isHebrew: Bool = {
        let preferred = Bundle.main.preferredLocalizations.first ?? Locale.preferredLanguages.first ?? "en"
        return preferred.hasPrefix("he") || preferred.hasPrefix("iw")
    }()

    public static var layoutDirection: LayoutDirection { isHebrew ? .rightToLeft : .leftToRight }
    public static var locale: Locale { Locale(identifier: isHebrew ? "he_IL" : "en_IL") }
}

/// English and Hebrew side by side at the place of use.
public func tr(_ english: String, _ hebrew: String) -> String {
    AppLanguage.isHebrew ? hebrew : english
}
