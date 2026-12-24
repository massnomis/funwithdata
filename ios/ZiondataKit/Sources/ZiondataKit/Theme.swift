import SwiftUI
import UIKit

/// The dark palette the ziondata.link sites use.
public enum Theme {
    public static let background = Color(hex: 0x0B0B0B)
    public static let surface = Color(hex: 0x161616)
    public static let surface2 = Color(hex: 0x1F1F1F)
    public static let line = Color(hex: 0x2C2C2C)
    public static let ink = Color(hex: 0xEFEFEF)
    public static let ink2 = Color(hex: 0xA6A6A6)
    public static let green = Color(hex: 0x4CCB7A)
    public static let amber = Color(hex: 0xE0AB48)
    public static let red = Color(hex: 0xFF6469)
    public static let gold = Color(hex: 0xE6C36A)
    public static let sky = Color(hex: 0x6EA8FF)
    public static let orange = Color(hex: 0xE76624)
    public static let grey = Color(hex: 0x8A8A8A)
}

extension Color {
    public init(hex: UInt32) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255, opacity: 1)
    }
}

extension View {
    /// Root styling of every app: dark, tinted, and right-to-left in Hebrew.
    public func ziondataStyle(accent: Color = Theme.green) -> some View {
        preferredColorScheme(.dark)
            .tint(accent)
            .environment(\.layoutDirection, AppLanguage.layoutDirection)
            .environment(\.locale, AppLanguage.locale)
    }

    /// Dark list background instead of the system grouped grey.
    public func ziondataList() -> some View {
        scrollContentBackground(.hidden).background(Theme.background)
    }
}
