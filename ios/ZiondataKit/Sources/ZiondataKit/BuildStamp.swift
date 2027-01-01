import SwiftUI

/// What built this app, read from BuildStamp.plist in the bundle. The
/// plist is written by ios/scripts/build-stamp.sh in a Run Script phase.
/// A build without that phase, or without git, reads as "unstamped".
/// It never shows a commit that was not recorded.
public struct BuildStamp: Equatable, Sendable {
    public var commit: String
    /// "yes", "no" or "unknown".
    public var dirty: String
    /// "Debug", "Release" or "unknown".
    public var config: String
    public var date: String
    public var version: String
    /// Git commit count, or empty when git was unavailable.
    public var build: String

    public init(commit: String, dirty: String, config: String,
                date: String, version: String, build: String) {
        self.commit = commit
        self.dirty = dirty
        self.config = config
        self.date = date
        self.version = version
        self.build = build
    }

    public static let unstamped = BuildStamp(
        commit: "unstamped", dirty: "unknown", config: "unknown",
        date: "unknown", version: "unknown", build: "")

    public var isStamped: Bool {
        !commit.isEmpty && commit != "unstamped"
    }

    /// The commit with a "-dirty" mark when the tree had local edits.
    public var commitText: String {
        dirty == "yes" ? commit + "-dirty" : commit
    }

    /// Text for the foot of the More screen. Unstamped builds say so.
    /// Example: "Build 0.1 (912), 1a2b3c4-dirty, Debug, 2026-12-31".
    public var displayText: String {
        guard isStamped else { return "unstamped" }
        let version = build.isEmpty ? self.version : "\(self.version) (\(build))"
        return "\(tr("Build", "בנייה")) \(version), \(commitText), \(config), \(date)"
    }

    /// Reads the stamp from the app bundle. A missing or unreadable plist is "unstamped".
    public static func current(bundle: Bundle = .main) -> BuildStamp {
        guard let url = bundle.url(forResource: "BuildStamp", withExtension: "plist"),
              let dict = NSDictionary(contentsOf: url) as? [String: String] else {
            return .unstamped
        }
        return BuildStamp(
            commit: dict["commit"] ?? "unstamped",
            dirty: dict["dirty"] ?? "unknown",
            config: dict["config"] ?? "unknown",
            date: dict["date"] ?? "unknown",
            version: dict["version"] ?? "unknown",
            build: dict["build"] ?? "")
    }
}

/// Foot of the More screen. Plain secondary text, not a control, so it
/// needs no 44pt target. The technical string stays left-to-right even in
/// Hebrew, so hashes and dates do not reorder.
public struct BuildStampFooter: View {
    let stamp: BuildStamp

    public init(stamp: BuildStamp = .current()) {
        self.stamp = stamp
    }

    public var body: some View {
        Text(stamp.displayText)
            .font(.footnote.monospaced())
            .foregroundStyle(Theme.ink2)
            .environment(\.layoutDirection, .leftToRight)
            .frame(maxWidth: .infinity, alignment: .center)
            .multilineTextAlignment(.center)
            .accessibilityLabel(stamp.isStamped
                                ? tr("Build \(stamp.version), commit \(stamp.commitText)", "בנייה \(stamp.version), קומיט \(stamp.commitText)")
                                : "unstamped")
    }
}
