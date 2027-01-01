import XCTest
@testable import ZiondataKit

final class BuildStampTests: XCTestCase {
    private func stamp(commit: String = "1a2b3c4", dirty: String = "no") -> BuildStamp {
        BuildStamp(commit: commit, dirty: dirty, config: "Debug",
                   date: "2026-12-31", version: "0.1", build: "912")
    }

    func testUnstampedSaysUnstampedAndNeverInventsACommit() {
        XCTAssertEqual(BuildStamp.unstamped.displayText, "unstamped")
        XCTAssertFalse(BuildStamp.unstamped.isStamped)
    }

    func testEmptyCommitIsUnstamped() {
        XCTAssertEqual(stamp(commit: "").displayText, "unstamped")
    }

    func testCleanStampShowsCommitWithoutDirtyMark() {
        let text = stamp().displayText
        XCTAssertTrue(text.contains("0.1 (912)"), text)
        XCTAssertTrue(text.contains("1a2b3c4"), text)
        XCTAssertFalse(text.contains("-dirty"), text)
        XCTAssertTrue(text.contains("Debug"), text)
        XCTAssertTrue(text.contains("2026-12-31"), text)
    }

    func testDirtyTreeIsMarked() {
        XCTAssertEqual(stamp(dirty: "yes").commitText, "1a2b3c4-dirty")
    }

    func testMissingBuildNumberOmitsParentheses() {
        var s = stamp()
        s.build = ""
        XCTAssertTrue(s.displayText.contains(" 0.1,"), s.displayText)
        XCTAssertFalse(s.displayText.contains("()"), s.displayText)
    }

    func testBundleWithoutPlistIsUnstamped() {
        // The test bundle has no BuildStamp.plist, so it must read as unstamped.
        XCTAssertEqual(BuildStamp.current(bundle: Bundle(for: BuildStampTests.self)), .unstamped)
    }
}
