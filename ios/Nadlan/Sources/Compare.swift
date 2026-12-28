import SwiftUI
import ZiondataKit

/// Two towns side by side from the same bundled snapshot, as on the
/// full site's Compare view (which allows up to four). Every figure
/// keeps its gate: an unranked town shows its labelled figure and
/// sales count, never a rank, and changes stay hidden when either
/// year is unreliable.
struct CompareScreen: View {
    let snapshot: Snapshot
    let town: Town
    let other: Town
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack {
                        Text(town.name).font(.headline)
                        Spacer()
                        Text(other.name).font(.headline)
                    }
                    .accessibilityElement(children: .combine)
                    if let verdict {
                        Text(verdict).font(.footnote).foregroundStyle(Theme.ink2)
                    }
                }
                Section(tr("Median, \(snapshot.meta.latestFullYear) unless labelled",
                           "חציון, \(snapshot.meta.latestFullYear) אלא אם מסומן אחרת")) {
                    row(tr("Price per m²", "מחיר למ\"ר"), Fmt.ppm(town.ppm), Fmt.ppm(other.ppm))
                    row(tr("Median sale price", "מחיר מכירה חציוני"), Fmt.ils(town.price), Fmt.ils(other.price))
                    row(tr("Typical size sold", "גודל טיפוסי שנמכר"), Fmt.area(town.area), Fmt.area(other.area))
                    row(tr("Clean sales", "מכירות נקיות"),
                        Fmt.count(town.cleanSales), Fmt.count(other.cleanSales))
                    row(tr("Figure year", "שנת הנתון"), String(town.ppmYear), String(other.ppmYear))
                    row(tr("Rank by ₪/m²", "מקום לפי ₪/מ\"ר"), rankText(town), rankText(other))
                    row(tr("Change, 1 year", "שינוי, שנה"),
                        Fmt.pct(snapshot.change1y(of: town)), Fmt.pct(snapshot.change1y(of: other)))
                    row(tr("Change, 5 years", "שינוי, 5 שנים"),
                        Fmt.pct(snapshot.change5y(of: town)), Fmt.pct(snapshot.change5y(of: other)))
                    row(tr("\(snapshot.meta.ytdYear) so far", "\(snapshot.meta.ytdYear) עד כה"),
                        Fmt.ppm(snapshot.ytdPpm(of: town)), Fmt.ppm(snapshot.ytdPpm(of: other)))
                    row(tr("Neighbourhoods with figures", "שכונות עם נתון"),
                        hoodText(town), hoodText(other))
                    row(tr("Average rent a month", "שכירות ממוצעת לחודש"),
                        Fmt.ils(snapshot.rent(of: town)?.rent),
                        Fmt.ils(snapshot.rent(of: other)?.rent))
                    row(tr("Rental yield", "תשואת שכירות"),
                        yieldText(town), yieldText(other))
                }
                Section(tr("Same flat, both towns", "אותה דירה, שני היישובים")) {
                    row(tr("Estimate, 90 m²", "הערכה, 90 מ\"ר"),
                        estimateText(town), estimateText(other))
                    Text(tr("Rough estimate from each town's median ₪/m² (national median where a town has too few sales), scaled for size. Records to \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). Not an appraisal.",
                            "הערכה גסה מה־₪/מ\"ר החציוני של כל יישוב (חציון ארצי כשליישוב מעט מדי מכירות), מותאמת לגודל. עסקאות עד \(Fmt.dealsThrough(snapshot.meta.dealsThrough)). לא שמאות."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
            .navigationTitle(tr("Compare towns", "השוואת יישובים"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(tr("Close", "סגירה")) { dismiss() }
                }
            }
        }
    }

    private func row(_ label: String, _ a: String, _ b: String) -> some View {
        HStack(spacing: 10) {
            Text(label).foregroundStyle(Theme.ink2)
            Spacer()
            Text(a).monospacedDigit()
            Text(b).monospacedDigit().foregroundStyle(Color(hex: 0x5FB3AD))
        }
        .font(.subheadline)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(label): \(town.name) \(a), \(other.name) \(b)")
    }

    private var verdict: String? {
        guard let a = town.ppm, let b = other.ppm, a > 0, b > 0,
              snapshot.passesGate(town), snapshot.passesGate(other),
              !town.largeHomes, !other.largeHomes else { return nil }
        let (dearer, cheaper, ratio) = a >= b
            ? (town.name, other.name, a / b) : (other.name, town.name, b / a)
        let pct = Fmt.pct((ratio - 1) * 100)
        return tr("\(dearer) is \(pct) dearer per m² than \(cheaper) in \(snapshot.meta.latestFullYear).",
                  "\(dearer) יקר ב־\(pct) למ\"ר מ\(cheaper) ב־\(snapshot.meta.latestFullYear).")
    }

    private func rankText(_ t: Town) -> String {
        guard let position = snapshot.ppmRank(of: t) else {
            return tr("unranked", "לא מדורג")
        }
        return "\(position.rank) / \(position.of)"
    }

    private func yieldText(_ t: Town) -> String {
        guard let yield = snapshot.rent(of: t)?.yield else { return "–" }
        return MapMetric.yield.format(yield)
    }

    private func hoodText(_ t: Town) -> String {
        let hoods = snapshot.hoods(of: t)
        guard !hoods.isEmpty else { return "–" }
        return "\(hoods.filter { $0.headlinePpm != nil }.count) / \(hoods.count)"
    }

    private func estimateText(_ t: Town) -> String {
        guard let estimate = Estimate.make(snapshot: snapshot, town: t,
                                           area: 90, builtYear: nil, isNew: false)
        else { return "–" }
        return Fmt.ils(estimate.mid) + (estimate.usesTown ? "" : tr(" (national)", " (ארצי)"))
    }
}
