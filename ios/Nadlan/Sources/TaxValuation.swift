import Foundation
import SwiftUI
import ZiondataKit

/// Statistical price estimate fitted on Tax Authority deal records.
/// Coefficients are the bundled `valuation.json`, a copy of the repo's
/// `shared/valuation.json`.
struct TaxValuation: Decodable, Sendable {
    struct Coefficients: Decodable, Sendable {
        let intercept: Double
        let lnSize: Double
        let rooms: Double
        let ageDecade: Double
        let yearTrend: Double
    }
    struct Fit: Decodable, Sendable {
        let n: Int
        let towns: Int
        let from: String
        let to: String
        let r2: Double
        let holdoutMedianAbsPctError: Double
        let source: String
    }
    struct DistrictEffect: Decodable, Sendable {
        let en: String
        let he: String
        let effect: Double
    }
    struct TownEffect: Decodable, Sendable, Identifiable {
        let code: Int
        let he: String
        let en: String
        let district: String
        /// Nil for smaller towns: they use their district effect instead.
        let effect: Double?
        var id: Int { code }
        var name: String { AppLanguage.isHebrew ? he : en }
    }
    struct Result: Equatable, Sendable {
        let mid: Double
        let low: Double
        let high: Double
        /// "town" when the town has its own effect, else "district".
        let basis: String
    }

    let referenceYear: Int
    let coefficients: Coefficients
    let rangeLogHalfWidth: Double
    let fit: Fit
    let districts: [DistrictEffect]
    let towns: [TownEffect]

    static func load(bundle: Bundle = .main) -> TaxValuation? {
        guard let url = bundle.url(forResource: "valuation", withExtension: "json"),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? APIClient.decoder().decode(TaxValuation.self, from: data)
    }

    /// Nil rather than a figure from bad input.
    func estimate(code: Int, size: Double, rooms: Double, built: Int) -> Result? {
        guard let town = towns.first(where: { $0.code == code }),
              (20...400).contains(size), (1...10).contains(rooms),
              (1900...2030).contains(built) else { return nil }
        let effect: Double
        let basis: String
        if let own = town.effect {
            effect = own
            basis = "town"
        } else if let district = districts.first(where: { $0.en == town.district }) {
            effect = district.effect
            basis = "district"
        } else {
            return nil
        }
        let age = Double(referenceYear - min(built, referenceYear)) / 10
        let mid = exp(coefficients.intercept + coefficients.lnSize * log(size)
                      + coefficients.rooms * rooms + coefficients.ageDecade * age
                      + coefficients.yearTrend * Double(referenceYear - 2025) + effect)
        let spread = exp(rangeLogHalfWidth)
        return Result(mid: mid, low: mid / spread, high: mid * spread, basis: basis)
    }
}

/// List section on the estimate screen; keeps its own inputs.
struct TaxValuationSection: View {
    private let model = TaxValuation.load()
    @State private var code: Int
    @State private var size = 80.0
    @State private var rooms = 3.0
    @State private var builtText = "2000"

    init(townCode: Int) {
        let known = TaxValuation.load()?.towns.contains { $0.code == townCode } ?? false
        _code = State(initialValue: known ? townCode : 5000)
    }

    var body: some View {
        if let model {
            Section(tr("Statistical estimate from recorded deals", "אומדן סטטיסטי מעסקאות רשומות")) {
                Text(tr("A statistical estimate from recorded deals, not an appraisal. It does not know the street, floor or condition.",
                        "אומדן סטטיסטי מעסקאות שנרשמו, לא שמאות. הוא לא יודע מה הרחוב, הקומה או מצב הדירה."))
                    .font(.footnote).foregroundStyle(Theme.ink2)
                Picker(tr("Town", "יישוב"), selection: $code) {
                    ForEach(model.towns) { Text($0.name).tag($0.code) }
                }
                VStack(alignment: .leading) {
                    LabeledContent(tr("Size", "גודל"), value: Fmt.area(size))
                    Slider(value: $size, in: 20...400, step: 1)
                        .accessibilityLabel(tr("Size in square metres", "גודל במ\"ר"))
                }
                Stepper(value: $rooms, in: 1...10, step: 0.5) {
                    LabeledContent(tr("Rooms", "חדרים"), value: rooms.formatted(.number.locale(AppLanguage.locale)))
                }
                LabeledContent(tr("Year built", "שנת בנייה")) {
                    TextField("2000", text: $builtText)
                        .keyboardType(.numberPad)
                        .multilineTextAlignment(.trailing)
                        .frame(width: 80)
                }
                if let got = model.estimate(code: code, size: size, rooms: rooms, built: Int(builtText) ?? 0) {
                    Text(Fmt.ils(rounded(got.mid)))
                        .font(.largeTitle.weight(.bold)).monospacedDigit()
                        .foregroundStyle(Color(hex: Ramp.accent))
                    Text(tr("Range: \(Fmt.ils(rounded(got.low))) to \(Fmt.ils(rounded(got.high)))",
                            "טווח: \(Fmt.ils(rounded(got.low))) עד \(Fmt.ils(rounded(got.high)))"))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                    if got.basis == "district" {
                        Text(tr("District-level estimate: this smaller town has no town effect of its own, so its district average is used.",
                                "אומדן ברמת מחוז: ליישוב הקטן הזה אין אפקט משלו, אז נעשה שימוש בממוצע המחוז."))
                            .font(.footnote).foregroundStyle(Theme.ink2)
                    }
                } else {
                    Text(tr("Enter a build year from 1900 to 2030.", "הזינו שנת בנייה בין 1900 ל־2030."))
                        .font(.footnote).foregroundStyle(Theme.amber)
                }
                Text(tr("Fitted on \(Fmt.count(Double(model.fit.n))) deals (\(model.fit.towns) towns with their own effect, district fallback for smaller towns), \(model.fit.from) to \(model.fit.to). R² \(model.fit.r2); on held-out sales the typical (median) miss was \(model.fit.holdoutMedianAbsPctError)%. Source: Tax Authority via nadlan.gov.il.",
                        "המודל נאמד על \(Fmt.count(Double(model.fit.n))) עסקאות (\(model.fit.towns) יישובים עם אפקט משלהם, וליישובים קטנים יותר ממוצע המחוז), מ־\(model.fit.from) עד \(model.fit.to). R² \(model.fit.r2); במכירות שלא שימשו לאמידה הסטייה החציונית הייתה \(model.fit.holdoutMedianAbsPctError)%. מקור: רשות המסים, דרך nadlan.gov.il."))
                    .font(.footnote).foregroundStyle(Theme.ink2)
            }
        }
    }

    private func rounded(_ value: Double) -> Double { (value / 1000).rounded() * 1000 }
}
