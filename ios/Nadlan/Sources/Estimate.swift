import SwiftUI
import ZiondataKit

struct EstimateScreen: View {
    let snapshot: Snapshot
    var data: NadlanData?

    var body: some View {
        NavigationStack {
            if let town = defaultTown {
                EstimateForm(snapshot: snapshot, town: town,
                             sharedTownCode: data?.selectedTownCode,
                             followsSharedTown: true)
                    .navigationTitle(tr("Estimate a flat", "הערכת מחיר דירה"))
            } else {
                EmptyState(tr("No towns in the bundled data", "אין יישובים בנתונים בחבילה"),
                           symbol: "house")
            }
        }
    }

    /// The town last picked on the price map wins; otherwise
    /// Jerusalem, as on the website. Any town can be picked instead.
    /// Screenshot aid (debug builds): -estimateTown 652.
    private var defaultTown: Town? {
        Self.defaultTown(snapshot: snapshot,
                         launchCode: Launch.value("estimateTown").flatMap(Int.init),
                         sharedCode: data?.selectedTownCode)
    }

    static func defaultTown(snapshot: Snapshot, launchCode: Int?,
                            sharedCode: Int?) -> Town? {
        if let launchCode, let town = snapshot.byCode[launchCode] { return town }
        if let sharedCode, let town = snapshot.byCode[sharedCode] { return town }
        return snapshot.byCode[3000] ?? snapshot.ranked.first ?? snapshot.towns.first
    }
}

struct EstimateForm: View {
    let snapshot: Snapshot
    /// Town last picked on the price map; followed until the person
    /// picks a town here themselves.
    var sharedTownCode: Int?
    /// Only the Estimate tab follows the map; a form opened for one
    /// named town (town screen) stays on that town.
    var followsSharedTown = false
    @State private var town: Town
    @State private var pickedHere = false
    @State private var area = 80.0
    @State private var builtYearText = ""
    @State private var isNew = false
    @State private var picking = false

    init(snapshot: Snapshot, town: Town, sharedTownCode: Int? = nil,
         followsSharedTown: Bool = false) {
        self.snapshot = snapshot
        self.sharedTownCode = sharedTownCode
        self.followsSharedTown = followsSharedTown
        _town = State(initialValue: town)
        // Screenshot aids (debug builds): -area 400 -builtYear 1800 -isNew 1.
        if let area = Launch.value("area").flatMap(Double.init) {
            _area = State(initialValue: min(max(area, 20), 400))
        }
        if let builtYear = Launch.value("builtYear") {
            _builtYearText = State(initialValue: builtYear)
        }
        if Launch.value("isNew") != nil { _isNew = State(initialValue: true) }
    }

    var body: some View {
        List {
            // id: restart from the new town when the screen's town changes.
            TaxValuationSection(townCode: town.code).id(town.code)
            Section(tr("Another view: town median", "מבט נוסף: חציון היישוב")) {
                Text(tr("A rough figure from the \(usesTown ? "town's" : "national") median ₪/m² for \(snapshot.meta.latestFullYear), scaled for size, age and new builds with the price-model coefficients. It does not know the street, floor, condition, parking or balcony, so treat it as a starting point, not a valuation.",
                        "נתון גס מה־₪/מ\"ר החציוני ה\(usesTown ? "יישובי" : "ארצי") ל־\(snapshot.meta.latestFullYear), מותאם לגודל, גיל ובנייה חדשה לפי מקדמי מודל המחירים. הוא לא מכיר את הרחוב, הקומה, המצב, החניה או המרפסת — נקודת פתיחה, לא הערכת שווי."))
                    .font(.footnote).foregroundStyle(Theme.ink2)
                Button { picking = true } label: {
                    LabeledContent(tr("Town", "יישוב")) {
                        Text(town.name + (usesTown ? "" : tr(" (under \(Gate.townSales) sales)", " (מתחת ל־\(Gate.townSales) מכירות)")))
                    }
                }
                .foregroundStyle(Theme.ink)
                VStack(alignment: .leading) {
                    LabeledContent(tr("Size", "גודל"), value: Fmt.area(area))
                    Slider(value: $area, in: 20...400, step: 1)
                        .accessibilityLabel(tr("Size in square metres", "גודל במ\"ר"))
                }
                LabeledContent(tr("Year built (optional)", "שנת בנייה (לא חובה)")) {
                    TextField("1995", text: $builtYearText)
                        .keyboardType(.numberPad)
                        .multilineTextAlignment(.trailing)
                        .frame(width: 80)
                }
                if builtYearInput == .invalid {
                    Text(tr("Enter a year between 1900 and \(snapshot.meta.ytdYear), or leave it empty. No age adjustment is applied until then.",
                            "הזינו שנה בין 1900 ל־\(snapshot.meta.ytdYear), או השאירו ריק. עד אז לא מופעלת התאמת גיל."))
                        .font(.footnote).foregroundStyle(Theme.amber)
                        .accessibilityLabel(tr("Year built is not valid", "שנת הבנייה אינה תקינה"))
                }
                Toggle(tr("New or still under construction", "חדש או עדיין בבנייה"), isOn: $isNew)
            }
            if let estimate {
                Section(tr("Estimated sale price", "מחיר מכירה משוער")) {
                    Text(Fmt.ils(estimate.mid))
                        .font(.largeTitle.weight(.bold)).monospacedDigit()
                        .foregroundStyle(Color(hex: Ramp.accent))
                    Text(estimate.rangeIsTownPercentiles
                         ? tr("Middle half of sales for this town: \(Fmt.ils(estimate.low)) to \(Fmt.ils(estimate.high))",
                              "המחצית האמצעית של המכירות ביישוב: \(Fmt.ils(estimate.low)) עד \(Fmt.ils(estimate.high))")
                         : tr("Rough range around the estimate: \(Fmt.ils(estimate.low)) to \(Fmt.ils(estimate.high))",
                              "טווח גס סביב ההערכה: \(Fmt.ils(estimate.low)) עד \(Fmt.ils(estimate.high))"))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                    if town.largeHomes {
                        Text(tr("This is a “large homes” town: the typical sale is over 250 m², so its ₪/m² is not comparable with apartment towns and this estimate is especially rough for a flat.",
                                "זה יישוב של \"בתים גדולים\": המכירה הטיפוסית מעל 250 מ\"ר, ולכן ה־₪/מ\"ר שלו לא בר־השוואה ליישובי דירות וההערכה הזו גסה במיוחד לדירה."))
                            .font(.footnote).foregroundStyle(Theme.amber)
                    }
                    if !estimate.usesTown {
                        Text(tr("This town has fewer than \(Gate.townSales) clean sales in \(snapshot.meta.latestFullYear) (\(Fmt.count(town.cleanSales))), below the gate for its own price, so the national median is used instead. Treat this as very rough.",
                                "ביישוב הזה פחות מ־\(Gate.townSales) מכירות נקיות ב־\(snapshot.meta.latestFullYear) (\(Fmt.count(town.cleanSales))), מתחת לסף למחיר משלו, ולכן נעשה שימוש בחציון הארצי. זה גס מאוד."))
                            .font(.footnote).foregroundStyle(Theme.amber)
                    }
                }
                Section(tr("How the figure is made", "איך הנתון נבנה")) {
                    let co = snapshot.meta.hedonic.coefficients
                    Text(tr("Start from the \(estimate.usesTown ? "town" : "national") median of \(Fmt.ppm(estimate.basePpm)) (\(snapshot.meta.latestFullYear)), at a typical size of \(Fmt.area(estimate.typicalArea)).",
                            "מתחילים מהחציון ה\(estimate.usesTown ? "יישובי" : "ארצי") של \(Fmt.ppm(estimate.basePpm)) (\(snapshot.meta.latestFullYear)), בגודל טיפוסי של \(Fmt.area(estimate.typicalArea))."))
                    Text(tr("Size: price rises with area, roughly with elasticity \(co.areaElasticity). \(Fmt.area(area)) vs \(Fmt.area(estimate.typicalArea)) gives ×\(factor(estimate.areaFactor)).",
                            "גודל: המחיר עולה עם השטח, בערך בגמישות \(co.areaElasticity). \(Fmt.area(area)) מול \(Fmt.area(estimate.typicalArea)) נותן ×\(factor(estimate.areaFactor))."))
                    Text(ageText(coefficient: co.perDecadeOlderPct, factor: estimate.ageFactor))
                    Text(isNew
                         ? tr("New or under construction: \(co.newOrPlannedPct)% gives ×\(factor(estimate.newFactor)).",
                              "חדש או בבנייה: \(co.newOrPlannedPct)% נותן ×\(factor(estimate.newFactor)).")
                         : tr("New or under construction: not applied.", "חדש או בבנייה: לא הופעל."))
                    Text(estimate.rangeIsTownPercentiles
                         ? tr("Range: the town's 25th to 75th percentile of ₪/m² for \(snapshot.meta.latestFullYear).",
                              "טווח: האחוזון ה־25 עד ה־75 של ה־₪/מ\"ר ביישוב ל־\(snapshot.meta.latestFullYear).")
                         : tr("Range: a rough ×0.80 to ×1.25 around the estimate. This town has no gate-passing percentile range of its own in \(snapshot.meta.latestFullYear).",
                              "טווח: ×0.80 עד ×1.25 גס סביב ההערכה. ליישוב הזה אין טווח אחוזונים משלו שעובר את הסף ב־\(snapshot.meta.latestFullYear)."))
                    Text(tr("Price model R² \(snapshot.meta.hedonic.r2) on \(Fmt.count(Double(snapshot.meta.hedonic.nDeals))) sales (R² \(snapshot.meta.hedonic.r2From2022) using 2022 on). Associations from declared prices, not causes.",
                            "מודל המחירים R² \(snapshot.meta.hedonic.r2) על \(Fmt.count(Double(snapshot.meta.hedonic.nDeals))) מכירות (R² \(snapshot.meta.hedonic.r2From2022) מ־2022 והלאה). קשרים ממחירים מוצהרים, לא סיבות."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
        }
        .ziondataList()
        .onChange(of: sharedTownCode) { _, code in
            // Follow the map selection only until a town is picked
            // on this screen; never override that explicit choice.
            guard followsSharedTown, !pickedHere, let code, let shared = snapshot.byCode[code] else { return }
            town = shared
        }
        .environment(\.font, .subheadline)
        .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
        .sheet(isPresented: $picking) {
            TownPicker(snapshot: snapshot) { picked in
                town = picked
                pickedHere = true
                picking = false
            }
        }
    }

    private var usesTown: Bool { snapshot.passesGate(town) }

    private var builtYearInput: BuiltYearInput {
        BuiltYearInput.parse(builtYearText, latestYear: snapshot.meta.ytdYear)
    }

    private var builtYear: Int? { builtYearInput.year }

    private func ageText(coefficient: Double, factor ageFactor: Double) -> String {
        switch builtYearInput {
        case .none:
            return tr("Age: no build year given, so no age adjustment.",
                      "גיל: לא ניתנה שנת בנייה, ולכן אין התאמת גיל.")
        case .invalid:
            return tr("Age: the year entered is not between 1900 and \(snapshot.meta.ytdYear), so no age adjustment was applied. Fix the year above.",
                      "גיל: השנה שהוזנה אינה בין 1900 ל־\(snapshot.meta.ytdYear), ולכן לא הופעלה התאמת גיל. תקנו את השנה למעלה.")
        case .year:
            return tr("Age: \(coefficient)% per decade gives ×\(factor(ageFactor)).",
                      "גיל: \(coefficient)% לעשור נותן ×\(factor(ageFactor)).")
        }
    }

    private var estimate: Estimate? {
        Estimate.make(snapshot: snapshot, town: town, area: area, builtYear: builtYear, isNew: isNew)
    }

    private func factor(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(2)).locale(AppLanguage.locale))
    }
}

struct AboutScreen: View {
    let snapshot: Snapshot
    /// Pushed from More: the More stack owns navigation then.
    var embedded = false

    var body: some View {
        if embedded { content } else { NavigationStack { content } }
    }

    private var content: some View {
            List {
                Section(tr("The data", "הנתונים")) {
                    LabeledContent(tr("Deal records to", "עסקאות עד"),
                                   value: Fmt.dealsThrough(snapshot.meta.dealsThrough))
                    LabeledContent(tr("Latest full year", "השנה המלאה האחרונה"),
                                   value: String(snapshot.meta.latestFullYear))
                    if let days = Fmt.snapshotAgeDays(dealsThrough: snapshot.meta.dealsThrough) {
                        LabeledContent(tr("Snapshot age", "גיל תמונת־המצב"),
                                       value: tr("\(days) days", "\(days) ימים"))
                    }
                    LabeledContent(tr("Towns with prices", "יישובים עם מחירים"),
                                   value: Fmt.count(Double(snapshot.meta.townsWithPrices)))
                    LabeledContent(tr("At least 5 sales in \(snapshot.meta.latestFullYear)",
                                      "5 מכירות לפחות ב־\(snapshot.meta.latestFullYear)"),
                                   value: Fmt.count(Double(snapshot.meta.townsReliableFullYear)))
                    LabeledContent(tr("At least \(Gate.townSales) sales (ranked and coloured)",
                                      "\(Gate.townSales) מכירות לפחות (מדורגים וצבועים)"),
                                   value: Fmt.count(Double(snapshot.ranked.count)))
                    LabeledContent(tr("Below the gate, shown unranked",
                                      "מתחת לסף, מוצגים בלי דירוג"),
                                   value: Fmt.count(Double(snapshot.belowGate.count)))
                    Text(tr("Every sale is a deal record published by the Israel Tax Authority (gov.il), copied for public use by over.org.il, processed as on nadlan2.ziondata.link. This app bundles a snapshot of that site's static data; it does not fetch anything, so figures age until the app is updated.",
                            "כל מכירה היא רשומת עסקה שפרסמה רשות המסים (gov.il), הועתקה לשימוש ציבורי על ידי over.org.il, ועובדה כמו ב־nadlan2.ziondata.link. האפליקציה כוללת תמונת־מצב של הנתונים הסטטיים של האתר; היא לא מושכת נתונים, ולכן הנתונים מתיישנים עד עדכון האפליקציה."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
                Section(tr("Reliability rules", "כללי אמינות")) {
                    Text(tr("A town is ranked, coloured on the map and estimated from its own median only with at least \(Gate.townSales) clean sales in the year, as on nadlan.ziondata.link. Towns with 5–\(Gate.townSales - 1) sales stay visible, grey and unranked, with their figure and sales count labelled; under 5 sales there is no ranked figure at all. A room size needs at least \(Gate.roomSales) sales. Neighbourhood medians show from \(Hood.minSales) sales with the count always beside them, and the hood list sorts by sales, not price.",
                            "יישוב מדורג, צבוע במפה ומוערך מהחציון שלו רק עם \(Gate.townSales) מכירות נקיות לפחות בשנה, כמו ב־nadlan.ziondata.link. יישובים עם 5–\(Gate.townSales - 1) מכירות נשארים גלויים, אפורים ובלי דירוג, עם הנתון ומספר המכירות מסומנים; מתחת ל־5 מכירות אין נתון מדורג בכלל. גודל חדרים דורש \(Gate.roomSales) מכירות לפחות. חציוני שכונות מוצגים מ־\(Hood.minSales) מכירות עם המספר תמיד לידם, ורשימת השכונות ממוינת לפי מכירות, לא מחיר."))
                    Text(tr("A change percentage is shown only when both years behind it have at least \(Gate.townSales) clean sales. Five-year changes also need a similar typical home size, or the mix of homes sold — not prices — may be what changed. History lines are the one exception, as on the full site: they plot years with at least \(Gate.historySales) sales.",
                            "אחוז שינוי מוצג רק כששתי השנים שמאחוריו עם \(Gate.townSales) מכירות נקיות לפחות. שינוי חמש־שנתי דורש גם גודל דירה טיפוסי דומה, אחרת תמהיל הדירות שנמכרו — לא המחירים — הוא מה שהשתנה. קווי היסטוריה הם החריג היחיד, כמו באתר המלא: הם מציגים שנים עם \(Gate.historySales) מכירות לפחות."))
                    Text(tr("Rent is a Tax Authority average over the last 12 months in this snapshot, by room count where published; yield is published with it, period not stated; prices by rooms and recent quarters are plain medians from the same deal records. Map colours are solid green to red: cheaper green, dearest red; falling prices green, rising red; high rental yield green. Solid grey means no data — no gate-passing figure.",
                            "שכירות ותשואה הם ממוצעים של רשות המסים ב־12 החודשים האחרונים בנתונים אלה, לפי מספר חדרים היכן שפורסם; מחירים לפי חדרים ורבעונים אחרונים הם חציונים פשוטים מאותן רשומות עסקאות. צבעי המפה הם ירוק עד אדום מלא: זול ירוק, יקר אדום; ירידת מחירים ירוקה, עלייה אדומה; תשואת שכירות גבוהה ירוקה. אפור מלא פירושו אין נתונים — אין נתון שעובר את הסף."))
                    Text(tr("“Large homes” towns have a typical sale over 250 m², so their ₪/m² is not comparable with apartment towns. They are grey on the map and labelled in rankings.",
                            "ביישובי \"בתים גדולים\" המכירה הטיפוסית מעל 250 מ\"ר, ולכן ה־₪/מ\"ר שלהם לא בר־השוואה ליישובי דירות. הם אפורים במפה ומסומנים בדירוג."))
                    Text(tr("The \(snapshot.meta.ytdYear) figure covers the months so far and can move as more deals are recorded. It is shown only when the partial year itself has at least \(Gate.townSales) clean sales.",
                            "נתון \(snapshot.meta.ytdYear) מכסה את החודשים עד כה ויכול להשתנות כשיירשמו עוד עסקאות. הוא מוצג רק כשלשנה החלקית עצמה יש \(Gate.townSales) מכירות נקיות לפחות."))
                }
                Section(tr("The price model", "מודל המחירים")) {
                    ForEach(snapshot.meta.hedonic.plainLanguage, id: \.self) { line in
                        Text(line)
                    }
                    Text(snapshot.meta.hedonic.note).font(.footnote).foregroundStyle(Theme.ink2)
                }
                Section(tr("Sources and the websites", "מקורות והאתרים")) {
                    Text(tr("This app shows median ₪/m² by town. nadlan.ziondata.link shows average prices and rents by room count, neighbourhoods, recent sales and more, so its figures differ from these because the measures differ.",
                            "האפליקציה מראה ₪/מ\"ר חציוני לפי יישוב. nadlan.ziondata.link מראה מחירים ושכירויות ממוצעים לפי מספר חדרים, שכונות, מכירות אחרונות ועוד, ולכן הנתונים שם שונים — כי המדדים שונים."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                    Link(tr("Open nadlan.ziondata.link (full site)", "פתיחת nadlan.ziondata.link (האתר המלא)"),
                         destination: URL(string: "https://nadlan.ziondata.link")!)
                    Link(tr("Open nadlan2.ziondata.link (this app's data)", "פתיחת nadlan2.ziondata.link (נתוני האפליקציה)"),
                         destination: URL(string: "https://nadlan2.ziondata.link")!)
                    Link(tr("Israel Tax Authority deal records (nadlan.gov.il)",
                            "רשומות עסקאות של רשות המסים (nadlan.gov.il)"),
                         destination: URL(string: "https://nadlan.gov.il")!)
                    Link(tr("over.org.il (public copy of the records)", "over.org.il (עותק ציבורי של הרשומות)"),
                         destination: URL(string: "https://over.org.il")!)
                    Text(tr("Town outlines: Central Bureau of Statistics municipality boundaries. Neighbourhood outlines are drawn from parcel positions, as on nadlan2. Basemap: Apple Maps.",
                            "מתארי יישובים: גבולות רשויות מקומיות של הלשכה המרכזית לסטטיסטיקה. מתארי שכונות צוירו ממיקומי חלקות, כמו ב־nadlan2. מפת רקע: Apple Maps."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                    Text(tr("Not an appraisal. Check comparable sales before deciding anything.",
                            "לא שמאות. בדקו מכירות דומות לפני כל החלטה."))
                        .font(.footnote).foregroundStyle(Theme.ink2)
                }
            }
            .ziondataList()
            .environment(\.font, .subheadline)
            .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
            .navigationTitle(tr("About the data", "אודות הנתונים"))
    }
}
