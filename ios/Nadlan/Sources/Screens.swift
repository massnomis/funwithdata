import SwiftUI
import ZiondataKit

struct MapScreen: View {
    let snapshot: Snapshot
    @AppStorage("coolMap") private var cool = true
    @State private var selected: Town?
    @State private var picking = false
    @State private var path: [Town] = []

    var body: some View {
        NavigationStack(path: $path) {
            ZStack(alignment: .top) {
                ZiondataMap(items: items, initial: MapArea(lat: 31.45, lon: 34.95, latSpan: 4.3, lonSpan: 2.5), cool: cool,
                            onSelect: { id in selected = snapshot.byCode[Int(id) ?? -1] })
                    .ignoresSafeArea(edges: .top)
                VStack(spacing: 8) {
                    HStack(spacing: 8) {
                        Button { picking = true } label: {
                            Label(tr("Find a town", "חיפוש יישוב"), systemImage: "magnifyingglass")
                        }
                        .buttonStyle(.borderedProminent)
                        Toggle(tr("Cool 3D", "תלת־ממד"), isOn: $cool)
                            .toggleStyle(.button)
                            .buttonStyle(.borderedProminent)
                            .tint(cool ? Color(hex: 0x5FB3AD) : Theme.surface2)
                            .accessibilityHint(tr("Pitched dark 3D at city zoom, flat at country zoom",
                                                  "מפה כהה מוטה בזום עירוני, שטוחה בזום ארצי"))
                    }
                    DealsThroughBar(snapshot: snapshot)
                    Spacer()
                    if let selected { selectedCard(selected) }
                    header
                    legend
                }
                .padding(.horizontal, 12)
                .padding(.bottom, 8)
            }
            .navigationTitle(tr("What homes sold for", "בכמה נמכרו בתים"))
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: Town.self) { TownScreen(snapshot: snapshot, town: $0) }
            .sheet(isPresented: $picking) {
                TownPicker(snapshot: snapshot) { town in
                    picking = false
                    path.append(town)
                }
            }
            .onAppear {
                // Screenshot aid: -town 5000 opens that town (debug builds).
                if path.isEmpty, let code = Launch.value("town").flatMap(Int.init),
                   let town = snapshot.byCode[code] {
                    path.append(town)
                }
            }
        }
    }

    private var header: some View {
        let national = snapshot.nationalLatest
        return HStack(spacing: 8) {
            StatTile(Fmt.ppm(national?.medianPpm),
                     tr("National median, \(snapshot.meta.latestFullYear)",
                        "חציון ארצי, \(snapshot.meta.latestFullYear)"))
            StatTile(Fmt.count(Double(snapshot.current.count)),
                     tr("Towns with a reliable \(snapshot.meta.latestFullYear) figure",
                        "יישובים עם נתון אמין ל־\(snapshot.meta.latestFullYear)"))
        }
    }

    private var items: [MapItem] {
        let scale = Ramp.scale(of: snapshot.current)
        return snapshot.current.compactMap { town in
            guard let lat = town.lat, let lon = town.lon, let ppm = town.ppm else { return nil }
            return MapItem(id: String(town.code), lat: lat, lon: lon,
                           title: town.name,
                           subtitle: Fmt.ppm(ppm) + " · " + tr("\(Fmt.count(town.cleanSales)) sales",
                                                                "\(Fmt.count(town.cleanSales)) מכירות")
                               + (town.largeHomes ? " · " + tr("large homes", "בתים גדולים") : ""),
                           symbol: "circle.fill",
                           color: town.largeHomes ? 0x8A8A8A : Ramp.color(ppm: ppm, scale: scale), size: 9)
        }
    }

    private func selectedCard(_ town: Town) -> some View {
        Button { path.append(town) } label: {
            VStack(alignment: .leading, spacing: 6) {
                TownRow(snapshot: snapshot, town: town)
                HStack(spacing: 20) {
                    ChangeChip(label: tr("1 year", "שנה"), value: snapshot.change1y(of: town))
                    ChangeChip(label: tr("5 years", "5 שנים"), value: snapshot.change5y(of: town))
                    Spacer()
                    Text(tr("Town details ›", "פרטי היישוב ›")).font(.subheadline)
                        .foregroundStyle(Color(hex: 0x5FB3AD))
                }
            }
            .padding(12)
            .background(Theme.surface.opacity(0.94), in: RoundedRectangle(cornerRadius: 14))
        }
        .foregroundStyle(Theme.ink)
        .accessibilityHint(tr("Opens the town screen", "פותח את מסך היישוב"))
    }

    private var legend: some View {
        let scale = Ramp.scale(of: snapshot.current)
        return HStack(spacing: 6) {
            Text(Fmt.ppm(scale.lo)).font(.caption2).monospacedDigit()
            LinearGradient(colors: Ramp.stops.map { Color(hex: $0) },
                           startPoint: .leading, endPoint: .trailing)
                .frame(height: 8)
                .clipShape(Capsule())
            Text(Fmt.ppm(scale.hi)).font(.caption2).monospacedDigit()
            Text(tr("· grey = large homes", "· אפור = בתים גדולים")).font(.caption2)
        }
        .foregroundStyle(Theme.ink2)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Colour scale: median price per square metre from \(Fmt.ppm(scale.lo)) to \(Fmt.ppm(scale.hi)). Grey marks large homes.",
                               "סולם צבעים: מחיר חציוני למ\"ר מ־\(Fmt.ppm(scale.lo)) עד \(Fmt.ppm(scale.hi)). אפור מסמן בתים גדולים."))
    }
}

enum Ranking: String, CaseIterable {
    case ppmHigh, ppmLow, price, rise1y, rise5y, sales

    var label: String {
        switch self {
        case .ppmHigh: return tr("₪/m², high first", "₪/מ\"ר, גבוה תחילה")
        case .ppmLow: return tr("₪/m², low first", "₪/מ\"ר, נמוך תחילה")
        case .price: return tr("Median price", "מחיר חציוני")
        case .rise1y: return tr("Rise, 1 year", "עלייה, שנה")
        case .rise5y: return tr("Rise, 5 years", "עלייה, 5 שנים")
        case .sales: return tr("Most sales", "הכי הרבה מכירות")
        }
    }
}

struct RankingsScreen: View {
    let snapshot: Snapshot
    @State private var ranking: Ranking = .ppmHigh
    @State private var district: String?
    @State private var query = ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker(tr("Sort by", "מיון לפי"), selection: $ranking) {
                        ForEach(Ranking.allCases, id: \.self) { Text($0.label).tag($0) }
                    }
                    Picker(tr("District", "מחוז"), selection: $district) {
                        Text(tr("All districts", "כל המחוזות")).tag(String?.none)
                        ForEach(districts, id: \.self) { Text($0).tag(String?.some($0)) }
                    }
                    Text(note).font(.footnote).foregroundStyle(Theme.ink2)
                }
                Section(tr("\(rows.count) towns", "\(rows.count) יישובים")) {
                    ForEach(Array(rows.enumerated()), id: \.element.id) { index, town in
                        NavigationLink(value: town) {
                            HStack(spacing: 10) {
                                TownRow(snapshot: snapshot, town: town, rank: index + 1)
                                if ranking == .rise1y || ranking == .rise5y {
                                    ChangeChip(label: ranking == .rise1y
                                               ? tr("1 year", "שנה") : tr("5 years", "5 שנים"),
                                               value: ranking == .rise1y
                                               ? snapshot.change1y(of: town) : snapshot.change5y(of: town))
                                }
                            }
                        }
                    }
                }
            }
            .ziondataList()
            .searchable(text: $query, prompt: tr("Town, in English or Hebrew", "יישוב, בעברית או באנגלית"))
            .safeAreaInset(edge: .bottom) { DealsThroughBar(snapshot: snapshot).padding(.bottom, 4) }
            .navigationTitle(tr("Rankings, \(snapshot.meta.latestFullYear)", "דירוג, \(snapshot.meta.latestFullYear)"))
            .navigationDestination(for: Town.self) { TownScreen(snapshot: snapshot, town: $0) }
        }
    }

    private var districts: [String] {
        Array(Set(snapshot.current.compactMap(\.districtName))).sorted()
    }

    private var note: String {
        var text = tr("Only towns with at least 5 clean sales in \(snapshot.meta.latestFullYear) are ranked. ",
                      "מדורגים רק יישובים עם 5 מכירות נקיות לפחות ב־\(snapshot.meta.latestFullYear). ")
        switch ranking {
        case .rise1y:
            text += tr("A one-year rise is ranked only when both years are reliable; towns without one sit below, unranked by change.",
                       "עלייה של שנה מדורגת רק כששתי השנים אמינות; יישובים בלי נתון כזה מופיעים מתחת, בלי דירוג שינוי.")
        case .rise5y:
            text += tr("A five-year rise is ranked only for comparable towns: 20+ sales in both years and a similar typical home size.",
                       "עלייה של חמש שנים מדורגת רק ליישובים בני־השוואה: 20+ מכירות בשתי השנים וגודל דירה טיפוסי דומה.")
        default:
            text += tr("“Large homes” towns have a typical sale over 250 m², so their ₪/m² is not comparable with apartment towns.",
                       "ביישובי \"בתים גדולים\" המכירה הטיפוסית מעל 250 מ\"ר, ולכן ה־₪/מ\"ר שלהם לא בר־השוואה ליישובי דירות.")
        }
        return text
    }

    private var rows: [Town] {
        var towns = snapshot.current.filter { district == nil || $0.districtName == district }
        if !query.isEmpty {
            towns = towns.filter { $0.he.contains(query) || ($0.en ?? "").localizedCaseInsensitiveContains(query) }
        }
        // Towns without a gated change sort below every town with one,
        // never as if their change were zero.
        func byChange(_ change: @escaping (Town) -> Double?) -> (Town, Town) -> Bool {
            { a, b in
                switch (change(a), change(b)) {
                case let (x?, y?): return x > y
                case (_?, nil): return true
                case (nil, _?): return false
                case (nil, nil): return (a.ppm ?? 0) > (b.ppm ?? 0)
                }
            }
        }
        switch ranking {
        case .ppmHigh: return towns.sorted { ($0.ppm ?? 0) > ($1.ppm ?? 0) }
        case .ppmLow: return towns.sorted { ($0.ppm ?? 0) < ($1.ppm ?? 0) }
        case .price: return towns.sorted { ($0.price ?? 0) > ($1.price ?? 0) }
        case .rise1y: return towns.sorted(by: byChange { snapshot.change1y(of: $0) })
        case .rise5y: return towns.sorted(by: byChange { snapshot.change5y(of: $0) })
        case .sales: return towns.sorted { ($0.cleanSales ?? 0) > ($1.cleanSales ?? 0) }
        }
    }
}
