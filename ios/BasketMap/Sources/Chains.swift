import SwiftUI
import ZiondataKit

/// Staples index, chains and pipeline: the supermarket2 website pages
/// that were missing from the app. Same API, no new backend.

struct StaplesScreen: View {
    @Environment(Shop.self) private var shop
    @State private var minStores = 5
    @State private var index = Resource<StaplesIndex>()

    var body: some View {
        List {
            Section {
                Picker(tr("At least", "לפחות"), selection: $minStores) {
                    Text(tr("1 store", "חנות אחת")).tag(1)
                    Text(tr("5 stores", "5 חנויות")).tag(5)
                    Text(tr("20 stores", "20 חנויות")).tag(20)
                }
                .pickerStyle(.segmented)
            } footer: {
                Text(tr("16 staples against the national typical price. 100 is typical; lower is cheaper.",
                        "16 מצרכי יסוד מול המחיר הטיפוסי הארצי. 100 הוא טיפוסי; נמוך יותר זול יותר."))
            }
            if index.isLoading { ProgressView() }
            if let error = index.error { Text(error).foregroundStyle(Theme.amber) }
            ForEach(index.value?.rows ?? []) { row in
                HStack {
                    VStack(alignment: .leading) {
                        Text(row.banner).font(.headline)
                        Text([row.brand, row.stores.map { tr("\($0) stores", "\($0) חנויות") }]
                            .compactMap { $0 }.joined(separator: " · "))
                            .font(.caption).foregroundStyle(Theme.ink2)
                    }
                    Spacer()
                    if let value = row.index {
                        Text(String(format: "%.1f", value))
                            .font(.headline).monospacedDigit()
                            .foregroundStyle(value < 100 ? Theme.green : Theme.red)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
        .ziondataList()
        .safeAreaInset(edge: .bottom) { AsOfBar(asOf: index.asOf, cached: index.isCached) }
        .navigationTitle(tr("Staples index", "מדד מצרכי יסוד"))
        .task(id: minStores) {
            await index.load {
                try await shop.api.get("api/index", query: ["min_stores": "\(minStores)"], timeout: 120)
            }
        }
    }
}

struct ChainsScreen: View {
    @Environment(Shop.self) private var shop
    @State private var brands = Resource<Brands>()

    var body: some View {
        ResourceView(brands, retry: { Task { await load() } }) { value in
            List(value.brands) { brand in
                NavigationLink { ChainScreen(name: brand.brand) } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(brand.brand).font(.headline)
                            Text([brand.stores.map { tr("\($0) stores", "\($0) חנויות") },
                                  brand.cities.map { tr("\($0) towns", "\($0) יישובים") }]
                                .compactMap { $0 }.joined(separator: " · "))
                                .font(.caption).foregroundStyle(Theme.ink2)
                        }
                        Spacer()
                        Text(brand.live == true ? tr("live", "עדכני") : tr("behind", "מתעכב"))
                            .font(.caption)
                            .foregroundStyle(brand.live == true ? Theme.green : Theme.amber)
                    }
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: brands.asOf, cached: brands.isCached) }
        }
        .navigationTitle(tr("Chains", "רשתות"))
        .task { await load() }
    }

    private func load() async {
        await brands.load { try await shop.api.get("api/brands", timeout: 120) }
    }
}

struct ChainScreen: View {
    @Environment(Shop.self) private var shop
    let name: String
    @State private var detail = Resource<BrandDetail>()

    var body: some View {
        ResourceView(detail, retry: { Task { await load() } }) { value in
            List {
                Section {
                    LabeledContent(tr("Stores", "חנויות"), value: "\(value.stores)")
                    LabeledContent(tr("Banners", "מותגים"), value: "\(value.bannersCount)")
                    LabeledContent(tr("Towns", "יישובים"), value: "\(value.townsCount)")
                    LabeledContent(tr("Feed", "קובץ"),
                                   value: value.live == true ? tr("live", "עדכני") : tr("behind", "מתעכב"))
                }
                if !value.staplesIndex.isEmpty {
                    Section(tr("Staples index", "מדד מצרכי יסוד")) {
                        ForEach(value.staplesIndex) { row in
                            LabeledContent(row.banner,
                                           value: row.index.map { String(format: "%.1f", $0) } ?? "–")
                        }
                    }
                }
                Section(tr("Banners", "מותגים")) {
                    ForEach(Array(value.banners.enumerated()), id: \.offset) { _, banner in
                        LabeledContent(banner.banner,
                                       value: banner.stores.map { tr("\($0) stores", "\($0) חנויות") } ?? "")
                    }
                }
                ForEach(value.warnings ?? [], id: \.self) { warning in
                    Text(warning).font(.caption).foregroundStyle(Theme.amber)
                }
            }
            .ziondataList()
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: detail.asOf, cached: detail.isCached) }
        }
        .navigationTitle(name)
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
    }

    private func load() async {
        // Raw name: APIClient appends it as one path component, encoding once.
        let path = "api/brands/\(name)"
        await detail.load { try await shop.api.get(path, timeout: 120) }
    }
}

struct PipelineScreen: View {
    @Environment(Shop.self) private var shop
    @State private var pipeline = Resource<Pipeline>()

    var body: some View {
        ResourceView(pipeline, retry: { Task { await load() } }) { value in
            List {
                Section {
                    LabeledContent(tr("Status", "מצב"), value: value.status)
                    if let chains = value.totalChains {
                        LabeledContent(tr("Chains", "רשתות"), value: "\(chains)")
                    }
                    LabeledContent(tr("Feeds behind", "קבצים מתעכבים"), value: "\(value.stale.count)")
                } footer: {
                    Text(tr("A feed is behind when its price file is older than \(value.liveDays ?? 7) days.",
                            "קובץ מתעכב כשקובץ המחירים שלו ישן מ־\(value.liveDays ?? 7) ימים."))
                }
                if !value.stale.isEmpty {
                    Section(tr("Behind", "מתעכבים")) {
                        ForEach(Array(value.stale.enumerated()), id: \.offset) { _, feed in row(feed) }
                    }
                }
                Section(tr("All feeds", "כל הקבצים")) {
                    ForEach(Array(value.feeds.enumerated()), id: \.offset) { _, feed in row(feed) }
                }
                ForEach(value.timelineErrors ?? [], id: \.self) { error in
                    Text(error).font(.caption).foregroundStyle(Theme.amber)
                }
            }
            .ziondataList()
            .refreshable { await load() }
            .safeAreaInset(edge: .bottom) { AsOfBar(asOf: pipeline.asOf, cached: pipeline.isCached) }
        }
        .navigationTitle(tr("Pipeline", "צנרת"))
        .task { await load() }
    }

    private func row(_ feed: Pipeline.Feed) -> some View {
        HStack {
            Text(feed.banner ?? "–")
            Spacer()
            Text(feed.hours.map { tr("\(Int($0))h old", "בן \(Int($0)) שעות") } ?? tr("no file", "אין קובץ"))
                .font(.caption).foregroundStyle(Theme.ink2)
        }
    }

    private func load() async {
        await pipeline.load { try await shop.api.get("api/pipeline", timeout: 120) }
    }
}
