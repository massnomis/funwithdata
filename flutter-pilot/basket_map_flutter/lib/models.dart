/// Defensive decoding for supermarket2 API answers. The server sometimes
/// sends numbers as text, omits fields on older answers, or sends null
/// where a list is expected; every model tolerates that instead of
/// crashing the screen (same rule as the Swift app's Flex* types).
library;

double? asDouble(Object? v) => switch (v) {
  num n => n.toDouble(),
  String s => double.tryParse(s),
  _ => null,
};

int? asInt(Object? v) => switch (v) {
  num n => n.toInt(),
  String s => int.tryParse(s) ?? double.tryParse(s)?.toInt(),
  _ => null,
};

String? asString(Object? v) => switch (v) {
  String s => s.isEmpty ? null : s,
  num n => n.toString(),
  _ => null,
};

List<Map<String, dynamic>> asMapList(Object? v) => v is List
    ? v.whereType<Map>().map((e) => e.cast<String, dynamic>()).toList()
    : const [];

class Overview {
  const Overview({
    required this.chains,
    required this.liveChains,
    required this.stores,
    required this.towns,
    required this.pipelineStatus,
    required this.staleFeeds,
    this.newestFile,
  });
  final int chains, liveChains, stores, towns, staleFeeds;
  final String pipelineStatus;
  final String? newestFile;
  factory Overview.fromJson(Map<String, dynamic> j) => Overview(
    chains: asInt(j['chains']) ?? 0,
    liveChains: asInt(j['live_chains']) ?? 0,
    stores: asInt(j['stores']) ?? 0,
    towns: asInt(j['towns']) ?? 0,
    pipelineStatus: asString(j['pipeline_status']) ?? 'unknown',
    staleFeeds: asInt(j['stale_feeds']) ?? 0,
    newestFile: asString(j['newest_file']),
  );
}

class SearchItem {
  const SearchItem({
    required this.barcode,
    required this.name,
    this.manufacturer,
    this.stores,
    this.typical,
    this.min,
  });
  final String barcode, name;
  final String? manufacturer;
  final int? stores;
  final double? typical, min;
  factory SearchItem.fromJson(Map<String, dynamic> j) => SearchItem(
    barcode: asString(j['barcode']) ?? '',
    name: asString(j['name']) ?? '',
    manufacturer: asString(j['manufacturer']),
    stores: asInt(j['stores']),
    typical: asDouble(j['typical']),
    min: asDouble(j['min']),
  );
}

class SearchResult {
  const SearchResult({
    required this.count,
    required this.results,
    this.state,
    this.source,
    this.note,
    this.pricesAsOf,
    this.searchedAs,
  });
  final int count;
  final List<SearchItem> results;
  final String? state, source, note, pricesAsOf, searchedAs;
  bool get collecting => state == 'collecting';
  factory SearchResult.fromJson(Map<String, dynamic> j) => SearchResult(
    count: asInt(j['count']) ?? 0,
    results: asMapList(j['results']).map(SearchItem.fromJson).toList(),
    state: asString(j['state']),
    source: asString(j['source']),
    note: asString(j['note']),
    pricesAsOf: asString(j['prices_as_of']),
    searchedAs: asString(j['searched_as']),
  );
}

class Product {
  const Product({
    required this.barcode,
    this.state,
    this.name,
    this.manufacturer,
    this.pricesAsOf,
    this.typical,
    this.min,
    this.max,
    this.stores,
    this.bannersCount,
    this.cheapestBanner,
    this.cheapestStore,
    this.cheapestCity,
    this.cheapestPrice,
    this.banners = const [],
    this.source,
    this.note,
  });
  final String barcode;
  final String? state, name, manufacturer, pricesAsOf, source, note;
  final double? typical, min, max, cheapestPrice;
  final int? stores, bannersCount;
  final String? cheapestBanner, cheapestStore, cheapestCity;
  final List<ProductBanner> banners;
  bool get collecting => state == 'collecting';
  factory Product.fromJson(Map<String, dynamic> j) {
    final stats = (j['stats'] as Map?)?.cast<String, dynamic>() ?? const {};
    final cheap = (j['cheapest'] as Map?)?.cast<String, dynamic>() ?? const {};
    return Product(
      barcode: asString(j['barcode']) ?? '',
      state: asString(j['state']),
      name: asString(j['name']),
      manufacturer: asString(j['manufacturer']),
      pricesAsOf: asString(j['prices_as_of']),
      typical: asDouble(stats['typical']),
      min: asDouble(stats['min']),
      max: asDouble(stats['max']),
      stores: asInt(stats['stores']),
      bannersCount: asInt(stats['banners']),
      cheapestBanner: asString(cheap['banner']),
      cheapestStore: asString(cheap['store']),
      cheapestCity: asString(cheap['city']),
      cheapestPrice: asDouble(cheap['price']),
      banners: asMapList(j['banners']).map(ProductBanner.fromJson).toList(),
      source: asString(j['source']),
      note: asString(j['note']),
    );
  }
}

class ProductBanner {
  const ProductBanner({
    required this.banner,
    this.stores,
    this.min,
    this.median,
    this.max,
  });
  final String banner;
  final int? stores;
  final double? min, median, max;
  factory ProductBanner.fromJson(Map<String, dynamic> j) => ProductBanner(
    banner: asString(j['banner']) ?? '',
    stores: asInt(j['stores']),
    min: asDouble(j['min']),
    median: asDouble(j['median']),
    max: asDouble(j['max']),
  );
}

class BasketLine {
  BasketLine({required this.label, required this.qty, required this.barcodes});
  final String label;
  double qty;
  final List<int> barcodes;
  Map<String, dynamic> toJson() => {
    'kind': 'product',
    'label': label,
    'qty': qty,
    'barcodes': barcodes,
  };
}

class BasketStore {
  const BasketStore({
    required this.storeId,
    required this.storeName,
    required this.banner,
    this.cityEn,
    this.city,
    this.address,
    this.total,
    this.estTotal,
    this.carried,
    this.lat,
    this.lon,
  });
  final String storeId, storeName, banner;
  final String? cityEn, city, address;
  final double? total, estTotal, lat, lon;
  final int? carried;
  factory BasketStore.fromJson(Map<String, dynamic> j) => BasketStore(
    storeId: asString(j['store_id']) ?? '',
    storeName: asString(j['store_name']) ?? '',
    banner: asString(j['banner']) ?? '',
    cityEn: asString(j['city_en']),
    city: asString(j['city']),
    address: asString(j['address']),
    total: asDouble(j['total']),
    estTotal: asDouble(j['est_total']),
    carried: asInt(j['carried']),
    lat: asDouble(j['lat']),
    lon: asDouble(j['lon']),
  );
}

/// One town's cheapest eligible store, for shading town polygons.
class BasketArea {
  const BasketArea({
    required this.areaId,
    this.cityEn,
    this.city,
    this.banner,
    this.storeName,
    this.address,
    this.estTotal,
    this.carried,
    this.stores,
  });
  final String areaId;
  final String? cityEn, city, banner, storeName, address;
  final double? estTotal;
  final int? carried, stores;
  factory BasketArea.fromJson(Map<String, dynamic> j) => BasketArea(
    areaId: asString(j['area_id']) ?? '',
    cityEn: asString(j['city_en']),
    city: asString(j['city']),
    banner: asString(j['banner']),
    storeName: asString(j['store_name']),
    address: asString(j['address']),
    estTotal: asDouble(j['est_total']),
    carried: asInt(j['carried']),
    stores: asInt(j['stores']),
  );
}

class BasketAnswer {
  const BasketAnswer({
    required this.typicalTotal,
    required this.stores,
    this.areas = const [],
    this.comparedStores,
    this.eligibleStores,
    this.pricesAsOf,
  });
  final double typicalTotal;
  final List<BasketStore> stores;
  final List<BasketArea> areas;
  final int? comparedStores, eligibleStores;
  final String? pricesAsOf;
  factory BasketAnswer.fromJson(Map<String, dynamic> j) => BasketAnswer(
    typicalTotal: asDouble(j['typical_total']) ?? 0,
    stores: asMapList(j['stores']).map(BasketStore.fromJson).toList(),
    areas: asMapList(j['areas']).map(BasketArea.fromJson).toList(),
    comparedStores: asInt(j['compared_stores']),
    eligibleStores: asInt(j['eligible_stores']),
    pricesAsOf: asString(j['prices_as_of']),
  );
}

class StorePoint {
  const StorePoint({
    required this.id,
    required this.lat,
    required this.lon,
    required this.banner,
    this.storeName,
    this.address,
    this.city,
    this.cityEn,
    this.areaId,
    this.pin,
  });
  final String id, banner;
  final double lat, lon;
  final String? storeName, address, city, cityEn, areaId;

  /// "street": pin geocoded from the street address. "town": only the
  /// town is known. Shown honestly, never dressed up as exact.
  final String? pin;
  bool get streetPin => pin == 'street';
  factory StorePoint.fromJson(Map<String, dynamic> j) => StorePoint(
    id: asString(j['id']) ?? '',
    lat: asDouble(j['lat']) ?? 0,
    lon: asDouble(j['lon']) ?? 0,
    banner: asString(j['banner']) ?? '',
    storeName: asString(j['store_name']),
    address: asString(j['address']),
    city: asString(j['city']),
    cityEn: asString(j['city_en']),
    areaId: asString(j['area_id']),
    pin: asString(j['pin']),
  );
}

class StorePoints {
  const StorePoints({required this.count, required this.points, this.unplaced});
  final int count;
  final int? unplaced;
  final List<StorePoint> points;
  factory StorePoints.fromJson(Map<String, dynamic> j) => StorePoints(
    count: asInt(j['count']) ?? 0,
    unplaced: asInt(j['unplaced']),
    points: asMapList(j['points'])
        .map(StorePoint.fromJson)
        .where((p) => p.lat != 0 && p.lon != 0)
        .toList(),
  );
}

/// Town outline from /api/geo/areas (GeoJSON). Rings are [outer, holes...]
/// per polygon part; coordinates arrive as [lon, lat].
class TownShape {
  const TownShape({
    required this.areaId,
    required this.nameHe,
    required this.nameEn,
    required this.regional,
    required this.parts,
  });
  final String areaId, nameHe, nameEn;
  final bool regional;

  /// parts -> rings -> [lat, lon] pairs (converted once at decode).
  final List<List<List<(double, double)>>> parts;
  int get vertexCount =>
      parts.fold(0, (a, p) => a + p.fold(0, (b, r) => b + r.length));

  factory TownShape.fromFeature(Map<String, dynamic> f) {
    final props =
        (f['properties'] as Map?)?.cast<String, dynamic>() ?? const {};
    final geom = (f['geometry'] as Map?)?.cast<String, dynamic>() ?? const {};
    final coords = geom['coordinates'];
    List<List<(double, double)>> ringSet(Object? poly) => poly is List
        ? poly
              .whereType<List>()
              .map(
                (ring) => ring
                    .whereType<List>()
                    .where((c) => c.length >= 2)
                    .map(
                      (c) =>
                          ((c[1] as num).toDouble(), (c[0] as num).toDouble()),
                    )
                    .toList(),
              )
              .toList()
        : const [];
    final parts = switch (geom['type']) {
      'Polygon' => [ringSet(coords)],
      'MultiPolygon' =>
        coords is List
            ? coords.map(ringSet).toList()
            : <List<List<(double, double)>>>[],
      _ => <List<List<(double, double)>>>[],
    };
    return TownShape(
      areaId: asString(props['area_id']) ?? '',
      nameHe: asString(props['name_he']) ?? '',
      nameEn: asString(props['name_en']) ?? '',
      regional: props['regional'] == true,
      parts: parts.where((p) => p.isNotEmpty).toList(),
    );
  }
}

List<TownShape> parseTownShapes(Map<String, dynamic> geojson) =>
    asMapList(geojson['features']).map(TownShape.fromFeature).toList();

class Deal {
  const Deal({
    required this.name,
    required this.price,
    required this.off,
    required this.banner,
    this.barcode,
    this.nameEn,
    this.typical,
    this.storeName,
    this.cityEn,
    this.unit,
  });
  final String name, banner;
  final double price, off;
  final String? barcode, nameEn, storeName, cityEn, unit;
  final double? typical;
  factory Deal.fromJson(Map<String, dynamic> j) => Deal(
    barcode: asString(j['barcode']),
    name: asString(j['name']) ?? '',
    nameEn: asString(j['name_en']),
    price: asDouble(j['price']) ?? 0,
    typical: asDouble(j['typical']),
    off: asDouble(j['off']) ?? 0,
    banner: asString(j['banner']) ?? '',
    storeName: asString(j['store_name']),
    cityEn: asString(j['city_en']),
    unit: asString(j['unit']),
  );
}

class Deals {
  const Deals({required this.count, required this.deals});
  final int count;
  final List<Deal> deals;
  factory Deals.fromJson(Map<String, dynamic> j) => Deals(
    count: asInt(j['count']) ?? 0,
    deals: asMapList(j['deals']).map(Deal.fromJson).toList(),
  );

  /// Same barcode at five stores is one bargain with five places, not
  /// five rows (Swift DealGroup rule): deepest discount wins the row.
  List<(Deal, int)> get grouped {
    final order = <String>[];
    final best = <String, Deal>{};
    final counts = <String, int>{};
    for (final d in deals) {
      final key = d.barcode ?? d.name;
      if (!best.containsKey(key)) order.add(key);
      counts[key] = (counts[key] ?? 0) + 1;
      final cur = best[key];
      if (cur == null ||
          d.off > cur.off ||
          (d.off == cur.off && d.price < cur.price)) {
        best[key] = d;
      }
    }
    return [for (final k in order) (best[k]!, counts[k] ?? 1)];
  }
}
