/// Live smoke against the real supermarket2 API using the pilot's own
/// client + models. Run: dart run tool/live_smoke.dart
/// Gentle: 7 requests, same endpoints the Swift app uses.
import 'package:basket_map_flutter/api.dart';
import 'package:basket_map_flutter/cluster.dart';
import 'package:basket_map_flutter/models.dart';

Future<void> main() async {
  final api = BasketApi();
  Future<T> timed<T>(String name, Future<T> Function() f) async {
    final sw = Stopwatch()..start();
    final r = await f();
    print('$name ${sw.elapsedMilliseconds}ms');
    return r;
  }

  final o = await timed('overview', api.overview);
  print('  stores=${o.stores} towns=${o.towns} stale=${o.staleFeeds}');

  final he = await timed('search חלב', () => api.search('חלב'));
  final en = await timed('search milk', () => api.search('milk'));
  print('  he count=${he.count} en count=${en.count} '
      'first=${he.results.first.name} prices_as_of=${he.pricesAsOf}');

  final p = await timed(
      'product', () => api.product(he.results.first.barcode));
  print('  typical=${p.typical} min=${p.min} stores=${p.stores} '
      'cheapest=${p.cheapestBanner}/${p.cheapestCity} ${p.cheapestPrice}');

  final basket = await timed(
      'basket',
      () => api.basket([
            BasketLine(
                label: p.name ?? 'milk',
                qty: 1,
                barcodes: [int.parse(p.barcode)])
          ]));
  print('  typical_total=${basket.typicalTotal} '
      'compared=${basket.comparedStores} areas=${basket.areas.length} '
      'cheapest=${basket.stores.first.banner} ${basket.stores.first.address}');

  final towns = await timed('geo/areas', api.townShapes);
  final verts = towns.fold(0, (a, t) => a + t.vertexCount);
  print('  towns=${towns.length} vertices=$verts');

  final stores = await timed('map/stores', api.storePoints);
  final street = stores.points.where((s) => s.streetPin).length;
  final sw = Stopwatch()..start();
  final clusters = clusterStores(stores.points, 8);
  print('  stores=${stores.count} unplaced=${stores.unplaced} '
      'street_pins=$street town_pins=${stores.points.length - street} '
      'clusters@z8=${clusters.length} in ${sw.elapsedMilliseconds}ms');

  final deals = await timed('deals', () => api.deals(minOff: 35, limit: 4));
  print('  deals=${deals.count} grouped=${deals.grouped.length}');
}
