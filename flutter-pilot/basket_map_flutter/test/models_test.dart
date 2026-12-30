import 'package:basket_map_flutter/cluster.dart';
import 'package:basket_map_flutter/format.dart';
import 'package:basket_map_flutter/models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('defensive decoding', () {
    test('numbers as text, missing fields, null lists', () {
      final r = SearchResult.fromJson({
        'count': '241',
        'results': [
          {'barcode': 7290116936291, 'name': 'חלב תנובה 3%', 'typical': '14.7'},
          {'name': 'no barcode'},
          'junk row',
        ],
        'prices_as_of': '2026-12-28T03:17:32+00:00',
      });
      expect(r.count, 241);
      expect(r.results.length, 2);
      expect(r.results.first.barcode, '7290116936291');
      expect(r.results.first.typical, 14.7);
    });

    test('collecting state and empty answer', () {
      expect(
        SearchResult.fromJson({'state': 'collecting', 'count': 0}).collecting,
        isTrue,
      );
      expect(BasketAnswer.fromJson({}).stores, isEmpty);
      expect(
        StorePoints.fromJson({'count': 2, 'points': null}).points,
        isEmpty,
      );
    });

    test('basket areas decode for choropleth', () {
      final a = BasketAnswer.fromJson({
        'typical_total': 14.7,
        'areas': [
          {'area_id': 'r1', 'est_total': '12.3', 'city_en': 'Eilat'},
        ],
        'stores': [
          {
            'store_id': 's1',
            'store_name': 'אילת',
            'banner': 'Rami Levy',
            'address': 'הזגג 11',
            'est_total': 12.3,
          },
        ],
      });
      expect(a.areas.single.estTotal, 12.3);
      expect(a.stores.single.address, 'הזגג 11');
    });

    test('deal grouping: one row per barcode, deepest discount wins', () {
      final d = Deals.fromJson({
        'count': 3,
        'deals': [
          {'barcode': '1', 'name': 'a', 'price': 5, 'off': 40, 'banner': 'X'},
          {'barcode': '1', 'name': 'a', 'price': 4, 'off': 50, 'banner': 'Y'},
          {'barcode': '2', 'name': 'b', 'price': 9, 'off': 35, 'banner': 'X'},
        ],
      });
      expect(d.grouped.length, 2);
      expect(d.grouped.first.$1.banner, 'Y');
      expect(d.grouped.first.$2, 2);
    });
  });

  group('town shapes', () {
    final geojson = {
      'features': [
        {
          'properties': {
            'area_id': 'r1',
            'name_he': 'נס ציונה',
            'name_en': 'Nes Ziona',
            'regional': false,
          },
          'geometry': {
            'type': 'Polygon',
            'coordinates': [
              [
                [34.7, 31.9],
                [34.8, 31.9],
                [34.8, 32.0],
                [34.7, 32.0],
                [34.7, 31.9],
              ],
              [
                [34.73, 31.93],
                [34.75, 31.93],
                [34.75, 31.95],
                [34.73, 31.95],
                [34.73, 31.93],
              ],
            ],
          },
        },
        {
          'properties': {
            'area_id': 'r2',
            'name_he': 'מועצה',
            'name_en': 'Council',
            'regional': true,
          },
          'geometry': {
            'type': 'MultiPolygon',
            'coordinates': [
              [
                [
                  [34.6, 31.8],
                  [34.9, 31.8],
                  [34.9, 32.1],
                  [34.6, 32.1],
                  [34.6, 31.8],
                ],
              ],
            ],
          },
        },
      ],
    };

    test('geojson lon/lat converts to lat/lon, holes kept', () {
      final towns = parseTownShapes(geojson);
      expect(towns.length, 2);
      expect(towns.first.parts.single.length, 2); // outer + hole
      expect(towns.first.parts.first.first.first, (31.9, 34.7));
    });

    test('tap hit-test: inside, hole excluded, smallest town wins', () {
      final towns = parseTownShapes(geojson);
      expect(townAt(31.98, 34.78, towns)?.areaId, 'r1');
      expect(townAt(31.94, 34.74, towns)?.areaId, 'r2'); // in r1's hole
      expect(townAt(30.0, 34.0, towns), isNull);
    });
  });

  group('clustering', () {
    StorePoint p(double lat, double lon) =>
        StorePoint(id: '$lat,$lon', lat: lat, lon: lon, banner: 'X');
    final points = [
      for (var i = 0; i < 100; i++) p(32.08 + i * 0.0003, 34.78 + i * 0.0003),
      p(31.77, 35.21), // Jerusalem
      p(29.55, 34.95), // Eilat
    ];

    test('country zoom collapses, street zoom separates', () {
      final country = clusterStores(points, 8);
      expect(country.length, lessThan(10));
      expect(country.fold(0, (a, c) => a + c.count), points.length);
      final street = clusterStores(points, 16);
      expect(street.length, greaterThan(50));
    });

    test('empty in, empty out', () {
      expect(clusterStores(const [], 8), isEmpty);
    });
  });

  group('honest labels', () {
    test('collected label ages in both languages, null stays null', () {
      final now = DateTime(2026, 12, 30, 12);
      expect(
        collectedLabel('2026-12-28T10:00:00', hebrew: false, now: now),
        contains('2 days ago'),
      );
      expect(
        collectedLabel('2026-12-30T08:00:00', hebrew: true, now: now),
        contains('היום'),
      );
      expect(collectedLabel(null, hebrew: true, now: now), isNull);
      expect(collectedLabel('not a date', hebrew: false, now: now), isNull);
    });

    test('ramp ends are green and red, flat range is mid', () {
      expect(rampColor(0) & 0x00FF00, greaterThan(0x009000));
      expect((rampColor(1) >> 16) & 0xFF, greaterThan(150));
      expect(rampT(5, 5, 5), 0.5);
    });
  });
}
