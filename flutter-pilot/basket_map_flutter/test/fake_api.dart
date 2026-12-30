import 'dart:convert';

import 'package:basket_map_flutter/api.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

/// Fixture transport: same shapes as the live server (sampled
/// 2026-12-30), trimmed. Widget/golden/Patrol tests never hit network.
BasketApi fakeApi({bool offline = false}) {
  final client = MockClient((request) async {
    if (offline) throw http.ClientException('offline');
    final path = request.url.path;
    Map<String, dynamic> body;
    if (path.endsWith('api/overview')) {
      body = {
        'chains': 34,
        'live_chains': 34,
        'stores': 2488,
        'towns': 280,
        'pipeline_status': 'healthy',
        'stale_feeds': 9,
      };
    } else if (path.endsWith('api/search')) {
      body = {
        'count': 241,
        'source': 'search',
        'prices_as_of': '2026-12-28T03:17:32+00:00',
        'results': [
          {
            'barcode': '7290116936291',
            'name': 'חלב תנובה 3% שומן 2 ליטר',
            'manufacturer': 'תנובה בע"מ',
            'stores': 1184,
            'typical': 14.7,
            'min': 12.3,
          },
          {
            'barcode': '7290000040974',
            'name': 'חלב תנובה קרטון',
            'manufacturer': 'תנובה בע"מ',
          },
        ],
      };
    } else if (path.contains('api/products/')) {
      body = {
        'barcode': '7290116936291',
        'name': 'חלב תנובה 3% שומן 2 ליטר',
        'manufacturer': 'תנובה בע"מ',
        'prices_as_of': '2026-12-28T18:51:59+00:00',
        'stats': {
          'typical': 14.7,
          'min': 12.3,
          'max': 14.9,
          'stores': 1184,
          'banners': 57,
        },
        'cheapest': {
          'banner': 'Rami Levy',
          'store': 'אילת',
          'city': 'Eilat',
          'price': 12.3,
        },
        'banners': [
          {
            'banner': 'Rami Levy',
            'stores': 96,
            'min': 12.3,
            'median': 14.4,
            'max': 14.9,
          },
        ],
      };
    } else if (path.endsWith('api/basket')) {
      body = {
        'typical_total': 14.7,
        'compared_stores': 1184,
        'eligible_stores': 1184,
        'prices_as_of': '2026-12-28T18:51:59+00:00',
        'stores': [
          {
            'store_id': 's1',
            'store_name': 'אילת',
            'banner': 'Rami Levy',
            'city': 'אילת',
            'city_en': 'Eilat',
            'address': 'הזגג 11',
            'est_total': 12.3,
            'carried': 1,
          },
          {
            'store_id': 's2',
            'store_name': 'מרכז',
            'banner': 'Shufersal',
            'city': 'תל אביב',
            'city_en': 'Tel Aviv',
            'address': null,
            'est_total': 14.4,
            'carried': 1,
          },
        ],
        'areas': [
          {'area_id': 'r1', 'city_en': 'Eilat', 'est_total': 12.3},
        ],
      };
    } else if (path.endsWith('api/deals')) {
      body = {
        'count': 2,
        'deals': [
          {
            'barcode': '1',
            'name': 'שמן זית 750 מ"ל',
            'price': 19.9,
            'typical': 34.9,
            'off': 43,
            'banner': 'Osher Ad',
            'city_en': 'Bnei Brak',
          },
        ],
      };
    } else if (path.endsWith('api/geo/areas')) {
      body = {
        'type': 'FeatureCollection',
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
                  [34.75, 31.89],
                  [34.83, 31.89],
                  [34.83, 31.95],
                  [34.75, 31.95],
                  [34.75, 31.89],
                ],
              ],
            },
          },
        ],
      };
    } else if (path.endsWith('api/map/areas')) {
      body = {
        'max': 14,
        'areas': [
          {'area_id': 'r1', 'stores': 14},
        ],
      };
    } else if (path.endsWith('api/map/stores')) {
      body = {
        'count': 2437,
        'unplaced': 51,
        'points': [
          {
            'id': 's1',
            'lat': 31.92,
            'lon': 34.79,
            'banner': 'Osher Ad',
            'store_name': 'נס ציונה',
            'address': 'החרש 5',
            'city': 'נס ציונה',
            'city_en': 'Nes Ziona',
            'area_id': 'r1',
            'pin': 'street',
          },
        ],
      };
    } else {
      return http.Response('{}', 404);
    }
    return http.Response.bytes(
      utf8.encode(jsonEncode(body)),
      200,
      headers: {'content-type': 'application/json; charset=utf-8'},
    );
  });
  return BasketApi(client: client);
}
