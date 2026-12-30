import 'dart:async';
import 'dart:convert';
import 'dart:io' show SocketException;

import 'package:http/http.dart' as http;

import 'models.dart';

/// Same backend as the Swift app: supermarket2.ziondata.link.
const apiBase = 'https://supermarket2.ziondata.link';

enum ApiErrorKind { offline, timeout, http, badBody }

class ApiException implements Exception {
  const ApiException(this.kind, [this.status]);
  final ApiErrorKind kind;
  final int? status;
  @override
  String toString() => 'ApiException($kind, $status)';
}

/// Thin client with an injectable transport so widget tests and Patrol
/// can run against fixtures instead of the live server.
class BasketApi {
  BasketApi({http.Client? client, this.base = apiBase})
    : _client = client ?? http.Client();
  final http.Client _client;
  final String base;

  Future<Map<String, dynamic>> _get(
    String path, {
    Map<String, String>? query,
    Duration timeout = const Duration(seconds: 60),
  }) async {
    final uri = Uri.parse('$base/$path').replace(queryParameters: query);
    try {
      final r = await _client.get(uri, headers: _headers).timeout(timeout);
      return _decode(r);
    } on TimeoutException {
      throw const ApiException(ApiErrorKind.timeout);
    } on SocketException {
      throw const ApiException(ApiErrorKind.offline);
    } on http.ClientException {
      throw const ApiException(ApiErrorKind.offline);
    }
  }

  Future<Map<String, dynamic>> _post(
    String path,
    Object body, {
    Duration timeout = const Duration(seconds: 90),
  }) async {
    try {
      final r = await _client
          .post(
            Uri.parse('$base/$path'),
            headers: {..._headers, 'Content-Type': 'application/json'},
            body: jsonEncode(body),
          )
          .timeout(timeout);
      return _decode(r);
    } on TimeoutException {
      throw const ApiException(ApiErrorKind.timeout);
    } on SocketException {
      throw const ApiException(ApiErrorKind.offline);
    } on http.ClientException {
      throw const ApiException(ApiErrorKind.offline);
    }
  }

  static const _headers = {'Accept': 'application/json'};

  Map<String, dynamic> _decode(http.Response r) {
    if (r.statusCode != 200) {
      throw ApiException(ApiErrorKind.http, r.statusCode);
    }
    try {
      final j = jsonDecode(utf8.decode(r.bodyBytes));
      if (j is Map) return j.cast<String, dynamic>();
    } on FormatException {
      // fall through
    }
    throw const ApiException(ApiErrorKind.badBody);
  }

  Future<Overview> overview() async =>
      Overview.fromJson(await _get('api/overview'));

  Future<SearchResult> search(String term, {int limit = 60}) async =>
      SearchResult.fromJson(
        await _get('api/search', query: {'q': term, 'limit': '$limit'}),
      );

  Future<Product> product(String barcode) async =>
      Product.fromJson(await _get('api/products/$barcode'));

  Future<BasketAnswer> basket(
    List<BasketLine> items, {
    String? area,
    int? hood,
  }) async => BasketAnswer.fromJson(
    await _post('api/basket', {
      'items': items.map((e) => e.toJson()).toList(),
      'area': ?area,
      'hood': ?hood,
    }),
  );

  Future<List<TownShape>> townShapes() async => parseTownShapes(
    await _get('api/geo/areas', timeout: const Duration(seconds: 120)),
  );

  Future<StorePoints> storePoints() async =>
      StorePoints.fromJson(await _get('api/map/stores'));

  /// area_id -> store count, for shading towns by store count.
  Future<Map<String, int>> areaStoreCounts() async {
    final j = await _get('api/map/areas');
    return {
      for (final a in asMapList(j['areas']))
        if (asString(a['area_id']) != null)
          asString(a['area_id'])!: asInt(a['stores']) ?? 0,
    };
  }

  Future<Deals> deals({int minOff = 30, int limit = 200}) async =>
      Deals.fromJson(
        await _get(
          'api/deals',
          query: {'min_off': '$minOff', 'limit': '$limit'},
        ),
      );
}
