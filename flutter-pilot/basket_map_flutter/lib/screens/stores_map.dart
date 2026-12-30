import 'package:material_ui/material_ui.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:latlong2/latlong.dart';

import '../app.dart';
import '../cluster.dart';
import '../format.dart';
import '../models.dart';

/// Stores map: town polygons shaded by store count (green = many,
/// red = few, grey = no figure), store markers grid-clustered by zoom,
/// tap a town for its stores. Tiles: OpenStreetMap raster, attributed,
/// no key and no billing. flutter_map is pure Dart, so this screen
/// widget-tests on Linux; MapLibre stays the candidate if Bus2's live
/// map ever needs native GL.
class StoresMapScreen extends StatefulWidget {
  const StoresMapScreen({super.key, required this.shop});
  final Shop shop;
  @override
  State<StoresMapScreen> createState() => _StoresMapScreenState();
}

class _MapData {
  const _MapData(this.towns, this.counts, this.stores);
  final List<TownShape> towns;
  final Map<String, int> counts;
  final StorePoints stores;
}

class _StoresMapScreenState extends State<StoresMapScreen> {
  late Future<_MapData> _future = _load();
  double _zoom = 8;
  TownShape? _picked;

  Future<_MapData> _load() async {
    final api = widget.shop.api;
    final towns = await api.townShapes();
    final counts = await api.areaStoreCounts();
    final stores = await api.storePoints();
    return _MapData(towns, counts, stores);
  }

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    return FutureBuilder<_MapData>(
      future: _future,
      builder: (context, snap) => AsyncBody(
        shop: shop,
        snapshot: snap,
        onRetry: () => setState(() {
          _future = _load();
        }),
        builder: (data) {
          final maxCount = data.counts.values.fold(0, (a, b) => a > b ? a : b);
          final clusters = clusterStores(data.stores.points, _zoom);
          return Stack(
            children: [
              FlutterMap(
                options: MapOptions(
                  initialCenter: const LatLng(31.9, 34.9),
                  initialZoom: 8,
                  minZoom: 7,
                  maxZoom: 17,
                  onPositionChanged: (camera, _) {
                    if ((camera.zoom - _zoom).abs() > 0.4) {
                      setState(() {
                        _zoom = camera.zoom;
                      });
                    }
                  },
                  onTap: (_, point) {
                    final town = townAt(
                      point.latitude,
                      point.longitude,
                      data.towns,
                    );
                    setState(() {
                      _picked = town;
                    });
                    if (town != null) _showTown(context, data, town);
                  },
                ),
                children: [
                  TileLayer(
                    urlTemplate:
                        'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
                    userAgentPackageName: 'link.ziondata.basketmap.flutter',
                  ),
                  PolygonLayer(
                    polygons: [
                      for (final town in data.towns)
                        for (final part in town.parts)
                          Polygon(
                            points: [
                              for (final (lat, lon) in part.first)
                                LatLng(lat, lon),
                            ],
                            holePointsList: [
                              for (final hole in part.skip(1))
                                [
                                  for (final (lat, lon) in hole)
                                    LatLng(lat, lon),
                                ],
                            ],
                            color: _shade(
                              data.counts[town.areaId],
                              maxCount,
                              picked: town.areaId == _picked?.areaId,
                            ),
                            borderColor: Colors.white54,
                            borderStrokeWidth: 0.7,
                          ),
                    ],
                  ),
                  MarkerLayer(
                    markers: [
                      for (final c in clusters)
                        Marker(
                          point: LatLng(c.lat, c.lon),
                          width: c.isSingle ? 14 : 34,
                          height: c.isSingle ? 14 : 34,
                          child: c.isSingle
                              ? GestureDetector(
                                  onTap: () =>
                                      _showStore(context, c.stores.first),
                                  child: const Icon(
                                    Icons.store,
                                    size: 14,
                                    color: Colors.amber,
                                  ),
                                )
                              : Container(
                                  decoration: const BoxDecoration(
                                    shape: BoxShape.circle,
                                    color: Color(0xCC1F2937),
                                  ),
                                  alignment: Alignment.center,
                                  child: Text(
                                    '${c.count}',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontSize: 12,
                                    ),
                                  ),
                                ),
                        ),
                    ],
                  ),
                ],
              ),
              const PositionedDirectional(
                end: 8,
                bottom: 8,
                child: DecoratedBox(
                  decoration: BoxDecoration(color: Color(0xAA000000)),
                  child: Padding(
                    padding: EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                    child: Text(
                      '© OpenStreetMap contributors',
                      style: TextStyle(fontSize: 11, color: Colors.white),
                    ),
                  ),
                ),
              ),
              PositionedDirectional(
                start: 12,
                top: 12,
                child: Card(
                  child: Padding(
                    padding: const EdgeInsets.all(10),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          shop.tr(
                            'Towns shaded by store count',
                            'יישובים מוצללים לפי מספר חנויות',
                          ),
                        ),
                        Text(
                          shop.tr(
                            '${data.stores.count} stores · ${data.stores.unplaced ?? 0} unplaced, counted not pinned',
                            '${data.stores.count} חנויות · ${data.stores.unplaced ?? 0} ללא מיקום, נספרות ולא מסומנות',
                          ),
                        ),
                        const SizedBox(height: 6),
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            _swatch(rampColor(0)),
                            Text(' ${shop.tr('many', 'הרבה')}  '),
                            _swatch(rampColor(1)),
                            Text(' ${shop.tr('few', 'מעט')}  '),
                            _swatch(0x669E9E9E),
                            Text(' ${shop.tr('no figure', 'אין נתון')}'),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _swatch(int argb) =>
      Container(width: 14, height: 14, color: Color(argb));

  Color _shade(int? count, int maxCount, {required bool picked}) {
    if (count == null) return const Color(0x669E9E9E);
    // Many stores = green (t=0), few = red (t=1), sqrt so Tel Aviv
    // does not wash every other town red.
    final t = 1 - (maxCount == 0 ? 0.5 : _sqrt(count / maxCount));
    return Color(rampColor(t, alpha: picked ? 200 : 130));
  }

  double _sqrt(double x) {
    var guess = x;
    for (var i = 0; i < 8; i++) {
      guess = (guess + x / guess) / 2;
    }
    return x == 0 ? 0 : guess;
  }

  void _showTown(BuildContext context, _MapData data, TownShape town) {
    final shop = widget.shop;
    final stores = data.stores.points
        .where((s) => s.areaId == town.areaId)
        .toList();
    showModalBottomSheet<void>(
      context: context,
      builder: (context) => ListView(
        shrinkWrap: true,
        padding: const EdgeInsets.all(16),
        children: [
          Text(
            shop.hebrew ? town.nameHe : town.nameEn,
            style: Theme.of(context).textTheme.titleLarge,
          ),
          Text(
            shop.tr(
              '${stores.length} stores with a known town here',
              '${stores.length} חנויות עם יישוב ידוע כאן',
            ),
          ),
          for (final s in stores.take(30))
            ListTile(
              dense: true,
              title: Text('${s.banner} · ${s.storeName ?? ''}'),
              subtitle: Text(_storePlace(shop, s)),
              onTap: () => _showStore(context, s),
            ),
        ],
      ),
    );
  }

  void _showStore(BuildContext context, StorePoint s) {
    final shop = widget.shop;
    showModalBottomSheet<void>(
      context: context,
      builder: (context) => Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '${s.banner} · ${s.storeName ?? ''}',
              style: Theme.of(context).textTheme.titleLarge,
            ),
            Text(_storePlace(shop, s)),
            Text(
              s.streetPin
                  ? shop.tr('Pin: street address', 'סיכה: כתובת רחוב')
                  : shop.tr(
                      'Pin: town only — exact spot unknown',
                      'סיכה: יישוב בלבד — המיקום המדויק לא ידוע',
                    ),
            ),
          ],
        ),
      ),
    );
  }

  String _storePlace(Shop shop, StorePoint s) {
    final town = shop.hebrew ? s.city : s.cityEn;
    final parts = <String>[
      if (s.address != null && s.address!.trim().isNotEmpty) s.address!.trim(),
      if (town != null && town.trim().isNotEmpty) town.trim(),
    ];
    if (parts.isEmpty) return shop.tr('Address unknown', 'כתובת לא ידועה');
    if (s.address == null || s.address!.trim().isEmpty) {
      return '${parts.join(', ')} · ${shop.tr('street address unknown', 'כתובת רחוב לא ידועה')}';
    }
    return parts.join(', ');
  }
}
