import 'dart:math' as math;

import 'models.dart';

/// Grid clustering for store markers, pure Dart so it is unit-testable
/// on Linux and identical on iOS/Android. 2,437 stores: at country zoom
/// they collapse to a few dozen cells; at street zoom every store is its
/// own marker. Cell size halves per zoom level like slippy-map tiles.
class StoreCluster {
  const StoreCluster({
    required this.lat,
    required this.lon,
    required this.stores,
  });
  final double lat, lon;
  final List<StorePoint> stores;
  int get count => stores.length;
  bool get isSingle => stores.length == 1;
}

List<StoreCluster> clusterStores(List<StorePoint> points, double zoom) {
  if (points.isEmpty) return const [];
  // ~0.35 degrees at z7 (country), halving each level; z13+ singles.
  final cell = 0.35 / math.pow(2, (zoom - 7).clamp(0, 12));
  final buckets = <(int, int), List<StorePoint>>{};
  for (final p in points) {
    final key = ((p.lat / cell).floor(), (p.lon / cell).floor());
    buckets.putIfAbsent(key, () => []).add(p);
  }
  return [
    for (final stores in buckets.values)
      StoreCluster(
        lat: stores.fold(0.0, (a, s) => a + s.lat) / stores.length,
        lon: stores.fold(0.0, (a, s) => a + s.lon) / stores.length,
        stores: stores,
      ),
  ];
}

/// Point-in-polygon for town tap hit-testing (ray casting, holes
/// excluded). Smallest matching town wins, as in the Swift kit, so a
/// town inside a regional council outline still selects the town.
bool pointInRing(double lat, double lon, List<(double, double)> ring) {
  var inside = false;
  for (var i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    final (yi, xi) = ring[i];
    final (yj, xj) = ring[j];
    if ((yi > lat) != (yj > lat) &&
        lon < (xj - xi) * (lat - yi) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

bool pointInTown(double lat, double lon, TownShape town) {
  for (final part in town.parts) {
    if (part.isEmpty || !pointInRing(lat, lon, part.first)) continue;
    final inHole = part.skip(1).any((hole) => pointInRing(lat, lon, hole));
    if (!inHole) return true;
  }
  return false;
}

/// Approximate polygon area (shoelace on outer rings, square degrees).
double townArea(TownShape town) {
  var area = 0.0;
  for (final part in town.parts) {
    if (part.isEmpty) continue;
    final ring = part.first;
    var sum = 0.0;
    for (var i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      sum += (ring[j].$2 + ring[i].$2) * (ring[j].$1 - ring[i].$1);
    }
    area += sum.abs() / 2;
  }
  return area;
}

TownShape? townAt(double lat, double lon, List<TownShape> towns) {
  TownShape? best;
  var bestArea = double.infinity;
  for (final t in towns) {
    if (!pointInTown(lat, lon, t)) continue;
    final a = townArea(t);
    if (a < bestArea) {
      best = t;
      bestArea = a;
    }
  }
  return best;
}
