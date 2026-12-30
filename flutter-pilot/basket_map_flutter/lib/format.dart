/// Money and honest date labels. Prices are dated by when they were
/// collected (prices_as_of from the server), never by fetch time.
library;

String shekel(double? v) => v == null ? '—' : '₪${v.toStringAsFixed(2)}';

/// "Prices collected 28 Dec" / "מחירים נאספו 28 בדצמבר" style label.
/// Returns null when the server sent no date — the screen then says
/// the date is unknown instead of implying freshness.
String? collectedLabel(String? iso, {required bool hebrew, DateTime? now}) {
  if (iso == null) return null;
  final t = DateTime.tryParse(iso)?.toLocal();
  if (t == null) return null;
  final today = now ?? DateTime.now();
  final days = DateTime(
    today.year,
    today.month,
    today.day,
  ).difference(DateTime(t.year, t.month, t.day)).inDays;
  final date = '${t.day}/${t.month}/${t.year}';
  if (hebrew) {
    return switch (days) {
      0 => 'מחירים נאספו היום ($date)',
      1 => 'מחירים נאספו אתמול ($date)',
      _ => 'מחירים נאספו לפני $days ימים ($date)',
    };
  }
  return switch (days) {
    0 => 'Prices collected today ($date)',
    1 => 'Prices collected yesterday ($date)',
    _ => 'Prices collected $days days ago ($date)',
  };
}

/// Green (cheap / many) to red (dear / few) ramp position 0..1, the
/// solid green-to-red shading Samuel asked for across the family.
/// Returns an ARGB int so this stays pure Dart and unit-testable.
int rampColor(double t, {int alpha = 150}) {
  final x = t.clamp(0.0, 1.0);
  // green (46,160,67) -> yellow (230,200,60) -> red (200,50,45)
  final (r, g, b) = x < 0.5
      ? _lerp3((46, 160, 67), (230, 200, 60), x * 2)
      : _lerp3((230, 200, 60), (200, 50, 45), (x - 0.5) * 2);
  return (alpha << 24) | (r << 16) | (g << 8) | b;
}

(int, int, int) _lerp3((int, int, int) a, (int, int, int) b, double t) => (
  (a.$1 + (b.$1 - a.$1) * t).round(),
  (a.$2 + (b.$2 - a.$2) * t).round(),
  (a.$3 + (b.$3 - a.$3) * t).round(),
);

/// Normalised position of [value] between [lo] and [hi]; flat range
/// (all towns equal) shades mid-ramp instead of dividing by zero.
double rampT(double value, double lo, double hi) =>
    hi <= lo ? 0.5 : (value - lo) / (hi - lo);
