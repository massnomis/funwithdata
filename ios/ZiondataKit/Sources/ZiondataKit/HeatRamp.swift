import Foundation
import SwiftUI

/// The one green→red heat ramp every ziondata app shades with
/// (Samuel, 2026-12-28): solid fill, no half-shading, so a shaded
/// area reads the same over any basemap and the legend swatch is
/// the colour on the map. `t` runs 0 (green, the "good / cheap /
/// fast / many" end) to 1 (red, the "dear / slow / few" end);
/// each caller documents which direction its metric runs:
///
/// - prices (Nadlan ₪/m², rent, Basket basket): cheaper green,
///   dearest red;
/// - price change: falling green, rising red;
/// - rental yield: high yield green, low yield red (inverted);
/// - Basket store count: more stores green, fewer red (inverted);
/// - Bus2 traffic speed: fast green, slow red (inverted in km/h).
///
/// No figure is never a ramp colour: it is solid `noData` grey,
/// and every legend says so in words ("grey = no data …"), so
/// colour is never the only carrier of the meaning.
public enum HeatRamp {
    /// Canonical stops, green to red.
    public static let stops: [UInt32] = [0x0F7A45, 0x8CC63F, 0xF2C14E, 0xEF8A4C, 0xD63B3B]
    /// Solid grey for "no data / not shown", always labelled.
    public static let noData: UInt32 = 0x8A8A8A
    /// Solid means solid: heat fills are fully opaque.
    public static let solidAlpha: Double = 1.0

    /// Interpolated ramp colour at `t` (clamped to 0...1).
    /// A non-finite `t` is no data, not a mid-ramp guess.
    public static func color(t: Double) -> UInt32 {
        guard t.isFinite else { return noData }
        let scaled = min(max(t, 0), 1) * Double(stops.count - 1)
        let i = min(stops.count - 2, Int(scaled))
        let f = scaled - Double(i)
        func channel(_ hex: UInt32, _ shift: UInt32) -> Double {
            Double((hex >> shift) & 0xFF)
        }
        var result: UInt32 = 0
        for shift in [UInt32(16), 8, 0] {
            let mixed = channel(stops[i], shift)
                + (channel(stops[i + 1], shift) - channel(stops[i], shift)) * f
            result |= UInt32(mixed.rounded()) << shift
        }
        return result
    }

    /// Where a value sits on a scale, 0 at `lo` and 1 at `hi`,
    /// clamped so outliers take the end colour instead of
    /// stretching the ramp. `inverted` flips the direction for
    /// metrics where high is green (yield, store count, speed).
    /// A degenerate scale puts everything mid-ramp; a non-finite
    /// value is NaN here and grey from `color`.
    public static func t(value: Double, scale: (lo: Double, hi: Double),
                         inverted: Bool = false) -> Double {
        guard value.isFinite else { return .nan }
        guard scale.hi > scale.lo else { return 0.5 }
        let raw = min(max((value - scale.lo) / (scale.hi - scale.lo), 0), 1)
        return inverted ? 1 - raw : raw
    }

    public static func color(value: Double, scale: (lo: Double, hi: Double),
                             inverted: Bool = false) -> UInt32 {
        color(t: t(value: value, scale: scale, inverted: inverted))
    }

    /// Legend swatches in low→high value order, sampled from the
    /// same ramp the shapes use, so the legend cannot drift from
    /// the shading it explains. Inverted metrics run red→green.
    public static func legendStops(inverted: Bool = false) -> [UInt32] {
        inverted ? Array(stops.reversed()) : stops
    }

    /// The colour domain for a set of values: the 5th–95th
    /// percentile, so a few extreme towns/streets do not wash out
    /// the rest (the OG nadlan domain). `diverging` (change)
    /// makes the domain symmetric about zero, so no change is
    /// always the middle stop. Nil when there is nothing finite
    /// to scale: show an empty state, never an invented legend.
    public static func scale(of values: [Double],
                             diverging: Bool = false) -> (lo: Double, hi: Double)? {
        let sorted = values.filter { $0.isFinite }.sorted()
        guard let first = sorted.first, let last = sorted.last else { return nil }
        guard sorted.count > 2 else {
            return diverging ? (-max(abs(first), abs(last)), max(abs(first), abs(last)))
                             : (first, last)
        }
        func quantile(_ p: Double) -> Double {
            // Linear interpolation, as pandas' quantile does in OG.
            let position = p * Double(sorted.count - 1)
            let lower = Int(position)
            let fraction = position - Double(lower)
            guard lower + 1 < sorted.count else { return sorted[lower] }
            return sorted[lower] + (sorted[lower + 1] - sorted[lower]) * fraction
        }
        if diverging {
            let bound = max(abs(quantile(0.05)), abs(quantile(0.95)))
            return bound > 0 ? (-bound, bound) : (-1, 1)
        }
        return (quantile(0.05), quantile(0.95))
    }
}

extension MapShapeStyle {
    /// Solid heat fill at `t` on the canonical ramp, thin white
    /// edge so neighbouring areas stay separable at full opacity.
    public static func heat(t: Double, lineWidth: Double = 0.6,
                            selectedStroke: UInt32? = 0xFFFFFF) -> MapShapeStyle {
        MapShapeStyle(fill: HeatRamp.color(t: t), fillAlpha: HeatRamp.solidAlpha,
                      stroke: 0xFFFFFF, strokeAlpha: 0.8, lineWidth: lineWidth,
                      selectedStroke: selectedStroke)
    }

    /// Solid heat fill for a value on a scale (see `HeatRamp.t`
    /// for the direction rules; `inverted` = high is green).
    public static func heat(value: Double, scale: (lo: Double, hi: Double),
                            inverted: Bool = false, lineWidth: Double = 0.6,
                            selectedStroke: UInt32? = 0xFFFFFF) -> MapShapeStyle {
        heat(t: HeatRamp.t(value: value, scale: scale, inverted: inverted),
             lineWidth: lineWidth, selectedStroke: selectedStroke)
    }

    /// Solid no-data grey. Pair it with legend words, always.
    public static func noData(lineWidth: Double = 0.6,
                              selectedStroke: UInt32? = 0xFFFFFF) -> MapShapeStyle {
        MapShapeStyle(fill: HeatRamp.noData, fillAlpha: HeatRamp.solidAlpha,
                      stroke: 0xFFFFFF, strokeAlpha: 0.8, lineWidth: lineWidth,
                      selectedStroke: selectedStroke)
    }
}

/// Ramp legend naming both ends in words plus the grey no-data
/// swatch: colour is never the only carrier of the meaning.
/// Swatches are solid, exactly as shaded on the map.
public struct HeatLegend: View {
    let lowLabel: String
    let highLabel: String
    let inverted: Bool
    let noDataLabel: String

    public init(lowLabel: String, highLabel: String, inverted: Bool = false,
                noDataLabel: String) {
        self.lowLabel = lowLabel
        self.highLabel = highLabel
        self.inverted = inverted
        self.noDataLabel = noDataLabel
    }

    public var body: some View {
        HStack(spacing: 6) {
            Text(lowLabel).font(.caption2)
            HStack(spacing: 0) {
                ForEach(Array(HeatRamp.legendStops(inverted: inverted).enumerated()),
                        id: \.offset) { _, colour in
                    Rectangle().fill(Color(hex: colour)).frame(width: 18, height: 8)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 2))
            Text(highLabel).font(.caption2)
            HStack(spacing: 4) {
                Rectangle().fill(Color(hex: HeatRamp.noData))
                    .frame(width: 12, height: 8)
                    .clipShape(RoundedRectangle(cornerRadius: 2))
                Text(noDataLabel).font(.caption2)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(Theme.surface.opacity(0.9), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(tr("Colour scale from \(lowLabel) to \(highLabel). Grey: \(noDataLabel).",
                               "סולם צבעים מ־\(lowLabel) עד \(highLabel). אפור: \(noDataLabel)."))
    }
}
