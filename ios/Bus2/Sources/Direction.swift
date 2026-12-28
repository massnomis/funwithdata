import Foundation
import ZiondataKit

/// Which way each bus / route is going.
///
/// Honest geometry: a route line is drawn only from a declared GTFS
/// street shape (`geometry: gtfs_shape`, shapes.txt). A stop list joined
/// by straight lines is geometry missing — labelled, never drawn as a
/// normal route. Next-stop distances below are still worked out along
/// the straight stop-to-stop segments and labelled as such, not road
/// metres.
enum RouteDirection {
    struct Arrow: Equatable, Sendable {
        let lat: Double
        let lon: Double
        /// Degrees clockwise from north.
        let heading: Double
    }

    struct NextStop: Equatable, Sendable {
        let index: Int
        let name: String
        /// Straight-segment metres ahead along the route.
        let aheadMetres: Int
    }

    struct Progress: Equatable, Sendable {
        let nextStops: [NextStop]
        /// Distance from the bus to the stop-to-stop line.
        let offRouteMetres: Int
        /// 0 at the first stop, 1 at the terminus.
        let fraction: Double
    }

    /// Past this, the bus is too far from the line to name a next stop.
    static let maxOffRouteMetres = 600.0

    static func normalized(_ heading: Double) -> Double? {
        guard heading.isFinite else { return nil }
        let wrapped = heading.truncatingRemainder(dividingBy: 360)
        return wrapped < 0 ? wrapped + 360 : wrapped
    }

    /// A moving bus's heading, or nil when stopped/unknown: a parked
    /// bus pointing somewhere is not a direction of travel.
    static func busHeading(_ bus: Bus) -> Double? {
        guard (bus.speed ?? 0) >= 3 else { return nil }
        return (bus.headingDeg ?? bus.bearing).flatMap(normalized)
    }

    static func compass(_ heading: Double) -> String? {
        guard let heading = normalized(heading) else { return nil }
        let winds = [
            ("north", "צפון"), ("north-east", "צפון־מזרח"),
            ("east", "מזרח"), ("south-east", "דרום־מזרח"),
            ("south", "דרום"), ("south-west", "דרום־מערב"),
            ("west", "מערב"), ("north-west", "צפון־מערב"),
        ]
        let wind = winds[Int((heading + 22.5) / 45) % 8]
        return tr(wind.0, wind.1)
    }

    /// Bearing from one point to another, degrees clockwise from north.
    static func bearing(lat1: Double, lon1: Double, lat2: Double, lon2: Double) -> Double? {
        let dy = (lat2 - lat1) * 110_574
        let dx = (lon2 - lon1) * 111_320 * cos(lat1 * .pi / 180)
        guard dx != 0 || dy != 0 else { return nil }
        return normalized(atan2(dx, dy) * 180 / .pi)
    }

    private static func metres(lat1: Double, lon1: Double, lat2: Double, lon2: Double) -> Double {
        let dy = (lat2 - lat1) * 110_574
        let dx = (lon2 - lon1) * 111_320 * cos(lat1 * .pi / 180)
        return hypot(dx, dy)
    }

    /// Direction arrows spaced along a [lon, lat] path, each pointing
    /// the way the route travels at that point. Short routes still get
    /// one arrow at their midpoint when they are long enough to read.
    static func arrows(path: [[Double]], spacingMetres: Double = 700,
                       maxCount: Int = 36) -> [Arrow] {
        let points = path.compactMap { pair -> (lat: Double, lon: Double)? in
            guard pair.count >= 2, pair[0].isFinite, pair[1].isFinite else { return nil }
            return (pair[1], pair[0])
        }
        guard points.count >= 2, spacingMetres > 0, maxCount > 0 else { return [] }
        var segments: [(from: (lat: Double, lon: Double), to: (lat: Double, lon: Double),
                        length: Double, start: Double)] = []
        var total = 0.0
        for index in 0..<(points.count - 1) {
            let length = metres(lat1: points[index].lat, lon1: points[index].lon,
                                lat2: points[index + 1].lat, lon2: points[index + 1].lon)
            if length > 0 {
                segments.append((points[index], points[index + 1], length, total))
                total += length
            }
        }
        guard total > 80, !segments.isEmpty else { return [] }
        let count = min(maxCount, max(1, Int(total / spacingMetres)))
        return (0..<count).compactMap { slot in
            let target = total * (Double(slot) + 0.5) / Double(count)
            guard let segment = segments.first(where: { target <= $0.start + $0.length })
                    ?? segments.last,
                  let heading = bearing(lat1: segment.from.lat, lon1: segment.from.lon,
                                        lat2: segment.to.lat, lon2: segment.to.lon)
            else { return nil }
            let t = min(1, max(0, (target - segment.start) / segment.length))
            return Arrow(lat: segment.from.lat + (segment.to.lat - segment.from.lat) * t,
                         lon: segment.from.lon + (segment.to.lon - segment.from.lon) * t,
                         heading: heading)
        }
    }

    /// Where a bus sits along the stop-to-stop line and which stops are
    /// next. Projection onto the nearest segment; a bus far from the
    /// line gets no next stops rather than a guessed one.
    static func progress(lat: Double, lon: Double,
                         stops: [(name: String, lat: Double, lon: Double)],
                         limit: Int = 3) -> Progress? {
        guard lat.isFinite, lon.isFinite, stops.count >= 2 else { return nil }
        let metresPerLon = 111_320 * cos(lat * .pi / 180)
        func xy(_ stopLat: Double, _ stopLon: Double) -> (x: Double, y: Double) {
            ((stopLon - lon) * metresPerLon, (stopLat - lat) * 110_574)
        }
        var cumulative = [0.0]
        for index in 1..<stops.count {
            cumulative.append(cumulative[index - 1] + metres(
                lat1: stops[index - 1].lat, lon1: stops[index - 1].lon,
                lat2: stops[index].lat, lon2: stops[index].lon))
        }
        guard let total = cumulative.last, total > 0 else { return nil }
        var best: (along: Double, off: Double, segment: Int)?
        for index in 0..<(stops.count - 1) {
            let a = xy(stops[index].lat, stops[index].lon)
            let b = xy(stops[index + 1].lat, stops[index + 1].lon)
            let dx = b.x - a.x, dy = b.y - a.y
            let lengthSquared = dx * dx + dy * dy
            let t = lengthSquared > 0
                ? min(max(-(a.x * dx + a.y * dy) / lengthSquared, 0), 1) : 0
            let off = hypot(a.x + t * dx, a.y + t * dy)
            let along = cumulative[index] + t * (cumulative[index + 1] - cumulative[index])
            if best == nil || off < best!.off { best = (along, off, index) }
        }
        guard let best else { return nil }
        let next: [NextStop] = best.off <= maxOffRouteMetres
            ? stops.enumerated()
                .filter { cumulative[$0.offset] > best.along + 1 }
                .prefix(limit)
                .map { NextStop(index: $0.offset, name: $0.element.name,
                                aheadMetres: Int((cumulative[$0.offset] - best.along).rounded())) }
            : []
        return Progress(nextStops: next, offRouteMetres: Int(best.off.rounded()),
                        fraction: min(1, max(0, best.along / total)))
    }
}
