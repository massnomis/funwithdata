import MapKit
import SwiftUI

public struct MapItem: Equatable, Identifiable, Sendable {
    public var id: String
    public var lat: Double
    public var lon: Double
    public var title: String
    public var subtitle: String
    public var symbol: String
    public var color: UInt32
    /// Degrees clockwise from north. Only for direction-pointing symbols.
    public var heading: Double?
    /// Short text drawn instead of the symbol (a bus line number).
    public var label: String?
    public var clusters: Bool
    /// Red ring around the marker (a late bus, as on the bus2 website).
    public var ring: Bool
    /// White ring around the marker: an estimated position projected
    /// forward from the last real report, not a live report (the bus2
    /// website's estimated treatment). The red late ring wins when both
    /// are set, as on the web.
    public var estimatedRing: Bool
    /// Symbol point size. Dense maps (193 towns) ask for smaller dots.
    public var size: Double
    /// Marker opacity. Live buses fade as their last report ages, so an old
    /// position never looks as certain as a fresh one.
    public var opacity: Double

    public init(id: String, lat: Double, lon: Double, title: String, subtitle: String = "", symbol: String = "circle.fill",
                color: UInt32 = 0x4CCB7A, heading: Double? = nil, label: String? = nil, clusters: Bool = false, ring: Bool = false, estimatedRing: Bool = false, size: Double = 17, opacity: Double = 1) {
        self.id = id
        self.lat = lat
        self.lon = lon
        self.title = title
        self.subtitle = subtitle
        self.symbol = symbol
        self.color = color
        self.heading = heading
        self.label = label
        self.clusters = clusters
        self.ring = ring
        self.estimatedRing = estimatedRing
        self.size = size
        self.opacity = opacity
    }

    public var coordinate: CLLocationCoordinate2D { CLLocationCoordinate2D(latitude: lat, longitude: lon) }
}

public struct MapLine: Equatable, Identifiable, Sendable {
    public var id: String
    /// [longitude, latitude] pairs, as the servers send them.
    public var path: [[Double]]
    public var color: UInt32
    /// Stroke width in points. Street heat lines ask for more
    /// than a route trace so the colour reads at city zoom.
    public var width: Double
    /// A selected line draws thicker (at least 8pt), so the tap
    /// answer is visible without changing its heat colour.
    public var selected: Bool
    public init(id: String, path: [[Double]], color: UInt32 = 0x6EA8FF,
                width: Double = 4, selected: Bool = false) {
        self.id = id
        self.path = path
        self.color = color
        self.width = width
        self.selected = selected
    }

    /// Valid [lon, lat] points only, in order.
    var validPoints: [(lon: Double, lat: Double)] {
        path.compactMap { pair in
            guard pair.count >= 2, pair[0].isFinite, pair[1].isFinite,
                  (-180...180).contains(pair[0]), (-90...90).contains(pair[1])
            else { return nil }
            return (pair[0], pair[1])
        }
    }

    /// Shortest distance in metres from the point to any segment
    /// of the line (to the single point of a one-point line).
    /// Nil when the line has no valid points or the query point
    /// is not finite. Local equirectangular projection around
    /// the query latitude: exact enough at street scale, which
    /// is the only scale a tap tolerance means anything at.
    public func distanceMetres(lat: Double, lon: Double) -> Double? {
        guard lat.isFinite, lon.isFinite else { return nil }
        let points = validPoints
        guard let first = points.first else { return nil }
        let metresPerLat = 110_574.0
        let metresPerLon = 111_320.0 * cos(lat * .pi / 180)
        func xy(_ point: (lon: Double, lat: Double)) -> (x: Double, y: Double) {
            ((point.lon - lon) * metresPerLon, (point.lat - lat) * metresPerLat)
        }
        guard points.count > 1 else {
            let p = xy(first)
            return hypot(p.x, p.y)
        }
        var best = Double.infinity
        for index in 0..<(points.count - 1) {
            let a = xy(points[index]), b = xy(points[index + 1])
            let dx = b.x - a.x, dy = b.y - a.y
            let lengthSquared = dx * dx + dy * dy
            // Projection of the query point (the origin here) onto
            // the segment, clamped to its ends.
            let t = lengthSquared > 0
                ? min(max(-(a.x * dx + a.y * dy) / lengthSquared, 0), 1) : 0
            best = min(best, hypot(a.x + t * dx, a.y + t * dy))
        }
        return best
    }

    /// The line a tap selects: nearest within `toleranceMetres`,
    /// ties to the later (topmost) line, as with shapes.
    public static func hitTest(lat: Double, lon: Double, in lines: [MapLine],
                               toleranceMetres: Double) -> MapLine? {
        guard toleranceMetres.isFinite, toleranceMetres >= 0 else { return nil }
        var best: (line: MapLine, distance: Double)?
        for line in lines {
            guard let distance = line.distanceMetres(lat: lat, lon: lon),
                  distance <= toleranceMetres else { continue }
            if best == nil || distance <= best!.distance {
                best = (line, distance)
            }
        }
        return best?.line
    }

    public var coordinates: [CLLocationCoordinate2D] {
        path.compactMap { $0.count >= 2 ? CLLocationCoordinate2D(latitude: $0[1], longitude: $0[0]) : nil }
    }
}

public struct MapArea: Equatable, Sendable {
    public var lat: Double
    public var lon: Double
    public var latSpan: Double
    public var lonSpan: Double

    public init(lat: Double, lon: Double, latSpan: Double, lonSpan: Double) {
        self.lat = lat
        self.lon = lon
        self.latSpan = latSpan
        self.lonSpan = lonSpan
    }

    public static let israel = MapArea(lat: 31.8, lon: 34.95, latSpan: 3.4, lonSpan: 2.6)
    public static let eastMed = MapArea(lat: 32.6, lon: 34.0, latSpan: 7, lonSpan: 8)

    public func contains(lat otherLat: Double, lon otherLon: Double) -> Bool {
        abs(otherLat - lat) <= latSpan / 2 && abs(otherLon - lon) <= lonSpan / 2
    }

    /// The smallest area showing every point, with a margin. Nil without points.
    public static func fitting(_ coordinates: [CLLocationCoordinate2D], padding: Double = 1.25) -> MapArea? {
        guard let first = coordinates.first else { return nil }
        var south = first.latitude, north = first.latitude, west = first.longitude, east = first.longitude
        for c in coordinates {
            south = min(south, c.latitude); north = max(north, c.latitude)
            west = min(west, c.longitude); east = max(east, c.longitude)
        }
        return MapArea(lat: (south + north) / 2, lon: (west + east) / 2,
                       latSpan: max((north - south) * padding, 0.01), lonSpan: max((east - west) * padding, 0.01))
    }

    var region: MKCoordinateRegion {
        MKCoordinateRegion(center: CLLocationCoordinate2D(latitude: lat, longitude: lon),
                           span: MKCoordinateSpan(latitudeDelta: latSpan, longitudeDelta: lonSpan))
    }
}

/// MKMapView for hundreds or thousands of points: moves markers in place, clusters when asked.
/// Filled areas (`MapPolygon`, `MapCircle`) draw under lines and pins,
/// in array order within each kind: polygons first, then circles, then
/// the selected polygons' rings, then lines. Passing a new array
/// replaces shapes by id — unchanged geometry keeps its overlay, a
/// style-only change recolours in place, and passing [] hides a layer.
/// A tap that lands on a pin selects the pin only; otherwise the
/// nearest line within a finger's width (lines draw on top), else
/// the smallest circle under it, else the smallest polygon (see
/// `MapPolygon`); a tap on empty map calls no shape callback.
///
/// Build the `[MapPolygon]` / `[MapCircle]` arrays once and store them
/// (in `@State` or a model), rather than rebuilding them in `body`:
/// every update diffs the new array against the drawn one with
/// `Equatable`, so a fresh array of thousands of vertices is compared
/// vertex by vertex on each render. Copying a stored polygon to change
/// only its style or selection is cheap — the ring arrays are shared.
public struct ZiondataMap: UIViewRepresentable {
    var items: [MapItem]
    var lines: [MapLine]
    var polygons: [MapPolygon]
    var circles: [MapCircle]
    var initial: MapArea
    var focus: MapArea?
    var showsUser: Bool
    /// Cool mode, as on the secondary websites: dark pitched 3D at city
    /// zoom, realistic elevation, glowing data markers. Flat when off,
    /// and flat at country zoom even when on.
    var cool: Bool
    var onSelect: (String) -> Void
    var onSelectPolygon: (String) -> Void
    var onSelectCircle: (String) -> Void
    var onSelectLine: (String) -> Void
    var onRegion: (MapArea) -> Void

    public init(items: [MapItem], lines: [MapLine] = [], polygons: [MapPolygon] = [], circles: [MapCircle] = [],
                initial: MapArea = .israel, focus: MapArea? = nil,
                showsUser: Bool = false, cool: Bool = false, onSelect: @escaping (String) -> Void = { _ in },
                onSelectPolygon: @escaping (String) -> Void = { _ in },
                onSelectCircle: @escaping (String) -> Void = { _ in },
                onSelectLine: @escaping (String) -> Void = { _ in },
                onRegion: @escaping (MapArea) -> Void = { _ in }) {
        self.items = items
        self.lines = lines
        self.polygons = polygons
        self.circles = circles
        self.initial = initial
        self.focus = focus
        self.showsUser = showsUser
        self.cool = cool
        self.onSelect = onSelect
        self.onSelectPolygon = onSelectPolygon
        self.onSelectCircle = onSelectCircle
        self.onSelectLine = onSelectLine
        self.onRegion = onRegion
    }

    public func makeCoordinator() -> Coordinator { Coordinator(self) }

    public func makeUIView(context: Context) -> MKMapView {
        let map = MKMapView()
        map.delegate = context.coordinator
        map.overrideUserInterfaceStyle = .dark
        applyStyle(to: map)
        map.showsCompass = true
        map.setRegion(initial.region, animated: false)
        context.coordinator.installShapeTap(on: map)
        return map
    }

    private func applyStyle(to map: MKMapView) {
        let style = MKStandardMapConfiguration(emphasisStyle: .muted)
        style.pointOfInterestFilter = .excludingAll
        style.elevationStyle = cool ? .realistic : .flat
        map.preferredConfiguration = style
    }

    public func updateUIView(_ map: MKMapView, context: Context) {
        let coordinator = context.coordinator
        coordinator.parent = self
        // MapKit may only install its double-tap recognizer once the
        // map is in a window; retry the wiring until it is found.
        coordinator.wireShapeTap(on: map)
        map.showsUserLocation = showsUser
        if cool != coordinator.lastCool {
            coordinator.lastCool = cool
            applyStyle(to: map)
            coordinator.applyPitch(to: map, cool: cool, animated: coordinator.pitchedOnce)
            coordinator.pitchedOnce = true
        }
        if let focus, focus != coordinator.lastFocus {
            coordinator.lastFocus = focus
            map.setRegion(focus.region, animated: true)
        }
        coordinator.apply(items, to: map)
        coordinator.apply(polygons, to: map)
        coordinator.apply(circles, to: map)
        coordinator.apply(lines, to: map)
    }

    final class Pin: NSObject, MKAnnotation {
        @objc dynamic var coordinate: CLLocationCoordinate2D
        var item: MapItem
        var title: String? { item.title }
        var subtitle: String? { item.subtitle }
        init(_ item: MapItem) {
            self.item = item
            coordinate = item.coordinate
        }
    }

    public final class Coordinator: NSObject, MKMapViewDelegate, UIGestureRecognizerDelegate {
        var parent: ZiondataMap
        var lastFocus: MapArea?
        var lastCool = false
        var pitchedOnce = false
        private var pins: [String: Pin] = [:]
        private var images: [String: UIImage] = [:]

        // Overlay stack invariant, bottom to top: polygon parts in
        // `polygonOrder`, circles in `circleOrder`, selected polygons'
        // rings, lines. Every insert below uses an index computed from
        // these counts, so the stack survives partial updates.
        private var drawnLines: [MapLine] = []
        private var lineOverlays: [MKPolyline] = []
        private var drawnPolygons: [String: MapPolygon] = [:]
        private var polygonOrder: [String] = []
        private var polygonOverlays: [String: [MKPolygon]] = [:]
        private var preparedPolygons: [String: PreparedPolygon] = [:]
        private var drawnRings: [MapPolygon] = []
        private var ringOverlays: [MKPolygon] = []
        private var drawnCircles: [String: MapCircle] = [:]
        private var circleOrder: [String] = []
        private var circleOverlays: [String: MKCircle] = [:]
        private var overlayStyles: [ObjectIdentifier: RendererStyle] = [:]

        private struct RendererStyle {
            var fill: UInt32?
            var fillAlpha: Double
            var stroke: UInt32
            var strokeAlpha: Double
            var lineWidth: Double

            init(_ style: MapShapeStyle, selected: Bool = false) {
                fill = style.fill
                fillAlpha = Self.sanitisedAlpha(style.fillAlpha)
                stroke = style.stroke
                strokeAlpha = selected ? 1 : Self.sanitisedAlpha(style.strokeAlpha)
                let width = Self.sanitisedLineWidth(style.lineWidth)
                lineWidth = selected ? max(width, 2.8) : width
            }

            /// The selected polygon's unfilled ring, drawn over neighbours.
            init(ring style: MapShapeStyle) {
                fill = nil
                fillAlpha = 0
                stroke = style.selectedStroke ?? style.stroke
                strokeAlpha = 1
                lineWidth = max(Self.sanitisedLineWidth(style.lineWidth), 2.8)
            }

            /// NaN draws as invisible; infinities clamp like any
            /// out-of-range alpha. (Swift's min/max propagate NaN, so
            /// clamping alone would hand CoreGraphics a NaN alpha.)
            static func sanitisedAlpha(_ alpha: Double) -> Double {
                alpha.isNaN ? 0 : min(max(alpha, 0), 1)
            }

            /// A non-finite or negative width draws as no stroke; a
            /// selected shape still gets its 2.8pt minimum above.
            static func sanitisedLineWidth(_ width: Double) -> Double {
                width.isFinite ? max(width, 0) : 0
            }

            init(line color: UInt32, width: Double = 4, selected: Bool = false) {
                fill = nil
                fillAlpha = 0
                stroke = color
                strokeAlpha = 1
                let sanitised = Self.sanitisedLineWidth(width)
                lineWidth = selected ? max(sanitised, 8) : sanitised
            }
        }

        private var polygonPartCount: Int {
            polygonOrder.reduce(0) { $0 + (polygonOverlays[$1]?.count ?? 0) }
        }

        init(_ parent: ZiondataMap) { self.parent = parent }

        func apply(_ items: [MapItem], to map: MKMapView) {
            var seen = Set<String>()
            var added: [Pin] = []
            var removed: [Pin] = []
            for item in items where seen.insert(item.id).inserted {
                if let pin = pins[item.id] {
                    guard pin.item != item else { continue }
                    if pin.item.clusters != item.clusters {
                        // Clustering is fixed when a view is created (see
                        // viewFor); a flip needs a fresh pin and view.
                        removed.append(pin)
                        let fresh = Pin(item)
                        pins[item.id] = fresh
                        added.append(fresh)
                        continue
                    }
                    let moved = pin.coordinate.latitude != item.lat
                        || pin.coordinate.longitude != item.lon
                    pin.item = item
                    // Glide to the new report instead of teleporting, when the
                    // move is a plausible drive and motion is welcome. A jump
                    // across the map (a reused id, a GPS glitch) snaps.
                    let jump = abs(pin.coordinate.latitude - item.lat)
                        + abs(pin.coordinate.longitude - item.lon)
                    // Only glide a real move. The live map re-ages pins
                    // every 5 s and estimated markers creep a few metres
                    // per tick; animating ~200 annotation coordinates for
                    // 1 s on every tick kept MapKit rendering at full
                    // frame rate between polls (lane-d CPU profile).
                    // Small creeps snap; a poll-sized jump still glides.
                    if moved && jump > 0.0005 && jump < 0.05 && !UIAccessibility.isReduceMotionEnabled {
                        UIView.animate(withDuration: 1.0, delay: 0,
                                       options: [.curveEaseInOut, .allowUserInteraction]) {
                            pin.coordinate = item.coordinate
                        }
                    } else {
                        pin.coordinate = item.coordinate
                    }
                    if let view = map.view(for: pin) { style(view, item) }
                } else {
                    let pin = Pin(item)
                    pins[item.id] = pin
                    added.append(pin)
                }
            }
            for (id, pin) in pins where !seen.contains(id) {
                removed.append(pin)
                pins[id] = nil
            }
            if !removed.isEmpty { map.removeAnnotations(removed) }
            if !added.isEmpty { map.addAnnotations(added) }
        }

        func apply(_ lines: [MapLine], to map: MKMapView) {
            guard lines != drawnLines else { return }
            drawnLines = lines
            // Only the line overlays: polygons and circles stay drawn.
            remove(lineOverlays, from: map)
            lineOverlays = lines.map { line in
                let coordinates = line.coordinates
                let polyline = MKPolyline(coordinates: coordinates, count: coordinates.count)
                overlayStyles[ObjectIdentifier(polyline)] = RendererStyle(line: line.color, width: line.width, selected: line.selected)
                return polyline
            }
            // Lines sit on top of the shape stack.
            map.addOverlays(lineOverlays)
        }

        /// Diff by id: a polygon whose parts are unchanged keeps its
        /// overlays (a style or selection change recolours in place, so
        /// switching the choropleth metric never rebuilds geometry);
        /// only new, removed, or re-shaped polygons touch the map.
        func apply(_ polygons: [MapPolygon], to map: MKMapView) {
            var seen = Set<String>()
            let polygons = polygons.filter { seen.insert($0.id).inserted }
            guard polygons != polygonOrder.compactMap({ drawnPolygons[$0] }) else { return }
            let newOrder = polygons.map(\.id)
            let newIDs = Set(newOrder)
            for id in polygonOrder where !newIDs.contains(id) {
                remove(polygonOverlays[id] ?? [], from: map)
                polygonOverlays[id] = nil
                preparedPolygons[id] = nil
                drawnPolygons[id] = nil
            }
            // A reorder of surviving polygons cannot be expressed as
            // in-place updates; reinsert their overlays in the new
            // order. Geometry objects are reused, nothing is rebuilt.
            let reordered = polygonOrder.filter { newIDs.contains($0) }
                != newOrder.filter { drawnPolygons[$0] != nil }
            if reordered {
                for id in polygonOrder where newIDs.contains(id) {
                    map.removeOverlays(polygonOverlays[id] ?? [])
                }
                remove(ringOverlays, from: map)
                ringOverlays = []
                drawnRings = []
            }
            var index = 0
            for polygon in polygons {
                if let old = drawnPolygons[polygon.id], old.parts == polygon.parts,
                   let overlays = polygonOverlays[polygon.id] {
                    if reordered {
                        for overlay in overlays { map.insertOverlay(overlay, at: index); index += 1 }
                    } else {
                        index += overlays.count
                    }
                    if old.style != polygon.style {
                        restyle(overlays, to: RendererStyle(polygon.style), in: map)
                    }
                } else {
                    remove(polygonOverlays[polygon.id] ?? [], from: map)
                    let prepared = PreparedPolygon(polygon)
                    preparedPolygons[polygon.id] = prepared
                    let overlays = Self.overlays(for: prepared)
                    polygonOverlays[polygon.id] = overlays
                    for overlay in overlays {
                        overlayStyles[ObjectIdentifier(overlay)] = RendererStyle(polygon.style)
                        map.insertOverlay(overlay, at: index)
                        index += 1
                    }
                }
                drawnPolygons[polygon.id] = polygon
            }
            polygonOrder = newOrder
            applyRings(to: map)
        }

        /// Selected polygons' rings, above circles and below lines.
        /// Rebuilt only when the selected set, its geometry, or its
        /// style changes; normally that is one polygon.
        private func applyRings(to map: MKMapView) {
            let selected = polygonOrder.compactMap { drawnPolygons[$0] }.filter(\.selected)
            guard selected != drawnRings else { return }
            drawnRings = selected
            remove(ringOverlays, from: map)
            ringOverlays = []
            var index = polygonPartCount + circleOverlays.count
            for polygon in selected {
                guard let prepared = preparedPolygons[polygon.id] else { continue }
                for overlay in Self.overlays(for: prepared) {
                    overlayStyles[ObjectIdentifier(overlay)] = RendererStyle(ring: polygon.style)
                    map.insertOverlay(overlay, at: index)
                    index += 1
                    ringOverlays.append(overlay)
                }
            }
        }

        /// Same diff-by-id rule as polygons. A circle whose centre or
        /// radius moved is replaced (MKCircle geometry is fixed); a
        /// style or selection change recolours in place.
        func apply(_ circles: [MapCircle], to map: MKMapView) {
            var seen = Set<String>()
            let circles = circles.filter { seen.insert($0.id).inserted }
            guard circles != circleOrder.compactMap({ drawnCircles[$0] }) else { return }
            let newOrder = circles.map(\.id)
            let newIDs = Set(newOrder)
            for id in circleOrder where !newIDs.contains(id) {
                if let overlay = circleOverlays[id] { remove([overlay], from: map) }
                circleOverlays[id] = nil
                drawnCircles[id] = nil
            }
            let reordered = circleOrder.filter { newIDs.contains($0) }
                != newOrder.filter { drawnCircles[$0] != nil }
            if reordered {
                map.removeOverlays(circleOrder.compactMap { circleOverlays[$0] })
            }
            var index = polygonPartCount
            for circle in circles {
                // An invalid circle (non-finite or out-of-range centre,
                // non-finite or non-positive radius) is never drawn:
                // no overlay, and no stack slot. It stays in
                // drawnCircles so a later valid value with the same id
                // is a plain geometry change.
                guard circle.isValid else {
                    if let old = circleOverlays[circle.id] { remove([old], from: map) }
                    circleOverlays[circle.id] = nil
                    drawnCircles[circle.id] = circle
                    continue
                }
                if let old = drawnCircles[circle.id], let overlay = circleOverlays[circle.id],
                   old.lat == circle.lat, old.lon == circle.lon, old.radiusMetres == circle.radiusMetres {
                    if reordered { map.insertOverlay(overlay, at: index) }
                    index += 1
                    if old.style != circle.style || old.selected != circle.selected {
                        restyle([overlay], to: RendererStyle(circle.style, selected: circle.selected), in: map)
                    }
                } else {
                    if let old = circleOverlays[circle.id] { remove([old], from: map) }
                    let overlay = MKCircle(center: CLLocationCoordinate2D(latitude: circle.lat,
                                                                          longitude: circle.lon),
                                           radius: circle.radiusMetres)
                    circleOverlays[circle.id] = overlay
                    overlayStyles[ObjectIdentifier(overlay)] = RendererStyle(circle.style, selected: circle.selected)
                    map.insertOverlay(overlay, at: index)
                    index += 1
                }
                drawnCircles[circle.id] = circle
            }
            circleOrder = newOrder
        }

        private func remove(_ overlays: [MKOverlay], from map: MKMapView) {
            guard !overlays.isEmpty else { return }
            map.removeOverlays(overlays)
            for overlay in overlays { overlayStyles[ObjectIdentifier(overlay)] = nil }
        }

        private func restyle(_ overlays: [MKOverlay], to style: RendererStyle, in map: MKMapView) {
            for overlay in overlays {
                overlayStyles[ObjectIdentifier(overlay)] = style
                // Nil until MapKit first draws it; rendererFor then
                // picks the new style up from overlayStyles.
                if let renderer = map.renderer(for: overlay) as? MKOverlayPathRenderer {
                    Self.apply(style, to: renderer)
                    renderer.setNeedsDisplay()
                }
            }
        }

        private static func overlays(for prepared: PreparedPolygon) -> [MKPolygon] {
            prepared.parts.map { part in
                let outer = part.outer.map { CLLocationCoordinate2D(latitude: $0.lat, longitude: $0.lon) }
                let holes = part.holes.map { hole in
                    let coordinates = hole.map { CLLocationCoordinate2D(latitude: $0.lat, longitude: $0.lon) }
                    return MKPolygon(coordinates: coordinates, count: coordinates.count)
                }
                return MKPolygon(coordinates: outer, count: outer.count,
                                 interiorPolygons: holes.isEmpty ? nil : holes)
            }
        }

        private static func apply(_ style: RendererStyle, to renderer: MKOverlayPathRenderer) {
            renderer.fillColor = style.fill.map { uiColor($0, alpha: style.fillAlpha) }
            renderer.strokeColor = uiColor(style.stroke, alpha: style.strokeAlpha)
            renderer.lineWidth = CGFloat(RendererStyle.sanitisedLineWidth(style.lineWidth))
            renderer.lineJoin = .round
        }

        private static func uiColor(_ hex: UInt32, alpha: Double) -> UIColor {
            UIColor(red: CGFloat((hex >> 16) & 0xFF) / 255,
                    green: CGFloat((hex >> 8) & 0xFF) / 255,
                    blue: CGFloat(hex & 0xFF) / 255,
                    alpha: CGFloat(RendererStyle.sanitisedAlpha(alpha)))
        }

        public func mapView(_ map: MKMapView, rendererFor overlay: MKOverlay) -> MKOverlayRenderer {
            let style = overlayStyles[ObjectIdentifier(overlay)]
            let renderer: MKOverlayPathRenderer
            switch overlay {
            case let polygon as MKPolygon:
                renderer = MKPolygonRenderer(polygon: polygon)
            case let circle as MKCircle:
                renderer = MKCircleRenderer(circle: circle)
            case let polyline as MKPolyline:
                renderer = MKPolylineRenderer(polyline: polyline)
            default:
                return MKOverlayRenderer(overlay: overlay)
            }
            Self.apply(style ?? RendererStyle(line: 0x6EA8FF), to: renderer)
            return renderer
        }

        // MARK: - Shape taps and double-tap zoom
        //
        // A double-tap zoom must not also select the shape under it.
        // There is no way to know a tap is single until the double-tap
        // window closes, so shape selection is delayed by that window
        // (~0.3s) either way; pin selection through didSelect stays
        // immediate. Two routes to the same delay:
        //
        // 1. Preferred: find MapKit's own double-tap recognizer in
        //    map.gestureRecognizers and require the shape tap to fail
        //    it. UIKit then holds the single tap until the double tap
        //    fails, and a double tap zooms without selecting.
        // 2. Fallback, when MapKit's recognizer is not findable there
        //    (it is not guaranteed to be): dispatch the shape tap
        //    after `shapeTapDelay`, cancelled if a second tap lands
        //    nearby inside the window — that second tap is the zoom.
        //
        // `wireShapeTap` is retried on every update because MapKit may
        // install its recognizers only once the map enters a window.

        private weak var shapeTap: UITapGestureRecognizer?
        private(set) var doubleTapWired = false
        /// Fallback dispatch delay; also the second-tap window.
        var shapeTapDelay: TimeInterval = 0.3
        private var pendingShapeTap: DispatchWorkItem?
        private var pendingTapPoint: CGPoint?
        private var pendingTapDate: Date?

        func installShapeTap(on map: MKMapView) {
            // Shape taps only: touches still reach the map and its pins.
            let tap = UITapGestureRecognizer(target: self,
                                             action: #selector(handleTap(_:)))
            tap.cancelsTouchesInView = false
            tap.delegate = self
            map.addGestureRecognizer(tap)
            shapeTap = tap
            wireShapeTap(on: map)
        }

        func wireShapeTap(on map: MKMapView) {
            guard !doubleTapWired, let tap = shapeTap else { return }
            guard let doubleTap = map.gestureRecognizers?.first(where: {
                $0 !== tap && (($0 as? UITapGestureRecognizer)?.numberOfTapsRequired ?? 1) >= 2
            }) else { return }
            tap.require(toFail: doubleTap)
            doubleTapWired = true
            // A tap already waiting on the fallback timer was a true
            // single tap under the old route; let it fire as planned.
        }

        public func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                                      shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
            // Simultaneous recognition would undermine the
            // require-to-fail wiring above: the shape tap and a
            // double-tap recognizer must not both recognize.
            let isShapeTap = gestureRecognizer === shapeTap || other === shapeTap
            let otherIsDoubleTap = [gestureRecognizer, other].contains {
                $0 !== shapeTap && (($0 as? UITapGestureRecognizer)?.numberOfTapsRequired ?? 1) >= 2
            }
            return !(isShapeTap && otherIsDoubleTap)
        }

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard gesture.state == .ended, let map = gesture.view as? MKMapView else { return }
            handleShapeTap(at: gesture.location(in: map), in: map)
        }

        func handleShapeTap(at point: CGPoint, in map: MKMapView) {
            if doubleTapWired {
                selectShape(at: point, in: map)
                return
            }
            // Fallback route (see above): hold the tap briefly; a
            // second tap nearby inside the window cancels it.
            let now = Date()
            if let pending = pendingShapeTap, let first = pendingTapPoint,
               let date = pendingTapDate, now.timeIntervalSince(date) <= shapeTapDelay + 0.1,
               hypot(point.x - first.x, point.y - first.y) <= 44 {
                pending.cancel()
                pendingShapeTap = nil
                pendingTapPoint = nil
                pendingTapDate = nil
                return
            }
            // A quick second tap far from the first is a new single
            // tap, not a zoom: the first tap selects at once rather
            // than being dropped.
            if let pending = pendingShapeTap, let first = pendingTapPoint {
                pending.cancel()
                selectShape(at: first, in: map)
            }
            pendingTapPoint = point
            pendingTapDate = now
            let work = DispatchWorkItem { [weak self, weak map] in
                guard let self, let map else { return }
                self.pendingShapeTap = nil
                self.pendingTapPoint = nil
                self.pendingTapDate = nil
                self.selectShape(at: point, in: map)
            }
            pendingShapeTap = work
            DispatchQueue.main.asyncAfter(deadline: .now() + shapeTapDelay, execute: work)
        }

        private func selectShape(at point: CGPoint, in map: MKMapView) {
            // A pin (or cluster) under the tap wins; its selection
            // already fired through didSelect. Only annotations in the
            // visible rect can have a view under the tap, so only
            // those are asked for one — a map can hold thousands of
            // off-screen pins.
            for case let annotation as MKAnnotation in map.annotations(in: map.visibleMapRect) {
                if let view = map.view(for: annotation), !view.isHidden, view.alpha > 0,
                   Self.pinHitRect(for: view.convert(view.bounds, to: map)).contains(point) {
                    return
                }
            }
            let coordinate = map.convert(point, toCoordinateFrom: map)
            // A finger is ~44pt wide; half of it either side of a
            // line still counts as tapping that line, at any zoom.
            let edge = map.convert(CGPoint(x: point.x + 22, y: point.y),
                                   toCoordinateFrom: map)
            let tolerance = MapCircle.distanceMetres(
                lat1: coordinate.latitude, lon1: coordinate.longitude,
                lat2: edge.latitude, lon2: edge.longitude)
            switch hitShape(lat: coordinate.latitude, lon: coordinate.longitude,
                            lineToleranceMetres: tolerance) {
            case .line(let id): parent.onSelectLine(id)
            case .circle(let id): parent.onSelectCircle(id)
            case .polygon(let id): parent.onSelectPolygon(id)
            case nil: break
            }
        }

        /// A pin's tap target: its view frame grown to at least the
        /// 44pt minimum touch target, centred on the view. Small dots
        /// (dense maps ask for them) otherwise lose taps that MapKit
        /// itself counts as pin selections.
        static func pinHitRect(for frame: CGRect) -> CGRect {
            let width = max(frame.width, 44)
            let height = max(frame.height, 44)
            return CGRect(x: frame.midX - width / 2, y: frame.midY - height / 2,
                          width: width, height: height)
        }

        enum ShapeHit: Equatable {
            case polygon(String)
            case circle(String)
            case line(String)
        }

        /// Lines draw over circles over polygons, so that is the
        /// tap order; within each kind the nearest/smallest shape
        /// wins (see `MapPolygon`, `MapLine`).
        func hitShape(lat: Double, lon: Double,
                      lineToleranceMetres: Double = 30) -> ShapeHit? {
            if let line = MapLine.hitTest(lat: lat, lon: lon, in: drawnLines,
                                          toleranceMetres: lineToleranceMetres) {
                return .line(line.id)
            }
            if let circle = MapCircle.hitTest(lat: lat, lon: lon,
                                              in: circleOrder.compactMap { drawnCircles[$0] }) {
                return .circle(circle.id)
            }
            var best: (id: String, area: Double)?
            for id in polygonOrder {
                guard let prepared = preparedPolygons[id], prepared.contains(lat: lat, lon: lon) else { continue }
                if best == nil || prepared.area <= best!.area {
                    best = (id, prepared.area)
                }
            }
            return best.map { .polygon($0.id) }
        }

        public func mapView(_ map: MKMapView, viewFor annotation: MKAnnotation) -> MKAnnotationView? {
            if let cluster = annotation as? MKClusterAnnotation {
                let view = map.dequeueReusableAnnotationView(withIdentifier: "cluster") as? MKMarkerAnnotationView
                    ?? MKMarkerAnnotationView(annotation: cluster, reuseIdentifier: "cluster")
                view.annotation = cluster
                view.markerTintColor = UIColor(Color(hex: 0x2F7D4C))
                view.glyphText = "\(cluster.memberAnnotations.count)"
                return view
            }
            guard let pin = annotation as? Pin else { return nil }
            // Separate reuse pools per clustering: MapKit throws if
            // clusteringIdentifier changes on a live annotation view, so
            // every view from a pool must carry the same value.
            let reuse = pin.item.clusters ? "clusterpin" : "pin"
            let view = map.dequeueReusableAnnotationView(withIdentifier: reuse)
                ?? MKAnnotationView(annotation: pin, reuseIdentifier: reuse)
            view.annotation = pin
            view.canShowCallout = true
            view.clusteringIdentifier = pin.item.clusters ? "cluster" : nil
            style(view, pin.item)
            return view
        }

        private func style(_ view: MKAnnotationView, _ item: MapItem) {
            // Skip no-op restyles: apply() runs on every 5 s re-age tick
            // for every changed pin, and reassigning the same cached
            // image/alpha still invalidates the annotation view.
            let image = image(for: item)
            if view.image !== image { view.image = image }
            let priority: MKFeatureDisplayPriority = item.clusters ? .defaultHigh : .required
            if view.displayPriority != priority { view.displayPriority = priority }
            if view.collisionMode != .circle { view.collisionMode = .circle }
            let alpha = CGFloat(item.opacity.isNaN ? 1 : min(max(item.opacity, 0.05), 1))
            if view.alpha != alpha { view.alpha = alpha }
        }

        private func image(for item: MapItem) -> UIImage {
            let turn = item.heading.map { Int(($0 / 10).rounded()) * 10 }
            let key = "\(item.symbol)|\(item.color)|\(turn ?? -1)|\(item.label ?? "")|\(item.ring)|\(item.estimatedRing)|\(item.size)"
            if let cached = images[key] { return cached }
            let image = Self.draw(item, turn: turn)
            images[key] = image
            return image
        }

        /// Direction arrowhead on the edge of a label pill, pointing the
        /// way the vehicle travels. Headings count clockwise from north;
        /// image y grows downward, hence the flipped cosine.
        static func arrowhead(_ c: CGContext, center: CGPoint, radius: CGFloat,
                              turn: Int, color: UIColor) {
            let rad = CGFloat(turn) * .pi / 180
            let dir = CGPoint(x: sin(rad), y: -cos(rad))
            let side = CGPoint(x: dir.y, y: -dir.x)
            let tip = CGPoint(x: center.x + dir.x * (radius + 7),
                              y: center.y + dir.y * (radius + 7))
            let base = CGPoint(x: center.x + dir.x * radius,
                               y: center.y + dir.y * radius)
            let path = UIBezierPath()
            path.move(to: tip)
            path.addLine(to: CGPoint(x: base.x + side.x * 5, y: base.y + side.y * 5))
            path.addLine(to: CGPoint(x: base.x - side.x * 5, y: base.y - side.y * 5))
            path.close()
            color.setFill()
            UIColor.black.withAlphaComponent(0.6).setStroke()
            path.lineWidth = 1
            path.fill()
            path.stroke()
            _ = c
        }

        static func draw(_ item: MapItem, turn: Int?) -> UIImage {
            let color = UIColor(Color(hex: item.color))
            if item.ring || item.estimatedRing {
                // Late (red) or estimated (white) ring around the line
                // pill, matching the web template.
                let text = (item.label ?? "") as NSString
                let attributes: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: 11, weight: .bold), .foregroundColor: UIColor.black,
                ]
                let size = text.size(withAttributes: attributes)
                let pad: CGFloat = turn == nil ? 0 : 9
                let pill = CGRect(x: 3 + pad, y: 5 + pad, width: max(size.width + 8, 18), height: 18)
                let bounds = CGRect(x: pad, y: pad, width: pill.width + 6, height: 28)
                let canvas = CGRect(x: 0, y: 0, width: bounds.width + pad * 2, height: bounds.height + pad * 2)
                return UIGraphicsImageRenderer(bounds: canvas).image { context in
                    let c = context.cgContext
                    let ringColor = item.ring ? UIColor(Color(hex: 0xFF6469)) : UIColor.white
                    // Red glow for late; estimated gets a plain shadow
                    // so a map full of estimates does not bloom white.
                    c.setShadow(offset: .zero, blur: item.ring ? 5 : 2,
                                color: (item.ring ? ringColor : UIColor.black.withAlphaComponent(0.35)).cgColor)
                    if !item.ring {
                        // A white ring needs a dark edge to read on a
                        // light basemap; the web ring sits on a dark map.
                        UIColor.black.withAlphaComponent(0.55).setStroke()
                        c.setLineWidth(4)
                        UIBezierPath(roundedRect: bounds.insetBy(dx: 2, dy: 2), cornerRadius: 12).stroke()
                    }
                    ringColor.setStroke()
                    c.setLineWidth(2.5)
                    UIBezierPath(roundedRect: bounds.insetBy(dx: 1.5, dy: 1.5), cornerRadius: 13).stroke()
                    color.setFill()
                    UIBezierPath(roundedRect: pill, cornerRadius: 9).fill()
                    if text.length > 0 {
                        text.draw(at: CGPoint(x: pill.minX + (pill.width - size.width) / 2,
                                              y: pill.minY + (pill.height - size.height) / 2),
                                  withAttributes: attributes)
                    }
                    if let turn {
                        arrowhead(c, center: CGPoint(x: bounds.midX, y: bounds.midY),
                                  radius: max(bounds.width, bounds.height) / 2 - 2,
                                  turn: turn, color: color)
                    }
                }
            }
            if let label = item.label, !label.isEmpty {
                let attributes: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: 12, weight: .bold), .foregroundColor: UIColor.black,
                ]
                let text = label as NSString
                let size = text.size(withAttributes: attributes)
                let pad: CGFloat = turn == nil ? 0 : 9
                let pill = CGRect(x: pad, y: pad, width: max(size.width + 10, 22), height: 20)
                let canvas = CGRect(x: 0, y: 0, width: pill.width + pad * 2, height: pill.height + pad * 2)
                return UIGraphicsImageRenderer(bounds: canvas).image { context in
                    color.setFill()
                    UIBezierPath(roundedRect: pill, cornerRadius: 10).fill()
                    text.draw(at: CGPoint(x: pill.minX + (pill.width - size.width) / 2,
                                          y: pill.minY + (20 - size.height) / 2), withAttributes: attributes)
                    if let turn {
                        arrowhead(context.cgContext,
                                  center: CGPoint(x: pill.midX, y: pill.midY),
                                  radius: max(pill.width, pill.height) / 2 - 1,
                                  turn: turn, color: color)
                    }
                }
            }
            let config = UIImage.SymbolConfiguration(pointSize: item.size, weight: .bold)
            let symbol = (UIImage(systemName: item.symbol, withConfiguration: config) ?? UIImage())
                .withTintColor(color, renderingMode: .alwaysOriginal)
            let side: CGFloat = item.size + 11
            return UIGraphicsImageRenderer(size: CGSize(width: side, height: side)).image { context in
                let c = context.cgContext
                c.translateBy(x: side / 2, y: side / 2)
                // The "airplane" symbol points east; headings count from north.
                if let turn { c.rotate(by: CGFloat(turn - 90) * .pi / 180) }
                c.setShadow(offset: .zero, blur: 6, color: color.cgColor)  // data glow, cool mode
                symbol.draw(at: CGPoint(x: -symbol.size.width / 2, y: -symbol.size.height / 2))
            }
        }

        public func mapView(_ map: MKMapView, didSelect view: MKAnnotationView) {
            if let pin = view.annotation as? Pin { parent.onSelect(pin.item.id) }
            if let cluster = view.annotation as? MKClusterAnnotation {
                map.showAnnotations(cluster.memberAnnotations, animated: true)
            }
        }

        /// Pitch only at city zoom: a pitched country view hides data and
        /// inflates the reported region. Hysteresis avoids flip-flopping.
        func applyPitch(to map: MKMapView, cool: Bool, animated: Bool) {
            let span = map.region.span.latitudeDelta
            let want: CGFloat = cool && span < 0.2 ? 55 : 0
            if want == 0 && map.camera.pitch < 5 { return }
            if want > 0 && map.camera.pitch > 50 { return }
            if want == 0 && span < 0.3 && cool { return }
            let camera = MKMapCamera(lookingAtCenter: map.region.center,
                                     fromDistance: max(map.camera.centerCoordinateDistance, 800),
                                     pitch: want, heading: map.camera.heading)
            map.setCamera(camera, animated: animated && !UIAccessibility.isReduceMotionEnabled)
        }

        public func mapView(_ map: MKMapView, regionDidChangeAnimated animated: Bool) {
            applyPitch(to: map, cool: parent.cool, animated: true)
            let region = map.region
            let area = MapArea(lat: region.center.latitude, lon: region.center.longitude,
                               latSpan: region.span.latitudeDelta, lonSpan: region.span.longitudeDelta)
            let report = parent.onRegion
            DispatchQueue.main.async { report(area) }
        }
    }
}

/// The 2D/3D cool-mode switch the secondary websites carry, remembered
/// per app. Defaults flat for reduced motion.
public struct CoolMapToggle: View {
    /// Starting value: remembered choice, else on unless reduced motion.
    public static var initial: Bool {
        UserDefaults.standard.object(forKey: "coolMap") == nil
            ? !UIAccessibility.isReduceMotionEnabled
            : UserDefaults.standard.bool(forKey: "coolMap")
    }
    @Binding var cool: Bool
    public init(cool: Binding<Bool>) { _cool = cool }
    public var body: some View {
        Button {
            cool.toggle()
            UserDefaults.standard.set(cool, forKey: "coolMap")
        } label: {
            Text(cool ? "2D" : "3D").font(.headline).monospacedDigit()
                .frame(width: 44, height: 44)
                .background(.ultraThinMaterial, in: Circle())
        }
        .accessibilityLabel(tr("Cool 3D map mode", "מצב מפה תלת־ממדי"))
    }
}
