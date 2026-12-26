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
    /// Symbol point size. Dense maps (193 towns) ask for smaller dots.
    public var size: Double

    public init(id: String, lat: Double, lon: Double, title: String, subtitle: String = "", symbol: String = "circle.fill",
                color: UInt32 = 0x4CCB7A, heading: Double? = nil, label: String? = nil, clusters: Bool = false, ring: Bool = false, size: Double = 17) {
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
        self.size = size
    }

    public var coordinate: CLLocationCoordinate2D { CLLocationCoordinate2D(latitude: lat, longitude: lon) }
}

public struct MapLine: Equatable, Identifiable, Sendable {
    public var id: String
    /// [longitude, latitude] pairs, as the servers send them.
    public var path: [[Double]]
    public var color: UInt32
    public init(id: String, path: [[Double]], color: UInt32 = 0x6EA8FF) {
        self.id = id
        self.path = path
        self.color = color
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
public struct ZiondataMap: UIViewRepresentable {
    var items: [MapItem]
    var lines: [MapLine]
    var initial: MapArea
    var focus: MapArea?
    var showsUser: Bool
    /// Cool mode, as on the secondary websites: dark pitched 3D at city
    /// zoom, realistic elevation, glowing data markers. Flat when off,
    /// and flat at country zoom even when on.
    var cool: Bool
    var onSelect: (String) -> Void
    var onRegion: (MapArea) -> Void

    public init(items: [MapItem], lines: [MapLine] = [], initial: MapArea = .israel, focus: MapArea? = nil,
                showsUser: Bool = false, cool: Bool = false, onSelect: @escaping (String) -> Void = { _ in },
                onRegion: @escaping (MapArea) -> Void = { _ in }) {
        self.items = items
        self.lines = lines
        self.initial = initial
        self.focus = focus
        self.showsUser = showsUser
        self.cool = cool
        self.onSelect = onSelect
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

    public final class Coordinator: NSObject, MKMapViewDelegate {
        var parent: ZiondataMap
        var lastFocus: MapArea?
        var lastCool = false
        var pitchedOnce = false
        private var pins: [String: Pin] = [:]
        private var drawn: [MapLine] = []
        private var colors: [ObjectIdentifier: UInt32] = [:]
        private var images: [String: UIImage] = [:]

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
                    pin.item = item
                    pin.coordinate = item.coordinate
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
            guard lines != drawn else { return }
            drawn = lines
            map.removeOverlays(map.overlays)
            colors = [:]
            for line in lines {
                let coordinates = line.coordinates
                let polyline = MKPolyline(coordinates: coordinates, count: coordinates.count)
                colors[ObjectIdentifier(polyline)] = line.color
                map.addOverlay(polyline)
            }
        }

        public func mapView(_ map: MKMapView, rendererFor overlay: MKOverlay) -> MKOverlayRenderer {
            guard let polyline = overlay as? MKPolyline else { return MKOverlayRenderer(overlay: overlay) }
            let renderer = MKPolylineRenderer(polyline: polyline)
            renderer.strokeColor = UIColor(Color(hex: colors[ObjectIdentifier(polyline)] ?? 0x6EA8FF))
            renderer.lineWidth = 4
            return renderer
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
            view.image = image(for: item)
            view.displayPriority = item.clusters ? .defaultHigh : .required
            view.collisionMode = .circle
        }

        private func image(for item: MapItem) -> UIImage {
            let turn = item.heading.map { Int(($0 / 10).rounded()) * 10 }
            let key = "\(item.symbol)|\(item.color)|\(turn ?? -1)|\(item.label ?? "")|\(item.ring)|\(item.size)"
            if let cached = images[key] { return cached }
            let image = Self.draw(item, turn: turn)
            images[key] = image
            return image
        }

        static func draw(_ item: MapItem, turn: Int?) -> UIImage {
            let color = UIColor(Color(hex: item.color))
            if item.ring {
                // Late ring around the line pill, matching the web template.
                let text = (item.label ?? "") as NSString
                let attributes: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: 11, weight: .bold), .foregroundColor: UIColor.black,
                ]
                let size = text.size(withAttributes: attributes)
                let pill = CGRect(x: 3, y: 5, width: max(size.width + 8, 18), height: 18)
                let bounds = CGRect(x: 0, y: 0, width: pill.width + 6, height: 28)
                return UIGraphicsImageRenderer(bounds: bounds).image { context in
                    let c = context.cgContext
                    let ringColor = UIColor(Color(hex: 0xFF6469))
                    c.setShadow(offset: .zero, blur: 5, color: ringColor.cgColor)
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
                }
            }
            if let label = item.label, !label.isEmpty {
                let attributes: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: 12, weight: .bold), .foregroundColor: UIColor.black,
                ]
                let text = label as NSString
                let size = text.size(withAttributes: attributes)
                let bounds = CGRect(x: 0, y: 0, width: max(size.width + 10, 22), height: 20)
                return UIGraphicsImageRenderer(bounds: bounds).image { _ in
                    color.setFill()
                    UIBezierPath(roundedRect: bounds, cornerRadius: 10).fill()
                    text.draw(at: CGPoint(x: (bounds.width - size.width) / 2, y: (20 - size.height) / 2), withAttributes: attributes)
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
