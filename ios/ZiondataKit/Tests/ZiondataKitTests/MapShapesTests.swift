import MapKit
import XCTest
@testable import ZiondataKit

final class MapShapesTests: XCTestCase {
    private let style = MapShapeStyle(fill: 0x3F6CB5)

    /// Axis-aligned square ring, [lon, lat] pairs, GeoJSON-closed.
    private func square(lon: Double, lat: Double, side: Double) -> [[Double]] {
        [[lon, lat], [lon + side, lat], [lon + side, lat + side], [lon, lat + side], [lon, lat]]
    }

    private func polygon(_ id: String, lon: Double, lat: Double, side: Double,
                         selected: Bool = false) -> MapPolygon {
        MapPolygon(id: id, parts: [MapPolygonPart(outer: square(lon: lon, lat: lat, side: side))],
                   style: style, selected: selected)
    }

    func testContainsInsideAndOutside() {
        let town = polygon("town", lon: 34, lat: 31, side: 1)
        XCTAssertTrue(town.contains(lat: 31.5, lon: 34.5))
        XCTAssertFalse(town.contains(lat: 31.5, lon: 35.5))
        XCTAssertFalse(town.contains(lat: 30.5, lon: 34.5))
        XCTAssertNil(MapPolygon.hitTest(lat: 30.5, lon: 34.5, in: [town]))
    }

    func testHoleIsExcluded() {
        let withHole = MapPolygon(
            id: "holed",
            parts: [MapPolygonPart(outer: square(lon: 34, lat: 31, side: 2),
                                   holes: [square(lon: 34.5, lat: 31.5, side: 1)])],
            style: style)
        XCTAssertTrue(withHole.contains(lat: 31.25, lon: 34.25))
        XCTAssertFalse(withHole.contains(lat: 32, lon: 35))
    }

    func testMultiPartContainsEitherPart() {
        let split = MapPolygon(
            id: "split",
            parts: [MapPolygonPart(outer: square(lon: 34, lat: 31, side: 1)),
                    MapPolygonPart(outer: square(lon: 36, lat: 33, side: 1))],
            style: style)
        XCTAssertTrue(split.contains(lat: 31.5, lon: 34.5))
        XCTAssertTrue(split.contains(lat: 33.5, lon: 36.5))
        XCTAssertFalse(split.contains(lat: 32.5, lon: 35.5))
    }

    func testSmallestPolygonWinsTheTap() {
        // BasketMap's layering: a city outline inside its municipal area.
        let municipal = polygon("municipal", lon: 34, lat: 31, side: 2)
        let city = polygon("city", lon: 34.5, lat: 31.5, side: 1)
        XCTAssertEqual(MapPolygon.hitTest(lat: 32, lon: 35, in: [municipal, city])?.id, "city")
        // Draw order does not rescue the bigger shape.
        XCTAssertEqual(MapPolygon.hitTest(lat: 32, lon: 35, in: [city, municipal])?.id, "city")
        XCTAssertEqual(MapPolygon.hitTest(lat: 31.25, lon: 34.25, in: [municipal, city])?.id, "municipal")
    }

    func testEqualAreaTieGoesToTheTopmost() {
        let under = polygon("under", lon: 34, lat: 31, side: 1)
        let over = polygon("over", lon: 34, lat: 31, side: 1)
        XCTAssertEqual(MapPolygon.hitTest(lat: 31.5, lon: 34.5, in: [under, over])?.id, "over")
    }

    func testGeoJSONInitialisers() {
        let one = MapPolygon(id: "one",
                             geoJSONPolygon: [square(lon: 34, lat: 31, side: 2),
                                              square(lon: 34.5, lat: 31.5, side: 1)],
                             style: style)
        XCTAssertEqual(one.parts.count, 1)
        XCTAssertEqual(one.parts[0].holes.count, 1)
        XCTAssertFalse(one.contains(lat: 32, lon: 35))

        let many = MapPolygon(id: "many",
                              geoJSONMultiPolygon: [[square(lon: 34, lat: 31, side: 1)],
                                                    [square(lon: 36, lat: 33, side: 1),
                                                     square(lon: 36.25, lat: 33.25, side: 0.5)]],
                              style: style)
        XCTAssertEqual(many.parts.count, 2)
        XCTAssertTrue(many.contains(lat: 33.1, lon: 36.1))
        XCTAssertFalse(many.contains(lat: 33.5, lon: 36.5))
    }

    func testMalformedRingsAreDroppedNotDrawn() {
        let broken = MapPolygon(
            id: "broken",
            parts: [MapPolygonPart(outer: [[34, 31], [35, 32]]),
                    MapPolygonPart(outer: [[34], [35, 31],
                                           [Double.nan, 31], [999, 31]])],
            style: style)
        XCTAssertFalse(broken.contains(lat: 31.5, lon: 34.5))
        let map = MKMapView(frame: CGRect(x: 0, y: 0, width: 100, height: 100))
        let coordinator = ZiondataMap(items: []).makeCoordinator()
        coordinator.apply([broken], to: map)
        XCTAssertEqual(map.overlays.count, 0)
    }

    func testCircleContainsAndSmallestWins() {
        let wide = MapCircle(id: "wide", lat: 32.08, lon: 34.78, radiusMetres: 220, style: style)
        let narrow = MapCircle(id: "narrow", lat: 32.08, lon: 34.78, radiusMetres: 60, style: style)
        XCTAssertTrue(wide.contains(lat: 32.08, lon: 34.78))
        // ~111 m north: inside the 220 m disc, outside the 60 m one.
        XCTAssertTrue(wide.contains(lat: 32.081, lon: 34.78))
        XCTAssertFalse(narrow.contains(lat: 32.081, lon: 34.78))
        XCTAssertFalse(wide.contains(lat: 32.09, lon: 34.78))
        XCTAssertEqual(MapCircle.hitTest(lat: 32.08, lon: 34.78, in: [wide, narrow])?.id, "narrow")
        XCTAssertNil(MapCircle.hitTest(lat: 32.09, lon: 34.78, in: [wide, narrow]))
    }

    // MARK: - Coordinator overlay management

    private func makeMap() -> (MKMapView, ZiondataMap.Coordinator) {
        (MKMapView(frame: CGRect(x: 0, y: 0, width: 390, height: 700)),
         ZiondataMap(items: []).makeCoordinator())
    }

    func testApplyReplaceHideAndStackOrder() {
        let (map, coordinator) = makeMap()
        let municipal = polygon("municipal", lon: 34, lat: 31, side: 2)
        let city = polygon("city", lon: 34.5, lat: 31.5, side: 1)
        let disc = MapCircle(id: "disc", lat: 32, lon: 35, radiusMetres: 220, style: style)
        let line = MapLine(id: "route", path: [[34, 31], [35, 32]])
        coordinator.apply([municipal, city], to: map)
        coordinator.apply([disc], to: map)
        coordinator.apply([line], to: map)
        XCTAssertEqual(map.overlays.count, 4)
        XCTAssertTrue(map.overlays[0] is MKPolygon)
        XCTAssertTrue(map.overlays[1] is MKPolygon)
        XCTAssertTrue(map.overlays[2] is MKCircle)
        XCTAssertTrue(map.overlays[3] is MKPolyline)

        // Replacing the line must not wipe the shapes under it.
        let shapeIDs = map.overlays.prefix(3).map(ObjectIdentifier.init)
        coordinator.apply([MapLine(id: "route", path: [[34, 31], [36, 33]])], to: map)
        XCTAssertEqual(map.overlays.count, 4)
        XCTAssertEqual(map.overlays.prefix(3).map(ObjectIdentifier.init), shapeIDs)

        // Hiding a layer is passing [].
        coordinator.apply([MapPolygon](), to: map)
        XCTAssertEqual(map.overlays.count, 2)
        coordinator.apply([MapCircle](), to: map)
        XCTAssertEqual(map.overlays.count, 1)
    }

    func testStyleOnlyChangeKeepsTheOverlay() {
        let (map, coordinator) = makeMap()
        coordinator.apply([polygon("town", lon: 34, lat: 31, side: 1)], to: map)
        let before = map.overlays.map(ObjectIdentifier.init)
        var recoloured = polygon("town", lon: 34, lat: 31, side: 1)
        recoloured.style = MapShapeStyle(fill: 0xD63B3B, fillAlpha: 0.5)
        coordinator.apply([recoloured], to: map)
        XCTAssertEqual(map.overlays.map(ObjectIdentifier.init), before)
        let renderer = coordinator.mapView(map, rendererFor: map.overlays[0]) as? MKPolygonRenderer
        XCTAssertEqual(renderer?.fillColor, UIColor(red: 0xD6 / 255, green: 0x3B / 255,
                                                    blue: 0x3B / 255, alpha: 0.5))
    }

    func testSelectedPolygonGainsARingOverNeighbours() {
        let (map, coordinator) = makeMap()
        let a = polygon("a", lon: 34, lat: 31, side: 1)
        let b = polygon("b", lon: 35, lat: 31, side: 1)
        coordinator.apply([a, b], to: map)
        XCTAssertEqual(map.overlays.count, 2)
        coordinator.apply([polygon("a", lon: 34, lat: 31, side: 1, selected: true), b], to: map)
        XCTAssertEqual(map.overlays.count, 3)
        // The ring is the topmost polygon overlay.
        let ringRenderer = coordinator.mapView(map, rendererFor: map.overlays[2]) as? MKPolygonRenderer
        XCTAssertNil(ringRenderer?.fillColor)
        XCTAssertEqual(ringRenderer?.lineWidth, 2.8)
        coordinator.apply([a, b], to: map)
        XCTAssertEqual(map.overlays.count, 2)
    }

    func testReorderRestacksWithoutRebuilding() {
        let (map, coordinator) = makeMap()
        let a = polygon("a", lon: 34, lat: 31, side: 1)
        let b = polygon("b", lon: 35, lat: 31, side: 1)
        coordinator.apply([a, b], to: map)
        let before = map.overlays.map(ObjectIdentifier.init)
        coordinator.apply([b, a], to: map)
        XCTAssertEqual(map.overlays.map(ObjectIdentifier.init), Array(before.reversed()))
    }

    func testDuplicateIDsAreIgnoredAfterTheFirst() {
        let (map, coordinator) = makeMap()
        coordinator.apply([polygon("town", lon: 34, lat: 31, side: 1),
                           polygon("town", lon: 36, lat: 33, side: 1)], to: map)
        XCTAssertEqual(map.overlays.count, 1)
        XCTAssertEqual(coordinator.hitShape(lat: 31.5, lon: 34.5), .polygon("town"))
        XCTAssertNil(coordinator.hitShape(lat: 33.5, lon: 36.5))
    }

    func testDuplicateCircleIDsAreIgnoredAfterTheFirst() {
        let (map, coordinator) = makeMap()
        coordinator.apply([MapCircle(id: "disc", lat: 32, lon: 35, radiusMetres: 220, style: style),
                           MapCircle(id: "disc", lat: 33, lon: 36, radiusMetres: 220, style: style)], to: map)
        XCTAssertEqual(map.overlays.count, 1)
        XCTAssertEqual(coordinator.hitShape(lat: 32, lon: 35), .circle("disc"))
        XCTAssertNil(coordinator.hitShape(lat: 33, lon: 36))
    }

    func testNonFiniteCirclesAreNeverDrawnOrHit() {
        let invalid = [
            MapCircle(id: "inf-radius", lat: 32, lon: 35, radiusMetres: .infinity, style: style),
            MapCircle(id: "nan-radius", lat: 32, lon: 35, radiusMetres: .nan, style: style),
            MapCircle(id: "nan-centre", lat: .nan, lon: 35, radiusMetres: 220, style: style),
            MapCircle(id: "inf-centre", lat: 32, lon: .infinity, radiusMetres: 220, style: style),
            MapCircle(id: "off-globe", lat: 999, lon: 35, radiusMetres: 220, style: style),
            MapCircle(id: "zero", lat: 32, lon: 35, radiusMetres: 0, style: style),
        ]
        for circle in invalid {
            XCTAssertFalse(circle.contains(lat: 32, lon: 35), circle.id)
            XCTAssertNil(MapCircle.hitTest(lat: 32, lon: 35, in: [circle]), circle.id)
        }
        // An infinite radius must not swallow taps anywhere else either.
        XCTAssertNil(MapCircle.hitTest(lat: 0, lon: 0, in: invalid))

        let (map, coordinator) = makeMap()
        coordinator.apply(invalid, to: map)
        XCTAssertEqual(map.overlays.count, 0)
        XCTAssertNil(coordinator.hitShape(lat: 32, lon: 35))

        // The same id becoming valid draws; becoming invalid undraws.
        coordinator.apply([MapCircle(id: "inf-radius", lat: 32, lon: 35,
                                     radiusMetres: 220, style: style)], to: map)
        XCTAssertEqual(map.overlays.count, 1)
        XCTAssertEqual(coordinator.hitShape(lat: 32, lon: 35), .circle("inf-radius"))
        coordinator.apply([MapCircle(id: "inf-radius", lat: .nan, lon: 35,
                                     radiusMetres: 220, style: style)], to: map)
        XCTAssertEqual(map.overlays.count, 0)
        XCTAssertNil(coordinator.hitShape(lat: 32, lon: 35))
    }

    func testNonFiniteStyleValuesAreSanitisedWhenDrawn() {
        let (map, coordinator) = makeMap()
        var town = polygon("town", lon: 34, lat: 31, side: 1)
        town.style = MapShapeStyle(fill: 0x3F6CB5, fillAlpha: .nan,
                                   strokeAlpha: .infinity, lineWidth: .nan)
        coordinator.apply([town], to: map)
        let renderer = coordinator.mapView(map, rendererFor: map.overlays[0]) as? MKPolygonRenderer
        XCTAssertEqual(renderer?.fillColor?.cgColor.alpha, 0)
        XCTAssertEqual(renderer?.strokeColor?.cgColor.alpha, 1)
        XCTAssertEqual(renderer?.lineWidth, 0)

        // A selected circle with an infinite width still gets the
        // 2.8pt selected minimum, not an infinite stroke.
        coordinator.apply([MapCircle(id: "disc", lat: 32, lon: 35, radiusMetres: 220,
                                     style: MapShapeStyle(fill: 0x3F6CB5, fillAlpha: -.infinity,
                                                          lineWidth: .infinity),
                                     selected: true)], to: map)
        let circleRenderer = coordinator.mapView(map, rendererFor: map.overlays[1]) as? MKCircleRenderer
        XCTAssertEqual(circleRenderer?.fillColor?.cgColor.alpha, 0)
        XCTAssertEqual(circleRenderer?.lineWidth, 2.8)
    }

    func testPinHitRectGrowsToMinimumTouchTarget() {
        let small = ZiondataMap.Coordinator.pinHitRect(
            for: CGRect(x: 100, y: 100, width: 20, height: 28))
        XCTAssertEqual(small, CGRect(x: 88, y: 92, width: 44, height: 44))
        let large = CGRect(x: 0, y: 0, width: 60, height: 50)
        XCTAssertEqual(ZiondataMap.Coordinator.pinHitRect(for: large), large)
    }

    func testShapeTapWiresToDoubleTapWhenFindable() {
        let (map, coordinator) = makeMap()
        let doubleTap = UITapGestureRecognizer()
        doubleTap.numberOfTapsRequired = 2
        map.addGestureRecognizer(doubleTap)
        coordinator.installShapeTap(on: map)
        XCTAssertTrue(coordinator.doubleTapWired)
    }

    func testFallbackTapDispatchIsCancelledBySecondTap() {
        // No double-tap recognizer on this map, so the coordinator
        // takes the delayed-dispatch route.
        var selected: [String] = []
        let map = MKMapView(frame: CGRect(x: 0, y: 0, width: 390, height: 700))
        map.setRegion(MKCoordinateRegion(center: CLLocationCoordinate2D(latitude: 31.5, longitude: 34.5),
                                         span: MKCoordinateSpan(latitudeDelta: 2, longitudeDelta: 2)),
                      animated: false)
        let coordinator = ZiondataMap(items: [], onSelectPolygon: { selected.append($0) }).makeCoordinator()
        coordinator.shapeTapDelay = 0.05
        coordinator.installShapeTap(on: map)
        XCTAssertFalse(coordinator.doubleTapWired)
        coordinator.apply([polygon("town", lon: 34, lat: 31, side: 1)], to: map)
        let centre = CGPoint(x: 195, y: 350)

        // Double tap: the second tap cancels the pending selection.
        coordinator.handleShapeTap(at: centre, in: map)
        coordinator.handleShapeTap(at: centre, in: map)
        let settled = expectation(description: "double tap settles")
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { settled.fulfill() }
        wait(for: [settled], timeout: 2)
        XCTAssertEqual(selected, [])

        // A quick second tap far away is a new single tap: the first
        // selection fires at once instead of being dropped.
        coordinator.handleShapeTap(at: centre, in: map)
        coordinator.handleShapeTap(at: CGPoint(x: 10, y: 10), in: map)
        XCTAssertEqual(selected, ["town"])
        let settledAgain = expectation(description: "far tap settles")
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { settledAgain.fulfill() }
        wait(for: [settledAgain], timeout: 2)
        XCTAssertEqual(selected, ["town"])

        // Single tap: selection fires after the delay.
        coordinator.handleShapeTap(at: centre, in: map)
        let fired = expectation(description: "single tap fires")
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { fired.fulfill() }
        wait(for: [fired], timeout: 2)
        XCTAssertEqual(selected, ["town", "town"])
    }

    func testCircleWinsOverPolygonAndHitShapeMissesEmptyMap() {
        let (map, coordinator) = makeMap()
        coordinator.apply([polygon("town", lon: 34, lat: 31, side: 2)], to: map)
        coordinator.apply([MapCircle(id: "disc", lat: 32, lon: 35, radiusMetres: 220, style: style)], to: map)
        XCTAssertEqual(coordinator.hitShape(lat: 32, lon: 35), .circle("disc"))
        XCTAssertEqual(coordinator.hitShape(lat: 31.25, lon: 34.25), .polygon("town"))
        XCTAssertNil(coordinator.hitShape(lat: 30, lon: 34))
    }

    // MARK: - Performance at real counts (synthetic geometry)
    //
    // BasketMap's effective geometry is 256 areas / 507 parts / 46,940
    // vertices; Nadlan's bundled shapes are 876 towns + 1,352 hoods /
    // 2,312 parts / 53,758 vertices. These tests build blobby rings at
    // exactly those counts over Israel's bounding box and print the
    // timings (grep PERF in the test log). Numbers are from the
    // simulator on the build Mac, not a phone.

    private func synthetic(polygons polygonCount: Int, parts partCount: Int,
                           vertices vertexCount: Int, idPrefix: String = "p") -> [MapPolygon] {
        let partsPerPolygon = (0..<polygonCount).map { i in
            partCount / polygonCount + (i < partCount % polygonCount ? 1 : 0)
        }
        let verticesPerPart = (0..<partCount).map { i in
            vertexCount / partCount + (i < vertexCount % partCount ? 1 : 0)
        }
        var polygons: [MapPolygon] = []
        var partIndex = 0
        for i in 0..<polygonCount {
            // Grid of centres over Israel: lon 34.2...35.9, lat 29.5...33.3.
            let columns = 40
            let centreLon = 34.2 + 1.7 * Double(i % columns) / Double(columns)
            let centreLat = 29.5 + 3.8 * Double(i / columns % 50) / 50
            var parts: [MapPolygonPart] = []
            for _ in 0..<partsPerPolygon[i] {
                let vertices = verticesPerPart[partIndex]
                partIndex += 1
                let radius = 0.02 + 0.01 * Double(i % 7) / 7
                let ring = (0..<vertices).map { v -> [Double] in
                    let angle = 2 * Double.pi * Double(v) / Double(vertices)
                    let wobble = 1 + 0.3 * sin(angle * 3 + Double(i))
                    return [centreLon + radius * wobble * cos(angle),
                            centreLat + radius * wobble * sin(angle)]
                }
                parts.append(MapPolygonPart(outer: ring))
            }
            polygons.append(MapPolygon(id: "\(idPrefix)\(i)", parts: parts, style: style))
        }
        return polygons
    }

    private func timed(_ label: String, _ work: () -> Void) {
        let start = Date()
        work()
        print("PERF \(label): \(String(format: "%.1f", Date().timeIntervalSince(start) * 1000)) ms")
    }

    func testPerformanceBasketMapScale() {
        let polygons = synthetic(polygons: 256, parts: 507, vertices: 46_940)
        let (map, coordinator) = makeMap()
        timed("basket apply 256 polygons/507 parts/46940 vertices") {
            coordinator.apply(polygons, to: map)
        }
        XCTAssertEqual(map.overlays.count, 507)

        // Metric switch: every fill recolours, geometry untouched.
        let recoloured = polygons.map { polygon -> MapPolygon in
            var polygon = polygon
            polygon.style = MapShapeStyle(fill: 0xD63B3B)
            return polygon
        }
        let before = map.overlays.map(ObjectIdentifier.init)
        timed("basket recolour all") { coordinator.apply(recoloured, to: map) }
        XCTAssertEqual(map.overlays.map(ObjectIdentifier.init), before)

        timed("basket unchanged re-apply") { coordinator.apply(recoloured, to: map) }

        // 1,000 taps across the country.
        var hits = 0
        timed("basket 1000 hit tests") {
            for i in 0..<1000 {
                let lat = 29.5 + 3.8 * Double(i % 100) / 100
                let lon = 34.2 + 1.7 * Double(i / 100) / 10
                if coordinator.hitShape(lat: lat, lon: lon) != nil { hits += 1 }
            }
        }
        print("PERF basket hit-test hits: \(hits)/1000")
    }

    func testPerformanceNadlanScale() {
        let polygons = synthetic(polygons: 876 + 1_352, parts: 959 + 1_353, vertices: 30_999 + 22_759)
        let (map, coordinator) = makeMap()
        timed("nadlan apply 2228 polygons/2312 parts/53758 vertices") {
            coordinator.apply(polygons, to: map)
        }
        XCTAssertEqual(map.overlays.count, 2_312)

        var hits = 0
        timed("nadlan 1000 hit tests") {
            for i in 0..<1000 {
                let lat = 29.5 + 3.8 * Double(i % 100) / 100
                let lon = 34.2 + 1.7 * Double(i / 100) / 10
                if coordinator.hitShape(lat: lat, lon: lon) != nil { hits += 1 }
            }
        }
        print("PERF nadlan hit-test hits: \(hits)/1000")

        // The planned real use is towns plus the selected town's hoods,
        // not every hood at once: towns alone, then ~100 hoods on top.
        let towns = synthetic(polygons: 876, parts: 959, vertices: 30_999, idPrefix: "t")
        let (townMap, townCoordinator) = makeMap()
        timed("nadlan towns-only apply 876 polygons/959 parts/30999 vertices") {
            townCoordinator.apply(towns, to: townMap)
        }
        let hoods = synthetic(polygons: 100, parts: 100, vertices: 1_700, idPrefix: "h")
        timed("nadlan add 100 hoods over towns") {
            townCoordinator.apply(towns + hoods, to: townMap)
        }
        XCTAssertEqual(townMap.overlays.count, 959 + 100)

        // Draw every overlay's path once at country zoom into an
        // offscreen context: a proxy for first-render cost, not a
        // frame time (MapKit tiles and compositing are not in it).
        let mapRect = MKMapRect(origin: MKMapPoint(CLLocationCoordinate2D(latitude: 33.3, longitude: 34.2)),
                                size: MKMapSize(width: 0, height: 0))
        let southEast = MKMapPoint(CLLocationCoordinate2D(latitude: 29.5, longitude: 35.9))
        let country = MKMapRect(x: mapRect.origin.x, y: mapRect.origin.y,
                                width: southEast.x - mapRect.origin.x,
                                height: southEast.y - mapRect.origin.y)
        let zoomScale = CGFloat(390) / CGFloat(country.width)
        timed("nadlan draw all 2312 overlay paths at country zoom") {
            let renderer = UIGraphicsImageRenderer(size: CGSize(width: 390, height: 700))
            _ = renderer.image { context in
                for overlay in map.overlays {
                    coordinator.mapView(map, rendererFor: overlay)
                        .draw(country, zoomScale: zoomScale, in: context.cgContext)
                }
            }
        }
    }
}
