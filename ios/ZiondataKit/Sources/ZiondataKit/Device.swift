import CoreLocation
import Foundation
import Observation

/// Debug launch arguments (`-tab board`) so screenshots can open any screen. Ignored in release builds.
public enum Launch {
    public static func value(_ name: String) -> String? {
        #if DEBUG
        return UserDefaults.standard.string(forKey: name)
        #else
        return nil
        #endif
    }
}

/// The phone's location, asked for only when a screen needs it.
@MainActor @Observable
public final class LocationProvider: NSObject, CLLocationManagerDelegate {
    public private(set) var location: CLLocation?
    public private(set) var status: CLAuthorizationStatus
    public private(set) var error: String?
    @ObservationIgnored private let manager = CLLocationManager()

    public override init() {
        status = manager.authorizationStatus
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
    }

    public var isAllowed: Bool { status == .authorizedWhenInUse || status == .authorizedAlways }
    public var isDenied: Bool { status == .denied || status == .restricted }

    public func request() {
        error = nil
        if status == .notDetermined { manager.requestWhenInUseAuthorization() }
        else if isAllowed { manager.requestLocation() }
    }

    public nonisolated func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let new = manager.authorizationStatus
        Task { @MainActor in
            self.status = new
            if self.isAllowed { self.manager.requestLocation() }
        }
    }

    public nonisolated func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        let last = locations.last
        Task { @MainActor in self.location = last }
    }

    public nonisolated func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        let message = error.localizedDescription
        Task { @MainActor in self.error = message }
    }
}

/// A short list kept on the phone (saved stops, lines, basket).
@MainActor @Observable
public final class SavedList<Element: Codable & Identifiable> {
    public private(set) var items: [Element]
    @ObservationIgnored private let key: String
    @ObservationIgnored private let defaults: UserDefaults

    public init(key: String, defaults: UserDefaults = .standard) {
        self.key = key
        self.defaults = defaults
        items = defaults.data(forKey: key).flatMap { try? JSONDecoder().decode([Element].self, from: $0) } ?? []
    }

    public func contains(_ id: Element.ID) -> Bool { items.contains { $0.id == id } }

    public func toggle(_ element: Element) {
        if contains(element.id) { remove(element.id) } else { upsert(element) }
    }

    public func upsert(_ element: Element) {
        if let index = items.firstIndex(where: { $0.id == element.id }) { items[index] = element }
        else { items.append(element) }
        persist()
    }

    public func remove(_ id: Element.ID) {
        items.removeAll { $0.id == id }
        persist()
    }

    public func replaceAll(_ new: [Element]) {
        items = new
        persist()
    }

    private func persist() {
        defaults.set(try? JSONEncoder().encode(items), forKey: key)
    }
}
