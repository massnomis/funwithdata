import XCTest
import ZiondataKit
@testable import Bus2

/// Vehicle details by plate: same contract as the bus2 website
/// (vehicle_plate/year/country/flag/propulsion/seats/accessible/urban).
final class VehicleTests: XCTestCase {
    private func decode(_ json: String) throws -> Bus {
        try APIClient.decoder().decode(Bus.self, from: Data(json.utf8))
    }

    private func bus(accessible: Bool?, propulsion: String?) -> Bus {
        Bus(id: "v", lat: 32.08, lon: 34.78, speed: 20, line: "5", lineRef: nil,
            operatorRef: nil, operatorName: nil, from: nil, to: "Dest", at: nil,
            delayMin: nil, vehiclePlate: "696-31-903", vehicleYear: 2024,
            vehicleCountry: "סין", vehicleFlag: "🇨🇳",
            vehiclePropulsion: propulsion, vehicleSeats: 35,
            vehicleAccessible: accessible, vehicleUrban: accessible)
    }

    func testDecodesWebContract() throws {
        let bus = try decode("""
        {"id": "v", "lat": 1, "lon": 2, "line": "36",
         "vehicle_plate": "696-31-903", "vehicle_year": 2024,
         "vehicle_country": "סין", "vehicle_flag": "🇨🇳",
         "vehicle_propulsion": "electric", "vehicle_seats": 35,
         "vehicle_accessible": true, "vehicle_urban": true}
        """)
        XCTAssertEqual(bus.vehiclePlate, "696-31-903")
        XCTAssertEqual(bus.vehicleYear, 2024)
        XCTAssertEqual(bus.vehicleCountry, "סין")
        XCTAssertEqual(bus.vehicleFlag, "🇨🇳")
        XCTAssertEqual(bus.vehiclePropulsion, "electric")
        XCTAssertEqual(bus.vehicleSeats, 35)
        XCTAssertEqual(bus.vehicleAccessible, true)
        XCTAssertEqual(bus.vehicleUrban, true)
    }

    func testOldPayloadAndNullsDecodeAsUnknown() throws {
        let old = try decode(#"{"id": "v", "lat": 1, "lon": 2}"#)
        XCTAssertNil(old.vehiclePlate)
        XCTAssertNil(old.vehicleAccessible)
        let nulls = try decode("""
        {"id": "v", "lat": 1, "lon": 2, "vehicle_plate": null,
         "vehicle_year": null, "vehicle_accessible": null,
         "vehicle_propulsion": null, "vehicle_seats": null}
        """)
        XCTAssertNil(nulls.vehicleYear)
        XCTAssertNil(nulls.vehicleAccessible)
        XCTAssertNil(VehicleRules.detailLine(nulls))
    }

    func testJunkVehicleFieldsDropToUnknownNotFeedFailure() throws {
        let bus = try decode("""
        {"id": "v", "lat": 1, "lon": 2, "vehicle_plate": "  ",
         "vehicle_year": "2020.5", "vehicle_seats": 0,
         "vehicle_accessible": "yes", "vehicle_urban": 7}
        """)
        XCTAssertNil(bus.vehiclePlate)
        XCTAssertNil(bus.vehicleYear)
        XCTAssertNil(bus.vehicleSeats)
        XCTAssertNil(bus.vehicleAccessible)
        XCTAssertNil(bus.vehicleUrban)
        // Text spellings the web also accepts still decode.
        let text = try decode("""
        {"id": "v", "lat": 1, "lon": 2, "vehicle_year": "2021",
         "vehicle_accessible": "true"}
        """)
        XCTAssertEqual(text.vehicleYear, 2021)
        XCTAssertEqual(text.vehicleAccessible, true)
    }

    func testFiltersAreAndCombinableAndUnknownNeverMatches() {
        let electricAccessible = bus(accessible: true, propulsion: "electric")
        let dieselAccessible = bus(accessible: true, propulsion: "diesel")
        let electricUnknown = bus(accessible: nil, propulsion: "חשמל")
        let unknown = bus(accessible: nil, propulsion: nil)

        XCTAssertTrue(VehicleRules.matches(unknown, accessibleOnly: false, electricOnly: false))
        XCTAssertTrue(VehicleRules.matches(electricAccessible, accessibleOnly: true, electricOnly: true))
        XCTAssertFalse(VehicleRules.matches(dieselAccessible, accessibleOnly: true, electricOnly: true))
        XCTAssertTrue(VehicleRules.matches(dieselAccessible, accessibleOnly: true, electricOnly: false))
        XCTAssertFalse(VehicleRules.matches(electricUnknown, accessibleOnly: true, electricOnly: false))
        XCTAssertTrue(VehicleRules.matches(electricUnknown, accessibleOnly: false, electricOnly: true))
        XCTAssertFalse(VehicleRules.matches(unknown, accessibleOnly: true, electricOnly: false))
        XCTAssertFalse(VehicleRules.matches(unknown, accessibleOnly: false, electricOnly: true))
    }

    func testDetailLineAndDetailsOffKeepsPlateOnly() {
        let bus = bus(accessible: true, propulsion: "electric")
        let line = VehicleRules.detailLine(bus) ?? ""
        XCTAssertTrue(line.hasPrefix("696-31-903"), line)
        XCTAssertTrue(line.contains("2024"), line)
        XCTAssertTrue(line.contains("🇨🇳 סין"), line)
        XCTAssertTrue(line.contains("♿"), line)
        XCTAssertTrue(line.contains("⚡"), line)
        XCTAssertTrue(line.contains("35"), line)
        XCTAssertEqual(VehicleRules.detailLine(bus, detailsOn: false), "696-31-903")
    }

    func testNoAccessibleClaimAndFlagNeedsCountry() {
        // Intercity/unknown accessibility is never claimed.
        let intercity = bus(accessible: nil, propulsion: "diesel")
        XCTAssertFalse((VehicleRules.detailLine(intercity) ?? "").contains("♿"))
        // A flag without its country name never appears.
        var flagOnly = bus(accessible: true, propulsion: "electric")
        flagOnly.vehicleCountry = nil
        XCTAssertFalse((VehicleRules.detailLine(flagOnly) ?? "").contains("🇨🇳"))
        // Raw propulsion text (CNG) passes through as sent.
        let cng = bus(accessible: true, propulsion: "גז טבעי דחוס")
        XCTAssertTrue((VehicleRules.detailLine(cng) ?? "").contains("גז טבעי דחוס"))
        XCTAssertEqual(VehicleRules.propulsionKind("דיזל"), "diesel")
        XCTAssertNil(VehicleRules.propulsionKind(""))
        XCTAssertNil(VehicleRules.propulsionKind(nil))
    }
}
