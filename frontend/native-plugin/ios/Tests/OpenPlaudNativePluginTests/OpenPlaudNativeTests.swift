import XCTest
@testable import OpenPlaudNativePlugin

final class OpenPlaudNativeTests: XCTestCase {
    func testPluginMetadata() {
        let plugin = OpenPlaudNativePlugin()
        XCTAssertEqual(plugin.identifier, "OpenPlaudNativePlugin")
        XCTAssertEqual(plugin.jsName, "OpenPlaudNative")
    }
}
