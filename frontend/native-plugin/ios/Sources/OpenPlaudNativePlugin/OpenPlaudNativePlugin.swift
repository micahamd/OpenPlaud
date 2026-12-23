import Foundation
import Capacitor

@objc(OpenPlaudNativePlugin)
public class OpenPlaudNativePlugin: CAPPlugin, CAPBridgedPlugin {
    public let identifier = "OpenPlaudNativePlugin"
    public let jsName = "OpenPlaudNative"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "health", returnType: CAPPluginReturnPromise)
    ]

    @objc func health(_ call: CAPPluginCall) {
        call.resolve([
            "status": "ok",
            "version": "0.1.0-ios-scaffold"
        ])
    }
}
