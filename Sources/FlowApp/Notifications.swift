import Foundation
@preconcurrency import UserNotifications
import FlowCore

/// Delivers macOS user notifications via `UNUserNotificationCenter` when running
/// inside an `.app` bundle, and safely falls back to logging in CLI/test binaries.
final class FlowNotifier: @unchecked Sendable {
    static let shared = FlowNotifier()
    @MainActor private var requestedAuth = false

    private var isBundledApp: Bool {
        Bundle.main.bundleURL.pathExtension == "app"
    }

    func post(title: String, message: String, appName: String = "Flow") {
        flowLog("[notify] \(title): \(message)")
        Task { @MainActor in
            self.deliverIfBundled(title: title, message: message, appName: appName)
        }
    }

    @MainActor
    private func deliverIfBundled(title: String, message: String, appName: String) {
        guard isBundledApp else { return }
        let center = UNUserNotificationCenter.current()
        if !requestedAuth {
            requestedAuth = true
            center.requestAuthorization(options: [.alert, .sound]) { _, _ in }
        }
        let content = UNMutableNotificationContent()
        content.title = appName
        content.subtitle = title
        content.body = message
        let request = UNNotificationRequest(
            identifier: "flow-\(UUID().uuidString)",
            content: content,
            trigger: nil
        )
        center.add(request) { error in
            if let error {
                flowLog("[notify] UNUserNotificationCenter error: \(error.localizedDescription)")
            }
        }
    }
}
