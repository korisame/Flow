import AppKit
import Foundation
import Darwin
import FlowCore

enum LaunchAgentManager {
    static let label = "com.shaun.flowswift"
    static let legacyLabels = ["com.shaun.flow.manual"]

    static var plistURL: URL {
        plistURL(for: label)
    }

    static func plistURL(for agentLabel: String) -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/\(agentLabel).plist")
    }

    static var stderrLogPath: String {
        FlowConfig.flowDir.appendingPathComponent("launchagent-stderr.log").path
    }

    static func isInstalled() -> Bool {
        FileManager.default.fileExists(atPath: plistURL.path)
    }

    static func appBundlePath() -> String {
        let exe = Bundle.main.executablePath ?? CommandLine.arguments[0]
        if let r = exe.range(of: ".app/Contents/") {
            return String(exe[..<r.lowerBound]) + ".app"
        }
        return exe
    }

    static func programExecutablePath() -> String {
        let bundle = appBundlePath()
        if bundle.hasSuffix(".app") {
            let macOSDir = bundle + "/Contents/MacOS"
            let binary = (try? FileManager.default.contentsOfDirectory(atPath: macOSDir).first) ?? "FlowApp"
            return "\(macOSDir)/\(binary)"
        }
        return bundle
    }

    static func setEnabled(_ enable: Bool) {
        let fm = FileManager.default
        if enable {
            try? fm.createDirectory(at: plistURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.createDirectory(at: FlowConfig.flowDir, withIntermediateDirectories: true)
            for legacy in legacyLabels {
                runLaunchctl(["bootout", "gui/\(getuid())/\(legacy)"])
                try? fm.removeItem(at: plistURL(for: legacy))
            }
            let plist: [String: Any] = [
                "Label": label,
                "ProgramArguments": [programExecutablePath()],
                "RunAtLoad": true,
                "KeepAlive": ["SuccessfulExit": false],
                "ProcessType": "Interactive",
                "ThrottleInterval": 3,
                "StandardErrorPath": stderrLogPath,
            ]
            if let data = try? PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0) {
                try? data.write(to: plistURL, options: .atomic)
                runLaunchctl(["bootout", "gui/\(getuid())/\(label)"])
                runLaunchctl(["bootstrap", "gui/\(getuid())", plistURL.path])
            }
        } else {
            for legacy in legacyLabels {
                runLaunchctl(["bootout", "gui/\(getuid())/\(legacy)"])
                try? fm.removeItem(at: plistURL(for: legacy))
            }
            runLaunchctl(["bootout", "gui/\(getuid())/\(label)"])
            try? fm.removeItem(at: plistURL)
        }
    }

    static func ensureStderrPathIfInstalled() {
        guard isInstalled(),
              let data = try? Data(contentsOf: plistURL),
              var plist = (try? PropertyListSerialization.propertyList(from: data, format: nil)) as? [String: Any],
              plist["StandardErrorPath"] == nil else {
            return
        }
        plist["StandardErrorPath"] = stderrLogPath
        if let updated = try? PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0) {
            try? updated.write(to: plistURL, options: .atomic)
        }
    }

    @MainActor
    static func restartApp() {
        let pid = String(getpid())
        let bundle = appBundlePath()
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        p.arguments = [
            "-c",
            "while /bin/kill -0 \"$1\" 2>/dev/null; do /bin/sleep 0.2; done; /bin/sleep 0.3; /usr/bin/open -a \"$2\"",
            "_",
            pid,
            bundle,
        ]
        try? p.run()
        NSApp.terminate(nil)
    }

    private static func runLaunchctl(_ arguments: [String]) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        p.arguments = arguments
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try? p.run()
        p.waitUntilExit()
    }
}
