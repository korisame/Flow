import Foundation

/// Metadata describing an available newer GitHub Release of Flow.
public struct FlowUpdateInfo: Equatable, Sendable {
    public let version: String
    public let releaseURL: URL
    public let notes: String?

    public init(version: String, releaseURL: URL, notes: String? = nil) {
        self.version = version
        self.releaseURL = releaseURL
        self.notes = notes
    }
}

/// Lightweight 24h-throttled update checker against GitHub Releases (zero dependencies).
public enum FlowUpdateChecker: Sendable {
    public static let latestReleaseAPIURL = URL(string: "https://api.github.com/repos/korisame/Flow/releases/latest")!
    public static let checkIntervalSeconds: TimeInterval = 86_400

    public static func isNewerVersion(_ candidate: String, than current: String) -> Bool {
        let candParts = numericVersionComponents(candidate)
        let currParts = numericVersionComponents(current)
        let count = max(candParts.count, currParts.count)
        guard count > 0 else { return false }
        for i in 0..<count {
            let c = i < candParts.count ? candParts[i] : 0
            let cur = i < currParts.count ? currParts[i] : 0
            if c != cur { return c > cur }
        }
        return false
    }

    public static func parseReleaseJSON(_ data: Data, currentVersion: String) -> FlowUpdateInfo? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if (obj["draft"] as? Bool) == true || (obj["prerelease"] as? Bool) == true {
            return nil
        }
        guard let tag = obj["tag_name"] as? String else { return nil }
        let version = cleanedVersionString(tag)
        guard !version.isEmpty, isNewerVersion(version, than: currentVersion) else {
            return nil
        }
        let urlStr = (obj["html_url"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard let url = URL(string: urlStr), !urlStr.isEmpty else {
            return nil
        }
        let notes = (obj["body"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        return FlowUpdateInfo(version: version, releaseURL: url, notes: notes)
    }

    public static func checkLatest(currentVersion: String) async throws -> FlowUpdateInfo? {
        var req = URLRequest(url: latestReleaseAPIURL)
        req.timeoutInterval = 8
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("FlowSwift/\(currentVersion)", forHTTPHeaderField: "User-Agent")
        let (data, response) = try await URLSession.shared.data(for: req)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw NSError(domain: "FlowUpdate", code: http.statusCode)
        }
        return parseReleaseJSON(data, currentVersion: currentVersion)
    }

    public static func checkIfDue(
        currentVersion: String,
        cfg: FlowConfig,
        force: Bool = false
    ) async -> FlowUpdateInfo? {
        if ProcessInfo.processInfo.environment["FLOW_SMOKE_TEST"] == "1" {
            return nil
        }

        if !force {
            guard cfg.checkUpdates else { return nil }
            let lastCheck = cfg.double("last_update_check", default: 0)
            let now = Date().timeIntervalSince1970
            if lastCheck > 0, (now - lastCheck) < checkIntervalSeconds {
                return cachedUpdate(cfg: cfg, currentVersion: currentVersion)
            }
        }

        cfg.set("last_update_check", Date().timeIntervalSince1970)
        do {
            let info = try await checkLatest(currentVersion: currentVersion)
            persistCache(info, cfg: cfg)
            return info
        } catch {
            return cachedUpdate(cfg: cfg, currentVersion: currentVersion)
        }
    }

    private static func cachedUpdate(cfg: FlowConfig, currentVersion: String) -> FlowUpdateInfo? {
        guard let v = cfg.string("available_update_version")?.trimmingCharacters(in: .whitespacesAndNewlines),
              !v.isEmpty,
              isNewerVersion(v, than: currentVersion),
              let urlStr = cfg.string("available_update_url")?.trimmingCharacters(in: .whitespacesAndNewlines),
              let url = URL(string: urlStr), !urlStr.isEmpty else {
            return nil
        }
        return FlowUpdateInfo(version: v, releaseURL: url, notes: nil)
    }

    private static func persistCache(_ info: FlowUpdateInfo?, cfg: FlowConfig) {
        if let info {
            cfg.set("available_update_version", info.version)
            cfg.set("available_update_url", info.releaseURL.absoluteString)
        } else {
            cfg.set("available_update_version", "")
            cfg.set("available_update_url", "")
        }
    }

    private static func cleanedVersionString(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("v") || s.hasPrefix("V") {
            s.removeFirst()
        }
        return s
    }

    private static func numericVersionComponents(_ raw: String) -> [Int] {
        let cleaned = cleanedVersionString(raw)
        let core = cleaned.split(separator: "-", maxSplits: 1).first.map(String.init) ?? cleaned
        return core.split(separator: ".").map { part in
            let digits = part.prefix(while: \.isNumber)
            return Int(digits) ?? 0
        }
    }
}
