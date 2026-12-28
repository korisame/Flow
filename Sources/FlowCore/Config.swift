import Foundation

/// Preferred screen anchor for the floating status HUD pill.
public enum FlowHUDPosition: String, CaseIterable, Codable, Sendable, Identifiable {
    case bottomCenter = "bottom_center"
    case nearCursor = "near_cursor"

    public var id: String { rawValue }

    public static func normalized(_ raw: String?) -> FlowHUDPosition {
        guard let clean = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              let matched = FlowHUDPosition(rawValue: clean) else {
            return .bottomCenter
        }
        return matched
    }
}

/// Thread-safe configuration store backed by ~/.flow/config.json (or a custom URL for tests).
public final class FlowConfig: @unchecked Sendable {
    public static var flowDir: URL {
        ProcessInfo.processInfo.environment["FLOW_DATA_DIR"].map {
            URL(fileURLWithPath: $0, isDirectory: true)
        } ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".flow", isDirectory: true)
    }

    public static var configPath: URL {
        flowDir.appendingPathComponent("config.json")
    }

    private let configURL: URL
    private var data: [String: Any]
    private let queue = DispatchQueue(label: "flow.config")
    private var customRescuesCache: (mtime: Date?, size: Int?, rules: [FlowCustomRescueRule])? = nil

    public static var defaults: [String: Any] {
        [
            "backend": "fluidaudio",
            "model": Transcriber.selectedModelLabel,
            "cleanup_model": "flow-fullstop-base",
            "sound_feedback": true,
            "remove_fillers": true,
            "verbal_commands": true,
            "ai_backend": "local",
            "show_hud": true,
            "verify_paste": true,
            "snippet_expansion": true,
            "instant_paste": true,
            "merge_bursts": true,
            "live_preview": true,
            "incremental_long_dictation": true,
            "keep_cleanup_warm": true,
            "free_model_idle": true,
            "preferred_asr_engine": FlowModelID.customProfile.rawValue,
            "ui_language": FlowLocalization.systemPreference,
            "hotkey": FlowHotkey.fn.rawValue,
            "voice_command_mode": true,
            "smart_app_modes": true,
            "screen_context_grounding": true,
            "auto_learn_dictionary": true,
            "auto_learn_autopromote": false,
            "smart_itn": true,
            "noise_suppression": false,
            "acoustic_vocab_boost": false,
            "last_seen_welcome_version": "",
            "input_device_uid": FlowAudioDevices.systemDefaultUID,
            "hud_position": FlowHUDPosition.bottomCenter.rawValue,
            "duck_audio_while_recording": true,
            "check_updates": true,
            "onboarding_completed": false,
            "user_dictionary": [String](),
            "user_aliases": [String: String](),
        ]
    }

    public convenience init() {
        self.init(configURL: Self.configPath)
    }

    public init(configURL: URL) {
        self.configURL = configURL
        var loaded: [String: Any] = [:]
        var shouldPersistMigration = false
        if let raw = try? Data(contentsOf: configURL),
           let obj = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] {
            loaded = obj
        }
        var merged = Self.defaults
        for (k, v) in loaded { merged[k] = v }

        // migration: legacy cloud backends collapse to local
        if let ab = merged["ai_backend"] as? String,
           ["codex", "auto", "openai", "haiku"].contains(ab) {
            merged["ai_backend"] = "local"
            shouldPersistMigration = true
        }
        if let backend = merged["backend"] as? String,
           ["parakeet-mlx", "parakeet-coreml"].contains(backend) {
            merged["backend"] = "fluidaudio"
            shouldPersistMigration = true
        }
        if let model = merged["model"] as? String,
           ["parakeet-tdt-0.6b-v3-coreml", "FluidInference/parakeet-tdt-0.6b-v3-coreml"].contains(model) {
            merged["model"] = Transcriber.selectedModelLabel
            shouldPersistMigration = true
        }
        // Full-auto language, removed tone controls, and retired legacy keys.
        let obsoleteKeys = [
            "language", "use_context", "ai_tone", "app_tone_overrides",
            "asr_model", "codex_fast_mode", "codex_timeout_s",
            "hybrid_quality_for_ru_ar", "openai_extra_cleanup", "streaming_dictation",
        ]
        for obsolete in obsoleteKeys {
            if merged.removeValue(forKey: obsolete) != nil {
                shouldPersistMigration = true
            }
        }
        // Auto-skip onboarding for existing configured users (e.g., upgrades with dictionary or local profile).
        if loaded["onboarding_completed"] == nil {
            let hasProfileSibling = FileManager.default.fileExists(
                atPath: configURL.deletingLastPathComponent().appendingPathComponent("asr-profile.json").path
            )
            let hasCustomDict = (loaded["user_dictionary"] as? [String])?.isEmpty == false
            if hasProfileSibling || hasCustomDict {
                merged["onboarding_completed"] = true
                shouldPersistMigration = true
            }
        }

        self.data = merged
        if shouldPersistMigration { save() }
    }

    public func bool(_ key: String, default def: Bool = false) -> Bool {
        queue.sync { (data[key] as? Bool) ?? def }
    }

    public func string(_ key: String) -> String? {
        queue.sync {
            let v = data[key]
            if v is NSNull { return nil }
            return v as? String
        }
    }

    public func int(_ key: String, default def: Int) -> Int {
        queue.sync {
            if let n = data[key] as? Int { return n }
            if let d = data[key] as? Double { return Int(d) }
            if let s = data[key] as? String, let n = Int(s) { return n }
            return def
        }
    }

    public func double(_ key: String, default def: Double) -> Double {
        queue.sync {
            if let d = data[key] as? Double { return d }
            if let n = data[key] as? Int { return Double(n) }
            if let s = data[key] as? String, let d = Double(s) { return d }
            return def
        }
    }

    public func stringList(_ key: String) -> [String] {
        queue.sync { (data[key] as? [String]) ?? [] }
    }

    public func set(_ key: String, _ value: Any) {
        queue.sync { data[key] = value }
        save()
    }

    public func dictionary(_ key: String) -> [String: Any] {
        queue.sync { (data[key] as? [String: Any]) ?? [:] }
    }

    public var userDictionary: [String] { stringList("user_dictionary") }

    public var userAliases: [String: String] {
        queue.sync {
            guard let raw = data["user_aliases"] as? [String: Any] else { return [:] }
            var out: [String: String] = [:]
            for (k, v) in raw {
                if let s = v as? String {
                    let kt = k.trimmingCharacters(in: .whitespacesAndNewlines)
                    let st = s.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !kt.isEmpty && !st.isEmpty { out[kt] = st }
                }
            }
            return out
        }
    }

    public var aiBackend: String { string("ai_backend") ?? "local" }
    public var soundFeedback: Bool { bool("sound_feedback", default: true) }
    public var removeFillers: Bool { bool("remove_fillers", default: true) }
    public var incrementalLongDictation: Bool { bool("incremental_long_dictation", default: true) }
    public var onboardingCompleted: Bool { bool("onboarding_completed", default: false) }
    public var uiLanguage: String { FlowLocalization.normalizePreference(string("ui_language")) }
    public var hotkey: FlowHotkey { FlowHotkey.normalized(string("hotkey")) }
    public var voiceCommandMode: Bool { bool("voice_command_mode", default: true) }
    public var smartAppModes: Bool { bool("smart_app_modes", default: true) }
    public var screenContextGrounding: Bool { bool("screen_context_grounding", default: true) }
    public var autoLearnDictionary: Bool { bool("auto_learn_dictionary", default: true) }
    public var autoLearnAutopromote: Bool { bool("auto_learn_autopromote", default: false) }
    public var smartITN: Bool { bool("smart_itn", default: true) }
    public var noiseSuppression: Bool { bool("noise_suppression", default: false) }
    public var acousticVocabBoost: Bool { bool("acoustic_vocab_boost", default: false) }
    public var lastSeenWelcomeVersion: String {
        string("last_seen_welcome_version")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }
    public var inputDeviceUID: String {
        let raw = string("input_device_uid")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return raw.isEmpty ? FlowAudioDevices.systemDefaultUID : raw
    }
    public var duckAudioWhileRecording: Bool { bool("duck_audio_while_recording", default: true) }
    public var hudPosition: FlowHUDPosition { FlowHUDPosition.normalized(string("hud_position")) }
    public var checkUpdates: Bool { bool("check_updates", default: true) }

    public var preferredAsrEngine: String {
        let raw = string("preferred_asr_engine")?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            ?? FlowModelID.customProfile.rawValue
        if raw == "ultra" { return FlowModelID.parakeetUltra.rawValue }
        if let model = FlowModelID(rawValue: raw) { return model.rawValue }
        return FlowModelID.customProfile.rawValue
    }

    public var customASRRescues: [FlowCustomRescueRule] {
        let rescuesURL = configURL.deletingLastPathComponent().appendingPathComponent("asr-rescues.json")
        return queue.sync {
            guard FileManager.default.fileExists(atPath: rescuesURL.path) else {
                customRescuesCache = nil
                return []
            }
            let values = try? rescuesURL.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
            let mtime = values?.contentModificationDate
            let size = values?.fileSize
            if let cached = customRescuesCache, cached.mtime == mtime, cached.size == size {
                return cached.rules
            }
            guard let raw = try? Data(contentsOf: rescuesURL),
                  let rules = try? JSONDecoder().decode([FlowCustomRescueRule].self, from: raw) else {
                customRescuesCache = (mtime, size, [])
                return []
            }
            customRescuesCache = (mtime, size, rules)
            return rules
        }
    }

    public func save() {
        queue.sync {
            guard let raw = try? JSONSerialization.data(
                withJSONObject: data, options: [.prettyPrinted, .sortedKeys]) else { return }
            let dir = configURL.deletingLastPathComponent()
            try? FileManager.default.createDirectory(
                at: dir,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try? raw.write(to: configURL, options: .atomic)
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)
        }
    }
}
