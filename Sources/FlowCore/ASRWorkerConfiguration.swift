import Foundation
@preconcurrency import FluidAudio

/// An optional local ASR runtime. The profile contains installation paths and
/// stays outside the repository, next to Flow's other private settings.
public struct ASRWorkerConfiguration: @unchecked Sendable {
    public let displayName: String
    public let modelLabel: String
    public let selectionID: String
    public let executable: URL
    public let kind: String
    public let parameters: [String: Any]
    public let environment: [String: String]
    public let useDictionary: Bool
    public let idleUnloadSeconds: Double
    public let startupTimeout: Double
    public let requestTimeout: Double

    public init(url: URL) throws {
        guard let data = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              data["version"] as? Int == 1,
              let name = data["display_name"] as? String, !name.isEmpty,
              let label = data["model_label"] as? String, !label.isEmpty,
              let id = data["selection_id"] as? String, !id.isEmpty,
              let binary = data["executable"] as? String, binary.hasPrefix("/"),
              let kind = data["worker_kind"] as? String,
              kind == "mlx-whisper" || kind == "mlx-cohere-v2" || kind == "native-cohere-v2",
              let parameters = data["engine_config"] as? [String: Any],
              let modelPath = parameters["model_path"] as? String, modelPath.hasPrefix("/") else {
            throw ASRWorkerError.invalidProfile
        }
        self.displayName = name; self.modelLabel = label; self.selectionID = id
        self.executable = URL(fileURLWithPath: binary); self.kind = kind
        self.parameters = parameters
        self.environment = data["environment"] as? [String: String] ?? [:]
        self.useDictionary = data["use_dictionary"] as? Bool ?? false
        self.idleUnloadSeconds = min(900, max(1, data["idle_unload_seconds"] as? Double ?? 30))
        self.startupTimeout = min(180, max(1, data["startup_timeout_seconds"] as? Double ?? 150))
        self.requestTimeout = min(300, max(1, data["request_timeout_seconds"] as? Double ?? 180))
    }

    public var isNativeWorker: Bool {
        kind == "native-cohere-v2"
    }

    public var workerScriptName: String {
        kind == "mlx-cohere-v2" ? "cohere_asr_worker" : "whisper_asr_worker"
    }

    public func validateInstallation() throws {
        guard FileManager.default.isExecutableFile(atPath: executable.path),
              let path = parameters["model_path"] as? String,
              FileManager.default.fileExists(atPath: path) else {
            throw ASRWorkerError.missingRuntime
        }
    }
}

public enum TranscriberConfiguration: @unchecked Sendable {
    case parakeet(AsrModelVersion)
    case canary1bV2
    case senseVoice
    case worker(ASRWorkerConfiguration)
    case invalid(String)

    public static var ultra: TranscriberConfiguration { .parakeet(.ultra) }

    public static var profileURL: URL {
        FlowConfig.flowDir.appendingPathComponent("asr-profile.json")
    }

    public static var hasWorkerProfile: Bool {
        FileManager.default.fileExists(atPath: profileURL.path)
    }

    public static func configured(
        preferredEngine: String = FlowModelID.customProfile.rawValue,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> TranscriberConfiguration {
        let normalized = preferredEngine.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case FlowModelID.parakeetRedux.rawValue:
            return .parakeet(.redux)
        case FlowModelID.parakeetV3.rawValue:
            return .parakeet(.v3)
        case FlowModelID.parakeetUltra.rawValue, "ultra":
            return .parakeet(.ultra)
        case FlowModelID.parakeetV2.rawValue:
            return .parakeet(.v2)
        case FlowModelID.canary1bV2.rawValue:
            return .canary1bV2
        case FlowModelID.senseVoice.rawValue:
            return .senseVoice
        default:
            let url = profileURL
            if FileManager.default.fileExists(atPath: url.path) {
                do { return .worker(try ASRWorkerConfiguration(url: url)) }
                catch { return .invalid(error.localizedDescription) }
            }
            let recommended = FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: physicalMemoryBytes,
                hasWorkerProfile: false,
                preferredLanguages: preferredLanguages
            )
            if recommended == .senseVoice {
                return .senseVoice
            }
            if let version = recommended.asrModelVersion {
                return .parakeet(version)
            }
            return .parakeet(.ultra)
        }
    }
}

enum ASRWorkerError: LocalizedError {
    case invalidProfile, missingRuntime, timeout, exited, invalidResponse, excessiveResponse
    case reported(String)
    var errorDescription: String? {
        switch self {
        case .invalidProfile: return "Profilo del riconoscimento vocale locale non valido."
        case .missingRuntime: return "Runtime o pesi del riconoscimento vocale locale mancanti."
        case .timeout: return "Il riconoscimento vocale locale non ha risposto in tempo."
        case .exited: return "Il processo di riconoscimento vocale si è chiuso. Controlla le risorse disponibili."
        case .invalidResponse: return "Risposta non valida dal riconoscimento vocale locale."
        case .excessiveResponse: return "Risposta del riconoscimento vocale troppo grande."
        case .reported(let message): return String(message.prefix(1000))
        }
    }
}
