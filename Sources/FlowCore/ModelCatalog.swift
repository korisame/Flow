import Foundation
@preconcurrency import FluidAudio

/// Identifier for every speech recognition model selectable inside Flow.
public enum FlowModelID: String, CaseIterable, Codable, Sendable, Identifiable {
    case parakeetRedux = "parakeet-redux"
    case parakeetV3 = "parakeet-v3"
    case parakeetUltra = "parakeet-ultra"
    case parakeetV2 = "parakeet-v2"
    case senseVoice = "sensevoice-small"
    case customProfile = "profile"

    public var id: String { rawValue }

    var asrModelVersion: AsrModelVersion? {
        switch self {
        case .parakeetRedux: return .redux
        case .parakeetV3: return .v3
        case .parakeetUltra: return .ultra
        case .parakeetV2: return .v2
        case .senseVoice, .customProfile: return nil
        }
    }
}

/// Static metadata describing an ASR engine in the model catalog.
public struct FlowModelDescriptor: Sendable, Equatable, Identifiable {
    public let id: FlowModelID
    public let name: String
    public let tagline: String
    public let languages: String
    public let approxDownloadMB: Int
    public let recommendedMinRAMGB: Int
    public let supportsLivePreview: Bool
    public let isCustomProfile: Bool

    public init(
        id: FlowModelID,
        name: String,
        tagline: String,
        languages: String,
        approxDownloadMB: Int,
        recommendedMinRAMGB: Int,
        supportsLivePreview: Bool,
        isCustomProfile: Bool = false
    ) {
        self.id = id
        self.name = name
        self.tagline = tagline
        self.languages = languages
        self.approxDownloadMB = approxDownloadMB
        self.recommendedMinRAMGB = recommendedMinRAMGB
        self.supportsLivePreview = supportsLivePreview
        self.isCustomProfile = isCustomProfile
    }
}

/// Catalog of built-in CoreML models (via FluidAudio) plus optional custom local MLX worker profiles.
public enum FlowModelCatalog {
    public static let builtinCoreMLModels: [FlowModelDescriptor] = [
        FlowModelDescriptor(
            id: .parakeetUltra,
            name: "Parakeet Ultra",
            tagline: "Highest Parakeet accuracy · ANE",
            languages: "25 European languages",
            approxDownloadMB: 595,
            recommendedMinRAMGB: 16,
            supportsLivePreview: true
        ),
        FlowModelDescriptor(
            id: .parakeetV3,
            name: "Parakeet v3",
            tagline: "Balanced speed & accuracy",
            languages: "25 European languages",
            approxDownloadMB: 425,
            recommendedMinRAMGB: 8,
            supportsLivePreview: true
        ),
        FlowModelDescriptor(
            id: .parakeetRedux,
            name: "Parakeet Redux",
            tagline: "Ultra-light 2-bit · Instant start",
            languages: "25 European languages",
            approxDownloadMB: 180,
            recommendedMinRAMGB: 8,
            supportsLivePreview: true
        ),
        FlowModelDescriptor(
            id: .parakeetV2,
            name: "Parakeet v2 (English)",
            tagline: "Fast English-only accuracy",
            languages: "English",
            approxDownloadMB: 425,
            recommendedMinRAMGB: 8,
            supportsLivePreview: true
        ),
        FlowModelDescriptor(
            id: .senseVoice,
            name: "SenseVoice Small",
            tagline: "Compact global multilingual CTC",
            languages: "50+ languages (EU & Asia)",
            approxDownloadMB: 250,
            recommendedMinRAMGB: 8,
            supportsLivePreview: false
        ),
    ]

    public static func allModels(
        includeCustomProfile: Bool = TranscriberConfiguration.hasWorkerProfile
    ) -> [FlowModelDescriptor] {
        var list = builtinCoreMLModels
        if includeCustomProfile {
            let customName: String
            if let cfg = try? ASRWorkerConfiguration(url: TranscriberConfiguration.profileURL) {
                customName = cfg.displayName
            } else {
                customName = "Custom Local Profile"
            }
            list.insert(
                FlowModelDescriptor(
                    id: .customProfile,
                    name: customName,
                    tagline: "Custom local MLX worker",
                    languages: "Multilingual (99 languages)",
                    approxDownloadMB: 0,
                    recommendedMinRAMGB: 16,
                    supportsLivePreview: false,
                    isCustomProfile: true
                ),
                at: 0
            )
        }
        return list
    }

    public static func descriptor(
        for id: FlowModelID,
        includeCustomProfile: Bool = TranscriberConfiguration.hasWorkerProfile
    ) -> FlowModelDescriptor? {
        allModels(includeCustomProfile: includeCustomProfile).first { $0.id == id }
    }

    public static func recommendedDefaultModelID(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        hasWorkerProfile: Bool = TranscriberConfiguration.hasWorkerProfile,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> FlowModelID {
        if hasWorkerProfile { return .customProfile }
        let resolvedLang = FlowLocalization.resolve(
            preference: FlowLocalization.systemPreference,
            preferredLanguages: preferredLanguages
        )
        if resolvedLang == .zhHans { return .senseVoice }
        let thresholdBytes: UInt64 = 12 * 1024 * 1024 * 1024
        return physicalMemoryBytes < thresholdBytes ? .parakeetRedux : .parakeetUltra
    }

    public static func cacheDirectory(for id: FlowModelID) -> URL? {
        if let version = id.asrModelVersion {
            return AsrModels.defaultCacheDirectory(for: version)
        }
        switch id {
        case .senseVoice:
            return MLModelConfigurationUtils.defaultModelsDirectory(for: .senseVoiceSmall)
        case .customProfile:
            return nil
        default:
            return nil
        }
    }

    public static func isDownloaded(_ id: FlowModelID) -> Bool {
        if id == .customProfile {
            return TranscriberConfiguration.hasWorkerProfile
        }
        guard let dir = cacheDirectory(for: id) else { return false }
        if let version = id.asrModelVersion {
            return AsrModels.modelsExist(at: dir, version: version)
        }
        if id == .senseVoice {
            return SenseVoiceModels.modelsExist(at: dir, precision: .int8)
        }
        return false
    }

    public static func diskUsageBytes(for id: FlowModelID) -> Int64? {
        guard id != .customProfile,
              isDownloaded(id),
              let dir = cacheDirectory(for: id) else {
            return nil
        }
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: dir,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            if let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               values.isRegularFile == true,
               let size = values.fileSize {
                total += Int64(size)
            }
        }
        return total > 0 ? total : nil
    }

    public static func totalCacheBytes() -> Int64 {
        FlowModelID.allCases
            .filter { $0 != .customProfile }
            .compactMap { diskUsageBytes(for: $0) }
            .reduce(0, +)
    }

    public static func download(
        _ id: FlowModelID,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws {
        let handler = makeProgressHandler(progress)
        if let version = id.asrModelVersion {
            if version == .ultra {
                applyUltraRevisionOverride()
            }
            _ = try await AsrModels.download(version: version, progressHandler: handler)
            return
        }
        switch id {
        case .senseVoice:
            _ = try await SenseVoiceModels.download(precision: .int8, progressHandler: handler)
        case .customProfile:
            let cfg = TranscriberConfiguration.configured(preferredEngine: FlowModelID.customProfile.rawValue)
            if case .worker(let workerCfg) = cfg {
                try workerCfg.validateInstallation()
            } else if case .invalid(let msg) = cfg {
                throw ASRWorkerError.reported(msg)
            } else {
                throw ASRWorkerError.missingRuntime
            }
        default:
            break
        }
    }

    public static func deleteCache(for id: FlowModelID) throws {
        guard id != .customProfile, let dir = cacheDirectory(for: id) else { return }
        if FileManager.default.fileExists(atPath: dir.path) {
            try FileManager.default.removeItem(at: dir)
        }
    }

    static func applyUltraRevisionOverride() {
        var revisionOverrides = ModelRegistry.revisionOverrides
        revisionOverrides[Transcriber.modelRepository] = Transcriber.modelRevision
        ModelRegistry.revisionOverrides = revisionOverrides
    }

    static func makeProgressHandler(
        _ progress: (@Sendable (Double, String) -> Void)?
    ) -> ProgressHandler? {
        guard let progress else { return nil }
        return { snap in
            let phaseToken: String
            switch snap.phase {
            case .listing:
                phaseToken = "listing"
            case .downloading(let completed, let total):
                phaseToken = "downloading:\(completed)/\(total)"
            case .compiling(let modelName):
                phaseToken = "compiling:\(modelName)"
            }
            progress(snap.fractionCompleted, phaseToken)
        }
    }
}
