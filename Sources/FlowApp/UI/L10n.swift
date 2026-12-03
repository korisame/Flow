import Foundation
import FlowCore

/// Lightweight bilingual helper: uses Italian when macOS primary preferred
/// language starts with `it`, and English everywhere else.
enum L10n: Sendable {
    static var isItalian: Bool {
        Locale.preferredLanguages.first?.lowercased().hasPrefix("it") == true
    }

    static func t(_ en: String, it: String) -> String {
        isItalian ? it : en
    }

    static func formatDownloadPhase(_ token: String) -> String {
        if token == "listing" {
            return t("Preparing download…", it: "Preparazione download…")
        }
        if token.hasPrefix("downloading:") {
            let counts = String(token.dropFirst("downloading:".count))
            return t("Downloading files (\(counts))…", it: "Download file (\(counts))…")
        }
        if token.hasPrefix("compiling:") {
            let name = String(token.dropFirst("compiling:".count))
            return t("Compiling CoreML (\(name))…", it: "Compilazione CoreML (\(name))…")
        }
        return t("Downloading…", it: "Download in corso…")
    }

    static func localizedTagline(for id: FlowModelID, fallback: String) -> String {
        switch id {
        case .parakeetUltra: return t("Highest Parakeet accuracy · ANE", it: "Massima precisione Parakeet · ANE")
        case .parakeetV3: return t("Balanced speed & accuracy", it: "Equilibrio tra velocità e precisione")
        case .parakeetRedux: return t("Ultra-light 2-bit · Instant start", it: "Ultra-leggero 2-bit · Avvio istantaneo")
        case .parakeetV2: return t("Fast English-only accuracy", it: "Massima velocità solo inglese")
        case .senseVoice: return t("Compact global multilingual CTC", it: "Multilingua compatto (Europa + Asia)")
        case .customProfile: return t("Custom local runtime", it: "Runtime locale personalizzato")
        }
    }

    static func localizedLanguages(for id: FlowModelID, fallback: String) -> String {
        switch id {
        case .parakeetUltra, .parakeetV3, .parakeetRedux:
            return t("25 European languages", it: "25 lingue europee")
        case .parakeetV2:
            return t("English only", it: "Solo inglese")
        case .senseVoice:
            return t("50+ languages (EU & Asia)", it: "50+ lingue (Europa e Asia)")
        case .customProfile:
            return t("Multilingual (99 langs)", it: "Multilingua (99 lingue)")
        }
    }
}
