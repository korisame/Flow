import Foundation
import FlowCore

/// Typed localization helper delegating to `FlowLocalization` so SwiftUI views
/// re-render reactively whenever `model.activeLanguage` changes.
enum L10n: Sendable {
    static func s(_ key: FlowL10nKey, lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.string(key, language: lang)
    }

    static func f(_ key: FlowL10nKey, _ args: String..., lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.format(key, args, language: lang)
    }

    static func formatDownloadPhase(_ token: String, lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.formatDownloadPhase(token, language: lang)
    }

    static func localizedTagline(for id: FlowModelID, lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.modelTagline(for: id, language: lang)
    }

    static func localizedLanguages(for id: FlowModelID, lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.modelLanguages(for: id, language: lang)
    }

    static func localizedModelName(for desc: FlowModelDescriptor, lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.modelDisplayName(for: desc, language: lang)
    }

    static func localizedBadge(for id: FlowModelID, lang: FlowAppLanguage = FlowLocalization.current) -> String {
        FlowLocalization.modelBadge(for: id, language: lang)
    }
}
