import AppIntents
import Foundation
import FlowCore

/// Returns the most recent dictation saved in Flow's local history.
struct GetLastDictationIntent: AppIntent {
    static let title: LocalizedStringResource = "Get Last Dictation"
    static let description = IntentDescription("Reads the latest locally transcribed text saved by Flow.")

    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        if let resp = try? FlowIPCClient.send(method: .last),
           let text = resp.result?["text"]?.stringValue {
            return .result(value: text)
        }
        let latest = HistoryDB()?.recent(limit: 1).first?.1 ?? ""
        return .result(value: latest)
    }
}

/// Transcribes a local audio file completely offline using Flow's active speech model.
struct TranscribeAudioFileIntent: AppIntent {
    static let title: LocalizedStringResource = "Transcribe Audio File with Flow"
    static let description = IntentDescription("Transcribes a local audio file (.m4a, .wav, .mp3) offline on Apple Silicon.")

    @Parameter(title: "Audio File Path")
    var filePath: String

    @Parameter(title: "Summarize with Apple Intelligence", default: false)
    var summarize: Bool

    static var parameterSummary: some ParameterSummary {
        Summary("Transcribe \(\.$filePath)")
    }

    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let cfg = FlowConfig()
        let url = URL(fileURLWithPath: filePath)
        let tCfg = TranscriberConfiguration.configured(preferredEngine: cfg.preferredAsrEngine)
        let transcriber = Transcriber(configuration: tCfg, dictionary: { cfg.userDictionary })
        defer { Task { await transcriber.unload() } }

        let apple = summarize ? FlowAppleIntelligence() : nil
        let options = AudioFileTranscriptionOptions(
            diarize: false,
            summarize: summarize,
            smartITN: cfg.smartITN,
            removeFillers: cfg.removeFillers,
            userDictionary: cfg.userDictionary,
            userAliases: cfg.userAliases
        )
        let result = try await AudioFileTranscriber.transcribeFile(
            url: url,
            transcriber: transcriber,
            appleAI: apple,
            options: options
        )
        let output: String
        if let summary = result.summaryMarkdown, !summary.isEmpty {
            output = "\(summary)\n\n\(result.transcript)"
        } else {
            output = result.transcript
        }
        return .result(value: output)
    }
}

/// Cleans raw text offline using Apple FoundationModels / local Flow cleanup.
struct CleanTextWithFlowIntent: AppIntent {
    static let title: LocalizedStringResource = "Polish Text with Flow"
    static let description = IntentDescription("Cleans stutters, punctuation, and spelling offline.")

    @Parameter(title: "Text")
    var text: String

    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let cfg = FlowConfig()
        var out = processText(text, verbalCommands: false, removeFillers: cfg.removeFillers)
        out = correctDictionaryTerms(out, terms: cfg.userDictionary, aliases: cfg.userAliases)
        if FlowAppleIntelligence.isAvailable,
           let polished = await FlowAppleIntelligence().cleanup(out) {
            return .result(value: polished)
        }
        return .result(value: out)
    }
}

/// Starts or stops Flow dictation via IPC.
struct ToggleDictationIntent: AppIntent {
    static let title: LocalizedStringResource = "Toggle Flow Dictation"
    static let description = IntentDescription("Starts or stops local dictation in the running Flow app.")

    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        do {
            let status = try FlowIPCClient.send(method: .status)
            let isRecording = status.result?["recording"]?.boolValue ?? false
            if isRecording {
                _ = try FlowIPCClient.send(method: .stop)
                return .result(value: "stopped")
            } else {
                _ = try FlowIPCClient.send(method: .start, params: ["paste": .bool(true)])
                return .result(value: "recording")
            }
        } catch {
            return .result(value: error.localizedDescription)
        }
    }
}

struct FlowShortcutsProvider: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: GetLastDictationIntent(),
            phrases: [
                "Get last dictation in \(.applicationName)",
                "Leggi ultima dettatura in \(.applicationName)",
            ],
            shortTitle: "Last Dictation",
            systemImageName: "text.quote"
        )
        AppShortcut(
            intent: ToggleDictationIntent(),
            phrases: [
                "Toggle dictation in \(.applicationName)",
                "Avvia dettatura in \(.applicationName)",
            ],
            shortTitle: "Toggle Dictation",
            systemImageName: "mic.fill"
        )
    }
}
