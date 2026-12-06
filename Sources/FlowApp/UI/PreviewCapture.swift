#if DEBUG
import AppKit
import CoreGraphics
import FlowCore
import SwiftUI

/// Renders deterministic 2x Retina UI screenshots of Flow v3.0.0 panels, HUD states,
/// and native windows via a real offscreen AppKit `NSWindow` + `NSHostingView` so
/// AppKit-backed `ScrollView`, `TextField`, and adaptive Dark/Light appearances render faithfully.
@MainActor
enum FlowPreviewCapture {
    static func runIfRequested(outputDir: String) {
        let dir = URL(fileURLWithPath: outputDir, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        FlowLocalization.setPreference("en")
        let model = FlowUIModel(app: nil)
        model.activeLanguage = .en
        model.uiLanguagePreference = "en"
        model.state = .idle
        model.asrDisplayName = "Parakeet Ultra"
        model.statusLine = "Parakeet Ultra · ready"
        model.selectedHotkey = .fn
        model.selectedPromptHotkey = .rightOption
        model.aiBackend = "apple"
        model.appleIntelligenceAvailable = true
        model.selectedInputDeviceUID = FlowAudioDevices.systemDefaultUID
        model.hudPosition = .bottomCenter
        model.stats = (142, 4820, 1.2)
        model.activeSnippetCount = 3
        model.hasRecoveryAudio = true
        model.topApps = [("Cursor", 68), ("Notes", 41), ("Messages", 33)]
        model.history = [
            (stamp: "2026-12-06T14:35:00", text: "Ship Flow v3.0.0 with Apple Intelligence cleanup, Voice Commands, Prompt Mode, and offline meeting notes."),
            (stamp: "2026-12-06T11:48:00", text: "Send the updated Italian and English product catalogue by Thursday afternoon."),
            (stamp: "2026-12-06T10:15:00", text: "Remind Shaun to test Right Option Prompt Mode inside Xcode and ChatGPT."),
            (stamp: "2026-12-06T09:30:00", text: "Verify Canary 1B v2 CoreML model caching before tagging the v3.0.0 public release."),
        ]
        model.hubHistory = model.history
        model.dictionaryTerms = ["Graziella", "Braccialini", "Beeper", "Parakeet Ultra", "Foligno", "Shaun"]
        model.aliasesMap = ["air": "AIR", "sara nocentini": "Sara Nocentini"]
        model.snippetsList = [
            HistoryDB.Snippet(phrase: "my email", replacement: "shaun@example.com", useCount: 14),
            HistoryDB.Snippet(phrase: "showroom address", replacement: "Via del Bisonte 12, Arezzo", useCount: 5),
        ]
        model.pendingLearnedCorrections = [
            LearnedCorrectionRecord(id: 1, wrong: "Fuligno", right: "Foligno", count: 2, lastSeen: "2026-12-06T12:10:00", status: "pending"),
            LearnedCorrectionRecord(id: 2, wrong: "z dl", right: "ZTL", count: 2, lastSeen: "2026-12-06T11:40:00", status: "pending"),
        ]
        model.models = FlowModelCatalog.builtinCoreMLModels
        model.activeModelID = .parakeetUltra
        model.recommendedModelID = .parakeetUltra
        model.downloadedModels = [.parakeetUltra, .parakeetV3, .canary1bV2]
        model.modelSizesMB = [.parakeetUltra: 595, .parakeetV3: 425, .canary1bV2: 890]
        model.totalModelCacheMB = 1910
        model.lastDelivery = LastDeliveryInfo(
            finalText: "Move the call to 3 PM with Francesca.",
            rawText: "So move the call to 2 PM wait no 3 PM with Francesca",
            aiModified: true,
            pasted: true,
            targetPid: 0
        )
        model.meetingsList = [
            HistoryDB.MeetingRecord(
                id: 1,
                createdAt: "2026-12-06T11:20:00",
                title: "Arezzo Showroom Production Sync",
                durationS: 842,
                sourceKind: "meeting",
                audioPath: "/tmp/arezzo-sync.wav",
                transcript: "Speaker 1: Confirm the Thursday shipment with the Milan showroom.\nSpeaker 2: Invoices are finalized and tracking numbers go out tonight.",
                segments: [
                    HistoryDB.MeetingSegment(speaker: "Speaker 1", startS: 0, endS: 18, text: "Confirm the Thursday shipment with the Milan showroom and update the winter catalogue PDF."),
                    HistoryDB.MeetingSegment(speaker: "Speaker 2", startS: 19, endS: 41, text: "Invoices are finalized, and I will send the courier tracking links tonight on Beeper."),
                ],
                summaryMarkdown: "Decisions\n- Ship winter samples Thursday morning\nAction Items\n- Send courier tracking links tonight",
                model: "parakeet-ultra"
            ),
            HistoryDB.MeetingRecord(
                id: 2,
                createdAt: "2026-12-05T17:05:00",
                title: "voice-note-foundry.m4a",
                durationS: 134,
                sourceKind: "file",
                audioPath: "/tmp/voice-note-foundry.m4a",
                transcript: "Speaker 1: Check 18kt pendant casting weight target at 3.2 grams before sprue removal.",
                segments: [
                    HistoryDB.MeetingSegment(speaker: "Speaker 1", startS: 0, endS: 26, text: "Check 18kt pendant casting weight target at 3.2 grams before sprue removal."),
                ],
                summaryMarkdown: nil,
                model: "canary-1b-v2"
            ),
        ]
        model.flags = [
            "incremental_long_dictation": true,
            "instant_paste": true,
            "merge_bursts": true,
            "live_preview": true,
            "voice_command_mode": true,
            "smart_app_modes": true,
            "prompt_voice_send": false,
            "screen_context_grounding": true,
            "auto_learn_dictionary": true,
            "auto_learn_autopromote": false,
            "smart_itn": true,
            "noise_suppression": false,
            "acoustic_vocab_boost": false,
            "duck_audio_while_recording": true,
            "remove_fillers": true,
            "verbal_commands": true,
            "snippet_expansion": true,
            "sound_feedback": true,
            "show_hud": true,
            "verify_paste": true,
            "keep_cleanup_warm": true,
            "free_model_idle": true,
            "launch_at_login": false,
        ]

        // 1. Popover Home, Models, Settings (Dark & Light)
        model.selectedTab = .home
        renderPanel(model: model, scheme: .dark, to: dir.appendingPathComponent("panel-home-dark.png"))
        renderPanel(model: model, scheme: .light, to: dir.appendingPathComponent("panel-home-light.png"))

        model.selectedTab = .models
        renderPanel(model: model, scheme: .dark, to: dir.appendingPathComponent("panel-models-dark.png"))
        renderPanel(model: model, scheme: .light, to: dir.appendingPathComponent("panel-models-light.png"))

        model.selectedTab = .settings
        renderPanel(model: model, scheme: .dark, to: dir.appendingPathComponent("panel-settings-dark.png"))
        renderPanel(model: model, scheme: .light, to: dir.appendingPathComponent("panel-settings-light.png"))

        // 2. HUD States (Listening, Prompt, Command, Interactive Post-Paste Confirmation)
        renderHUD(
            view: FlowHUDView(
                state: .recording,
                mode: .normal,
                feedback: nil,
                level: 0.58,
                preview: "Ship Flow v3.0.0 with Apple Intelligence cleanup and offline meetings.",
                since: Date().addingTimeInterval(-4),
                language: .en
            ),
            to: dir.appendingPathComponent("hud-listening.png")
        )
        renderHUD(
            view: FlowHUDView(
                state: .recording,
                mode: .prompt,
                feedback: nil,
                level: 0.52,
                preview: "Refactor ModelCatalog to add Canary 1B v2 and write XCTest coverage.",
                since: Date().addingTimeInterval(-6),
                language: .en
            ),
            to: dir.appendingPathComponent("hud-prompt.png")
        )
        renderHUD(
            view: FlowHUDView(
                state: .recording,
                mode: .command,
                selectedChars: 142,
                feedback: nil,
                level: 0.44,
                preview: "Make this concise and formal.",
                since: Date().addingTimeInterval(-3),
                language: .en
            ),
            to: dir.appendingPathComponent("hud-command.png")
        )
        renderHUD(
            view: FlowHUDView(
                state: .idle,
                mode: .normal,
                feedback: .pasted,
                delivery: model.lastDelivery,
                level: 0,
                preview: "",
                since: nil,
                language: .en
            ),
            to: dir.appendingPathComponent("hud-pasted-actions.png")
        )

        // 3. Vocabulary Editor (Snippets & Learned Suggestions)
        model.selectedVocabularyTab = .snippets
        renderWindow(
            VocabularyEditorView(model: model, onClose: {}),
            width: 560,
            height: 470,
            scheme: .dark,
            to: dir.appendingPathComponent("vocabulary-dark.png")
        )
        model.selectedVocabularyTab = .suggestions
        renderWindow(
            VocabularyEditorView(model: model, onClose: {}),
            width: 560,
            height: 470,
            scheme: .dark,
            to: dir.appendingPathComponent("vocabulary-suggestions-dark.png")
        )

        // 4. Flow Hub (History, Meetings & Audio)
        model.selectedHubTab = .history
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 720,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("hub-dark.png")
        )
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 720,
            height: 560,
            scheme: .light,
            to: dir.appendingPathComponent("hub-light.png")
        )

        model.selectedHubTab = .meetings
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 720,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("hub-meetings-dark.png")
        )
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 720,
            height: 560,
            scheme: .light,
            to: dir.appendingPathComponent("hub-meetings-light.png")
        )

        model.recoveryRecordings = [
            AudioRecoveryEntry(
                url: URL(fileURLWithPath: "/tmp/recording-1.wav"),
                createdAt: Date().addingTimeInterval(-180),
                durationSeconds: 14.2,
                transcript: "Ship Flow v3.0.0 with the interactive setup guide and Apple Intelligence."
            ),
            AudioRecoveryEntry(
                url: URL(fileURLWithPath: "/tmp/recording-2.wav"),
                createdAt: Date().addingTimeInterval(-3600),
                durationSeconds: 28.6,
                transcript: "Send the updated Italian and English product catalogue by Thursday afternoon."
            ),
        ]
        model.selectedHubTab = .audio
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 720,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("hub-audio-dark.png")
        )

        // 5. Interactive Guide: What's New & First-Run Setup (EN & IT, Dark & Light)
        renderWindow(
            OnboardingView(model: model, mode: .whatsNew, initialStep: 0) { _ in },
            width: 740,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("whats-new-dark.png")
        )
        renderWindow(
            OnboardingView(model: model, mode: .whatsNew, initialStep: 0) { _ in },
            width: 740,
            height: 560,
            scheme: .light,
            to: dir.appendingPathComponent("whats-new-light.png")
        )
        renderWindow(
            OnboardingView(model: model, mode: .whatsNew, initialStep: 1) { _ in },
            width: 740,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("whats-new-config-dark.png")
        )
        renderWindow(
            OnboardingView(model: model, mode: .firstRun, initialStep: 0) { _ in },
            width: 740,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("onboarding-welcome-dark.png")
        )
        renderWindow(
            OnboardingView(model: model, mode: .firstRun, initialStep: 1) { _ in },
            width: 740,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("onboarding-shortcuts-dark.png")
        )
        renderWindow(
            OnboardingView(model: model, mode: .firstRun, initialStep: 1) { _ in },
            width: 740,
            height: 560,
            scheme: .light,
            to: dir.appendingPathComponent("onboarding-shortcuts-light.png")
        )

        // Italian localization visual QA
        FlowLocalization.setPreference("it")
        model.activeLanguage = .it
        model.uiLanguagePreference = "it"
        renderWindow(
            OnboardingView(model: model, mode: .whatsNew, initialStep: 0) { _ in },
            width: 740,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("whats-new-it-dark.png")
        )
        renderWindow(
            OnboardingView(model: model, mode: .firstRun, initialStep: 0) { _ in },
            width: 740,
            height: 560,
            scheme: .dark,
            to: dir.appendingPathComponent("onboarding-welcome-it-dark.png")
        )

        FlowLocalization.setPreference("en")
        model.activeLanguage = .en
        model.uiLanguagePreference = "en"

        flowLog("[preview-capture] rendered UI screenshots to \(dir.path)")
    }

    private static func renderPanel(model: FlowUIModel, scheme: ColorScheme, to url: URL) {
        let studioBg = scheme == .dark
            ? Color(red: 0.075, green: 0.082, blue: 0.115)
            : Color(red: 0.90, green: 0.91, blue: 0.94)
        let cardBacking = scheme == .dark
            ? Color(red: 0.115, green: 0.122, blue: 0.148)
            : Color(red: 0.96, green: 0.965, blue: 0.98)

        let framed = ZStack {
            studioBg
            FlowPanelView(model: model)
                .background(cardBacking)
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .strokeBorder(scheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.12), lineWidth: 1)
                )
                .shadow(color: .black.opacity(scheme == .dark ? 0.45 : 0.14), radius: 22, y: 10)
                .padding(24)
        }
        .fixedSize()
        .environment(\.colorScheme, scheme)

        saveAppKitPNG(of: framed, scheme: scheme, to: url)
    }

    private static func renderWindow<Content: View>(
        _ content: Content,
        width: CGFloat,
        height: CGFloat,
        scheme: ColorScheme,
        to url: URL
    ) {
        let studioBg = scheme == .dark
            ? Color(red: 0.075, green: 0.082, blue: 0.115)
            : Color(red: 0.90, green: 0.91, blue: 0.94)
        let windowBacking = scheme == .dark
            ? Color(red: 0.115, green: 0.122, blue: 0.148)
            : Color(red: 0.96, green: 0.965, blue: 0.98)

        let framed = ZStack {
            studioBg
            content
                .frame(width: width, height: height)
                .background(windowBacking)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .strokeBorder(scheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.12), lineWidth: 1)
                )
                .shadow(color: .black.opacity(scheme == .dark ? 0.45 : 0.14), radius: 22, y: 10)
                .padding(24)
        }
        .fixedSize()
        .environment(\.colorScheme, scheme)

        saveAppKitPNG(of: framed, scheme: scheme, to: url)
    }

    private static func renderHUD(view: FlowHUDView, to url: URL) {
        let framed = ZStack {
            Color(red: 0.075, green: 0.082, blue: 0.115)
            view
                .padding(24)
        }
        .fixedSize()
        .environment(\.colorScheme, .dark)
        saveAppKitPNG(of: framed, scheme: .dark, to: url)
    }

    private static func saveAppKitPNG<V: View>(of view: V, scheme: ColorScheme, to url: URL) {
        let hosting = NSHostingView(rootView: view)
        let size = hosting.fittingSize
        hosting.frame = NSRect(origin: .zero, size: size)

        let win = NSWindow(
            contentRect: NSRect(x: 80, y: 80, width: size.width, height: size.height),
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        win.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
        win.isOpaque = false
        win.backgroundColor = .clear
        win.hasShadow = false
        win.contentView = hosting
        win.orderBack(nil)
        hosting.layoutSubtreeIfNeeded()
        RunLoop.current.run(until: Date().addingTimeInterval(0.06))
        hosting.layoutSubtreeIfNeeded()
        win.displayIfNeeded()

        guard let rep = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) else {
            win.orderOut(nil)
            return
        }
        hosting.cacheDisplay(in: hosting.bounds, to: rep)
        win.orderOut(nil)

        if let data = rep.representation(using: .png, properties: [:]) {
            try? data.write(to: url, options: .atomic)
        }
    }
}
#endif
