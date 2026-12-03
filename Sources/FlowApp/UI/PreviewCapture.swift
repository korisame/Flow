#if DEBUG
import AppKit
import CoreGraphics
import FlowCore
import SwiftUI

/// Renders deterministic 2x Retina UI screenshots of Flow v2.11.0 panels, HUD states,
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
        model.selectedInputDeviceUID = FlowAudioDevices.systemDefaultUID
        model.hudPosition = .bottomCenter
        model.stats = (142, 4820, 1.2)
        model.activeSnippetCount = 3
        model.hasRecoveryAudio = true
        model.topApps = [("Cursor", 68), ("Notes", 41), ("Messages", 33)]
        model.history = [
            (stamp: "2026-12-03T12:35:00", text: "Ship Flow v2.11.0 with the new native interface and Dynamic Island HUD."),
            (stamp: "2026-12-03T11:48:00", text: "Send the updated Italian and English product catalogue by Thursday afternoon."),
            (stamp: "2026-12-03T10:15:00", text: "Remind Shaun to test Right Option push-to-talk on the mechanical keyboard."),
            (stamp: "2026-12-03T09:30:00", text: "Merge the CoreML model download fix before tagging the public release."),
        ]
        model.hubHistory = model.history
        model.dictionaryTerms = ["Graziella", "Braccialini", "Beeper", "Parakeet Ultra", "Shaun"]
        model.aliasesMap = ["air": "AIR", "sara nocentini": "Sara Nocentini"]
        model.snippetsList = [
            HistoryDB.Snippet(phrase: "my email", replacement: "shaun@example.com", useCount: 14),
            HistoryDB.Snippet(phrase: "showroom address", replacement: "Via del Bisonte 12, Arezzo", useCount: 5),
        ]
        model.models = FlowModelCatalog.builtinCoreMLModels
        model.activeModelID = .parakeetUltra
        model.recommendedModelID = .parakeetUltra
        model.downloadedModels = [.parakeetUltra, .parakeetV3]
        model.modelSizesMB = [.parakeetUltra: 595, .parakeetV3: 425]
        model.totalModelCacheMB = 1020
        model.flags = [
            "incremental_long_dictation": true,
            "instant_paste": true,
            "merge_bursts": true,
            "live_preview": true,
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

        // 1. Popover Home (Dark & Light)
        model.selectedTab = .home
        renderPanel(model: model, scheme: .dark, to: dir.appendingPathComponent("panel-home-dark.png"))
        renderPanel(model: model, scheme: .light, to: dir.appendingPathComponent("panel-home-light.png"))

        // 2. Popover Models (Dark & Light)
        model.selectedTab = .models
        renderPanel(model: model, scheme: .dark, to: dir.appendingPathComponent("panel-models-dark.png"))
        renderPanel(model: model, scheme: .light, to: dir.appendingPathComponent("panel-models-light.png"))

        // 3. Popover Settings (Dark & Light)
        model.selectedTab = .settings
        renderPanel(model: model, scheme: .dark, to: dir.appendingPathComponent("panel-settings-dark.png"))
        renderPanel(model: model, scheme: .light, to: dir.appendingPathComponent("panel-settings-light.png"))

        // 4. HUD Listening & Pasted confirmation
        renderHUD(
            view: FlowHUDView(
                state: .recording,
                feedback: nil,
                level: 0.58,
                preview: "Ship Flow v2.11.0 with instant CoreML dictation right from the menu bar.",
                since: Date().addingTimeInterval(-4),
                language: .en
            ),
            to: dir.appendingPathComponent("hud-listening.png")
        )
        renderHUD(
            view: FlowHUDView(
                state: .idle,
                feedback: .pasted,
                level: 0,
                preview: "",
                since: nil,
                language: .en
            ),
            to: dir.appendingPathComponent("hud-pasted.png")
        )

        // 5. Native Vocabulary Editor & Flow Hub (Dark & Light)
        model.selectedVocabularyTab = .snippets
        renderWindow(
            VocabularyEditorView(model: model, onClose: {}),
            width: 560,
            height: 450,
            scheme: .dark,
            to: dir.appendingPathComponent("vocabulary-dark.png")
        )
        model.selectedHubTab = .history
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 660,
            height: 500,
            scheme: .dark,
            to: dir.appendingPathComponent("hub-dark.png")
        )
        renderWindow(
            FlowHubView(model: model, player: RecoveryAudioPlayer()),
            width: 660,
            height: 500,
            scheme: .light,
            to: dir.appendingPathComponent("hub-light.png")
        )

        model.recoveryRecordings = [
            AudioRecoveryEntry(
                url: URL(fileURLWithPath: "/tmp/recording-1.wav"),
                createdAt: Date().addingTimeInterval(-180),
                durationSeconds: 14.2,
                transcript: "Ship Flow v2.11.0 with the new native interface and Dynamic Island HUD."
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
            width: 660,
            height: 500,
            scheme: .dark,
            to: dir.appendingPathComponent("hub-audio-dark.png")
        )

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
