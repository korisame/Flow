<div align="center">
  <img src="docs/assets/banner.png" alt="Flow: Offline Voice Dictation for macOS" width="800" />

  <h1>Flow</h1>
  <p><strong>Instant, 100% offline voice dictation for macOS: native SwiftUI, Apple FoundationModels cleanup, CoreML on Apple Neural Engine, offline meeting notes, and 6-language UI.</strong></p>

  <p>
    <a href="https://github.com/korisame/Flow/releases/latest"><img src="https://img.shields.io/github/v/release/korisame/Flow?style=flat-square&color=D97857" alt="Latest Release" /></a>
    <a href="https://github.com/korisame/Flow/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/korisame/Flow/ci.yml?branch=main&style=flat-square" alt="CI" /></a>
    <img src="https://img.shields.io/badge/macOS-14%2B-111318?style=flat-square" alt="macOS 14+" />
    <img src="https://img.shields.io/badge/Apple_Silicon-M1%2FM2%2FM3%2FM4-2ECCA8?style=flat-square" alt="Apple Silicon" />
    <img src="https://img.shields.io/badge/Swift-6.0-F05138?style=flat-square" alt="Swift 6" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-8599FA?style=flat-square" alt="MIT License" /></a>
  </p>

  <br />
  <img src="docs/assets/demo.gif" alt="Flow 100% Offline Voice Dictation Demo" width="760" />
</div>

---

Hold **Fn** (or **Right Option / Right Command / Right Control**) in any app, speak naturally, and release, or double-tap for hands-free mode. Flow transcribes completely on-device on Apple Silicon, resolves mid-sentence self-corrections, rewrites selected text on spoken command, and transcribes meetings offline with zero accounts, zero subscriptions, and zero cloud uploads.

## What's New in Flow 3.0.0

- **Apple Intelligence Offline Cleanup (`FoundationModels`, macOS 26+)**: Fixes false starts and mid-sentence self-corrections, respects your punctuation and custom glossary, and adapts formatting automatically for coding/AI tools, mail, and chat without inventing facts or drifting from your wording.
- **Voice Command Mode**: Select text in any app, hold your dictation key, and speak an instruction (such as *"Make this concise and formal"* or *"Translate to Italian"*) to rewrite the selection in place on Apple Silicon.
- **Screen Context Grounding & Self-Learning Dictionary**: Safely reads active window titles, filenames, code symbols, and visible names on screen (skipping API keys and secure fields) to reduce ASR typos, and learns from your manual post-paste edits in **Vocabulary -> Suggestions**.
- **Offline Meeting Recorder & Audio File Drop**: Record microphone plus optional **ScreenCaptureKit** system audio (no virtual audio drivers required), or drop `.m4a`, `.wav`, `.mp3`, `.mp4` voice notes onto the menu bar icon or **Flow Hub -> Meetings & Files** for speaker diarization, AI summaries, and Markdown export.
- **Interactive Post-Paste HUD Pill**: Hover or click **Undo**, **Raw**, **Polish**, or **Copy** directly from the floating confirmation pill without stealing app focus, with native macOS 26 Liquid Glass styling.
- **Canary 1B v2, English NeMo ITN & Neural Audio Enhancements**: Optional CoreML **Canary 1B v2** encoder-decoder model (`canary-1b-v2`), English inverse text normalization (`smart_itn`), opt-in `LocalVQE` neural noise suppression, and acoustic CTC vocabulary boosting.
- **Guided Interactive Onboarding & What's New**: Interactive 5-step first-run tour (including live keyboard keycap binding for your dictation hotkey), What's New changelog popup for upgrades, **Apple Shortcuts** (`AppIntents`), upgraded **`FlowCLI`** (`status`, `last`, `dictate`, `transcribe`, `version`), and 1-click SHA-256-verified DMG updates.

## Install in 10 seconds

### Option 1: Homebrew (Recommended)

```sh
brew install --cask korisame/tap/flow
```

### Option 2: 1-Line Installer

```sh
curl -fsSL https://raw.githubusercontent.com/korisame/Flow/main/install.sh | bash
```

Verifies the SHA-256 checksum, installs `/Applications/FlowSwift.app`, clears macOS quarantine, and opens Flow.

### Option 3: Direct DMG Download

Download **`Flow-3.2.1-arm64.dmg`** from [GitHub Releases](https://github.com/korisame/Flow/releases/latest), drag `FlowSwift.app` into `Applications`, and clear macOS quarantine once (this open-source release is ad-hoc signed without a paid Apple Developer ID certificate):

```sh
xattr -dr com.apple.quarantine /Applications/FlowSwift.app
```

On first launch, Flow matches your macOS language (**English, 简体中文, Español, Français, Deutsch, Italiano**) and opens an interactive **5-step setup guide** with live modifier-key detection, mic and HUD placement pickers, local intelligence toggles, 1-click model download, and an embedded playground. Upgrading from an earlier release opens the **What's New** tour once automatically.

---

## Interface & Built-in Model Selector

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/whats-new.png" alt="Flow 3.0 What's New and Interactive Guide" width="380" />
        <br />
        <sub><strong>Interactive Guide & What's New</strong>: live before/after examples across Cleanup, Voice Command, and Meetings in all 6 languages</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/setup-shortcuts.png" alt="First-Run Keycap Setup and Hardware Picker" width="380" />
        <br />
        <sub><strong>Guided Shortcut & Hardware Setup</strong>: press any modifier key live on your keyboard to bind your dictation hotkey</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/panel.png" alt="Flow 3-tab menu bar panel" width="380" />
        <br />
        <sub><strong>3-Tab Control Center</strong>: clickable mic stage with Prompt keycap cue, quick Meetings launch, compact stats, and searchable history</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/models.png" alt="Built-in CoreML model selector" width="380" />
        <br />
        <sub><strong>1-Click CoreML Model Selector</strong>: Parakeet family, Canary 1B v2, SenseVoice Small, plus optional local MLX profile management</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/meetings.png" alt="Offline Meetings & Audio File Drop in Flow Hub" width="380" />
        <br />
        <sub><strong>Offline Meetings & File Drop</strong>: capture mic + system audio, drop voice notes, separate speakers, and export Apple Intelligence summaries</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/hub.png" alt="Native Flow Hub window" width="380" />
        <br />
        <sub><strong>Flow Hub, Interactive HUD & Vocabulary</strong>: top-app stats, audio recovery playback, Learned-from-your-edits suggestions, and post-paste HUD actions</sub>
        <br /><br />
        <img src="docs/assets/hud.png" alt="Flow Dynamic Island HUD pill" width="320" />
        <br />
        <img src="docs/assets/hud-actions.png" alt="Interactive Post-Paste HUD Action Pill" width="320" />
      </td>
    </tr>
  </table>
</div>

### Pick the right model for your Mac

No Python or terminal setup needed. Flow downloads CoreML models natively from Hugging Face directly inside the app and recommends the best default based on your Mac's RAM:

| Model | Size | RAM | Languages | Strengths |
|---|---:|---:|---|---|
| **Parakeet Ultra** *(recommended on 16 GB+)* | ~595 MB | 16 GB+ | 25 European langs | Highest Parakeet accuracy + live preview on Apple Neural Engine |
| **Parakeet v3** | ~425 MB | 8 GB+ | 25 European langs | Fast everyday balance of speed & quality + live preview |
| **Parakeet Redux** *(recommended on 8 GB)* | ~180 MB | 8 GB+ | 25 European langs | Ultra-light 2-bit weights, near-instant load + live preview |
| **Parakeet v2 (English)** | ~425 MB | 8 GB+ | English only | Fastest CoreML accuracy for English-only workflows |
| **Canary 1B v2** *(beta)* | ~1.1 GB | 16 GB+ | 25 European langs | Optional 1B encoder-decoder model for deeper EU fidelity |
| **SenseVoice Small** | ~250 MB | 8 GB+ | 50+ (EU & Asia) | Compact multilingual model covering Chinese + European/Asian languages |
| **Custom Rust Metal Worker (`native-cohere-v2`)** *(power users)* | ~1.5 GB | 16 GB+ | 14 languages | Cohere Transcribe 2.0 `Q5_K_M` via `mmap` (~146-170 MB dirty RAM, zero Python, inline PCM) |
| **Custom Local MLX Profile** *(legacy)* | custom | 16 GB+ | 99 languages | Run local MLX Whisper (e.g. Large v3 6-bit) via `asr-profile.json` |

---

## Why Flow?

| Feature | Flow | Paid cloud dictation apps |
|---|---|---|
| **Price & license** | Free & open source (MIT) | \$10 to \$20 / month subscriptions |
| **Privacy** | 100% on-device audio, AI cleanup & summaries | Audio and screen text sent to remote servers |
| **Native stack** | Pure SwiftUI + CoreML / ANE + Apple `FoundationModels` | Electron wrappers / heavy webviews |
| **Voice Commands & Meetings** | Built-in inline rewrite, call recording & drop | Separate add-ons or paywalled tiers |
| **Automation** | `FlowCLI` + Apple Shortcuts App Intents + Unix IPC | Limited or proprietary APIs |

### Everyday dictation & automation polish

- **Native SwiftUI desktop UI**: 3-tab popover (**Home | Models | Settings**) with adaptive Light/Dark contrast, unified Flow coral accent, grouped Settings cards, interactive Vocabulary Editor window (Dictionary, Aliases, Snippets, Learned Corrections & Suggestions), and 3-tab Flow Hub (**History | Meetings & Files | Recent Audio**).
- **Resilient pasting everywhere**: Single fast Accessibility snapshot with fallback `ax-char-count-delta` confirmation for Electron/Monaco editors, non-blocking clipboard restoration, automatic clipboard retention if paste isn't confirmed, and 4.5s post-paste edit observation for local dictionary learning.
- **Incremental long dictation & recovery**: Powered by `FluidAudio 0.18.5` CoreML + ANE; silence-aligned `[22s, 28s]` chunked decoding cuts wait time on long monologues; the last 5 dictation audio clips stay privately (`0600`) in `~/.flow/audio-recovery` for one-click retranscription.
- **CLI & Shortcuts automation**: Run `FlowCLI status`, `FlowCLI last`, `FlowCLI dictate start|stop|cancel`, or `FlowCLI transcribe audio.m4a --diarize --summarize --json`, or trigger Flow intents directly inside Apple Shortcuts.

---

## Build from Source

Requires **macOS 14+**, **Xcode / Swift 6 toolchain**, and Apple Silicon (for Neural Engine execution). On macOS 26+ with Xcode 26+, Flow compiles Apple `FoundationModels` and `.glassEffect` enhancements automatically while remaining source-compatible with macOS 14/15 toolchains.

```sh
git clone https://github.com/korisame/Flow.git
cd Flow
swift test -j 2
swift build -c release -j 2
/bin/bash make-app.sh          # builds a signed staging .app under .build/
```

To build a public ad-hoc signed `.dmg` with `SHA256SUMS.txt`:

```sh
/bin/bash scripts/make-dmg.sh
```

Advanced users running external MLX Whisper workers can see [local speech profiles](docs/local-speech-profiles.md) and [RECOVERY.md](RECOVERY.md).

## Validation Summary (`3.2.1`)

- Compiles all four Swift targets (`FlowCore`, `FlowCLI`, `FlowApp`, `FlowCoreTests`) cleanly under `.swiftLanguageMode(.v6)` with `FluidAudio 0.18.5` in debug and release builds, plus the native Rust Metal worker (`engines/flow-speech-worker`, `transcribe-cpp 0.6.0`).
- `swift test`: **169 Swift unit tests executed, 0 failures** (`1` env-gated integration test `TranscriberLifecycleIntegrationTests` skipped unless `FLOW_ASR_QA_AUDIO` is provided).
- `cargo test` (`engines/flow-speech-worker`): **9 Rust unit tests passed**, 0 failures.
- Python unit tests: **18 tests executed, 0 failures** (`8` optional MLX/`mlx_audio`/soundfile integration cases skipped on stock Python).
- `plutil -lint` verified on `Info.plist` and all 6 `.lproj/InfoPlist.strings` bundles; `FlowCLI` bundled and signed inside `FlowSwift.app/Contents/MacOS/`.
- Note: UI screenshots above and animated `demo.gif` were rendered directly from Flow's SwiftUI views with sample data; physical microphone capture and foreground Accessibility paste are exercised in interactive desktop sessions.

---

<details>
<summary><strong>Release History (v3.2.1 to v2.5.2)</strong></summary>

### 3.2.1
- Stabilized short-phrase `FlowLanguage` confidence and detection checks across macOS `NaturalLanguage` versions (`isConfidentlyEnglish` now accepts explicit `detectedLanguage: "en"` when no other language dominates below `0.70`, and short-phrase test expectations tolerate ambiguous bilingual input).
- Consolidated CI into a single `build-and-test` job on `macos-26` (with `concurrency: cancel-in-progress: true` and Rust worker tests appended) and migrated Release workflow to `macos-26`.

### 3.2.0
- Added native **Rust + Metal** speech worker (`engines/flow-speech-worker`, `worker_kind: "native-cohere-v2"`) powered by `transcribe-cpp 0.6.0` with read-only `mmap` GGUF weights (`cohere-transcribe-2.0-Q5_K_M.gguf`), eliminating the Python/MLX runtime and cutting dirty memory footprint from ~2.56 GB to ~146-170 MB on Apple M4.
- Added zero-WAV inline little-endian Float32 PCM streaming over `stdin`, cooperative `SIGUSR1` cancellation wired to `transcribe-cpp` `CancelToken`, non-blocking `madvise(MADV_WILLNEED)` page warming, and a `FLOW_SPEECH_PARENT_PID` watchdog.
- Tuned incremental chunking thresholds to `10/14/18 s` (`0.30 s` pause) to match Rust Metal throughput (~25-29x realtime) with fewer mid-sentence chunk boundaries.
- Fixed IPC framing (`FlowIPCServer` orders event emission after JSON-RPC responses; `FlowIPCClient` skips interleaved `FlowIPCEventEnvelope` lines) so `FlowCLI dictate start` and `cancel` behave reliably, and eliminated spurious `[asr] preload failed: exited` logs on immediate cancellation.
- Added a `rust-worker-test` job to `.github/workflows/ci.yml` and updated `README.md` and `docs/local-speech-profiles.md`.

### 3.1.0
- Added optional offline **Cohere Transcribe 2.0 (6-bit MLX)** speech worker (`mlx-cohere-v2`) with optimized decode path (no per-layer encoder eval, async decoder pipelining, interactive QoS + important disk I/O, active-only wired memory limit, 64 MB cache cap, and swap-eviction detection/recycling on hotkey press).
- Hardened privacy and supply chain: `.private` macOS Unified Logging with transcript redaction by default, `0700`/`0600` permissions on local config/DB/logs/CSV, mandatory HTTPS + SHA-256 verification in both `UpdateChecker` and `install.sh`, SHA-pinned GitHub Actions, and private user-defined ASR rescue rules loaded from `~/.flow/asr-rescues.json`.
- Eliminated main-thread stalls and operational debt: bounded/time-budgeted `FlowLexiconGuard` cache with dictionary prefiltering, automatic SQLite WAL checkpointing, non-blocking async `Paster` and `ASRWorkerProcess` / `LocalCleanupModel` shutdown, automatic XCTest file-log isolation, `timings.csv` rotation, safe `AXUIElement` type checks, lock-guarded `FlowAppleIntelligence.generate`, bundled `FlowCLI`, `LaunchAgent` label aligned to `com.shaun.flowswift`, and scrubbed synthetic test fixtures.
- Improved dictation quality: ellipsis/camelCase/domain-safe capitalization plus fresh-start sentence capitalization, quiet-audio normalization on incremental chunks/tails, `6/8/11 s` incremental chunking, preferred-language short-phrase detection, guarded Italian `barra -> /` ITN and macOS Dock rescue, Voice Command gating when `ai_backend` is `"none"`, and two-stage (`2.0 s` / `4.5 s`) self-learning probes.

### 3.0.5
- Fixed `replaceDraft` two-phase paste rejections (`instant(textChanged)`) in Electron, Chromium, and ProseMirror editors (such as ChatGPT and Antigravity) by tolerating synthetic trailing newlines, zero-width spaces, and non-breaking spaces while keeping full protection against user edits or moved carets.
- Tuned Apple Intelligence cleanup instructions (`buildCleanupPrompt`) to actively repair clear split/merged words and unmistakable phonetic ASR typos without altering valid wording, verb polarity, or speaker perspective.
- Upgraded `trimTrailingSilence` with an adaptive speech-floor envelope so long trailing room-noise segments after speech ends (such as idle hands-free recordings) are trimmed before ASR decoding.

### 3.0.4
- Removed Prompt Mode completely (`FlowDictationMode.prompt`, secondary hotkey interception, `prompt_hotkey` and `prompt_voice_send` preferences, UI pickers/tabs/badges, and localization strings) so all modifier keys other than your chosen dictation hotkey remain free and standard dictation uses faithful Apple Intelligence cleanup everywhere.

### 3.0.3
- Restricted Apple Intelligence Prompt Mode strictly to explicit triggers (`mode == .prompt` / dedicated Prompt key) so standard `Fn` dictation in coding and AI apps stays faithful instead of auto-paraphrasing context or inverting verbs.
- Strengthened both cleanup and Prompt Mode instructions to preserve verb polarity (`lasciare` vs `convertire`), first/second-person perspective, proper nouns, and embedded English expressions inside non-English dictation, while normalizing stray whitespace around multi-line bullet lists and guarding user-spoken openers in `sanitizeOutput`.
- Aligned Smart App Adaptation and Prompt Mode UI descriptions across all 6 localized strings bundles.

### 3.0.2
- Switched Apple Intelligence cleanup and Prompt Mode to `SystemLanguageModel(useCase: .general, guardrails: .permissiveContentTransformations)` with low-temperature generation (`temperature: 0.1`), eliminating false-positive safety refusals on everyday dictations.
- Eliminated screen-context window-title poisoning by dropping overlapping Title-Case bigrams and filtering `<context_terms>` through `ScreenContextExtractor.relevantTerms(_:for:)` so only phonetically or orthographically matching terms reach Apple Intelligence.
- Hardened Prompt Mode as a strict rewriter (rejecting assistant answer lists, normalizing any leaked Unicode dashes, avoiding double fallback calls on model errors, raising the auto Prompt threshold to 140 chars while keeping the dedicated Prompt hotkey at any length), skipped two-phase `instant_paste` churn on auto Prompt Mode, recorded accurate Phase 2 fallback deliveries in SQLite history, and limited automatic What's New popups to `major.minor` version changes.

### 3.0.1
- Fixed pasting into Flow's own SwiftUI setup tutorial / Try It playground and native windows by registering the standard AppKit Edit menu (`Cmd+V`, `Copy`, `Cut`, `Undo`, `Select All`) and dispatching in-process `NSText.paste(_:)` reliably.
- Automatically focuses the Try It editor on opening, skips Flow's own window title from screen context grounding, strips inline leaked XML delimiter tags from Apple Intelligence responses, runs dedicated Prompt Mode regardless of normal dictation cleanup backend, and skips two-phase draft churn in Prompt Mode.

### 3.0.0
- Added Apple `FoundationModels` offline intelligence (smart cleanup, Voice Command Mode, Prompt Mode with optional dedicated shortcut, meeting summaries), Screen Context Grounding, Self-Learning Dictionary, Offline Meeting Recorder + audio file drop, `Canary 1B v2`, English NeMo ITN, opt-in `LocalVQE` & CTC vocab boost, interactive post-paste HUD pill + macOS 26 Liquid Glass, 5-step interactive welcome tour & What's New guide, Apple Shortcuts, `FlowCLI` expansions, and 1-click SHA-256 DMG updates.

### 2.11.2 / 2.11.1
- Added trash button to remove custom local MLX worker profiles directly from the Models tab (with optional trashing of safe external model folders), adaptive noise-floor VAD, cross-script retry, and input volume ducking refinements.

### 2.10.0
- Added customizable dictation hotkeys (`Fn`, `Right ⌥`, `Right ⌘`, `Right ⌃`), CoreAudio microphone selector, automatic media ducking, 6-language voice snippet triggers, 24-hour GitHub update checker, Parakeet Ultra dictionary/stutter polish, `FluidAudio 0.18.5`, animated `demo.gif`, and automated tag-based DMG releases.

### 2.9.0
- Added native **6-language localization** (**English, 简体中文, Español, Français, Deutsch, Italiano**) with automatic macOS language detection, instant in-app switching, `.lproj/InfoPlist.strings` system prompts, Chinese-aware `SenseVoice Small` default recommendation, and expanded multilingual verbal commands/fillers.

### 2.8.0
- Added built-in CoreML Model Selector (`Parakeet Ultra`, `Parakeet v3`, `Parakeet Redux`, `Parakeet v2`, `SenseVoice Small`, plus optional custom MLX worker profile) with 1-click download progress, live switching, cache deletion, and RAM-aware default recommendations.
- Added 3-step first-run onboarding guide, public DMG / 1-line `install.sh` / Homebrew cask packaging (`korisame/tap/flow`), GitHub Actions CI, and refreshed README screenshots.

### 2.7.0
- Enabled Swift 6 language mode across all targets, replaced polling recorder watchdog with generation-scoped `DispatchSourceTimer`, added `AVAudioEngineConfigurationChange` recovery, and extracted `HotkeyStateMachine`.
- Split monolithic `AppDelegate` into focused controllers (`HotkeyController`, `DictationPipeline`, `IPCController`, `MemoryLifecycleManager`, `MenuBarController`, `DictionaryPanels`, `LaunchAgentManager`, `FlowNotifier`) + rotating `0600` file logger (`~/.flow/app.log`).
- Added history search, custom `user_aliases`, non-blocking popover paste/copy, IT/EN filler cleanup with natural-Italian verbal command guards, silence-aligned incremental long dictation (`ChunkSplitter`), AX timeout clamping, and graceful `SIGTERM` socket cleanup.

### 2.6.4 to 2.6.0
- Spoken-language verification and timestamped/chunked Whisper recovery for long recordings.
- Private local 5-recording audio recovery store with one-click retranscription.
- Optional serialized on-demand MLX Whisper worker profile with bounded timeouts and memory guards.

### 2.5.4 to 2.5.2
- Adaptive AX paste verification (removing unconditional sleeps), serialized `ModelSession` gate, conservative dictionary matching, UTF-16 caret checks, and multi-item clipboard preservation.

</details>

## License & Support

Released under the [MIT License](LICENSE). If Flow saves you time every day, you can [buy me a coffee on Ko-fi](https://ko-fi.com/shaungori).
