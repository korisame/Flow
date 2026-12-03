<div align="center">
  <img src="docs/assets/banner.png" alt="Flow — Offline Voice Dictation for macOS" width="800" />

  <h1>Flow</h1>
  <p><strong>Instant, 100% offline voice dictation for macOS — native SwiftUI, Apple Neural Engine, built-in CoreML model selector, and 6-language UI.</strong></p>

  <p>
    <a href="https://github.com/korisame/Flow/releases/latest"><img src="https://img.shields.io/github/v/release/korisame/Flow?style=flat-square&color=D97857" alt="Latest Release" /></a>
    <a href="https://github.com/korisame/Flow/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/korisame/Flow/ci.yml?branch=main&style=flat-square" alt="CI" /></a>
    <img src="https://img.shields.io/badge/macOS-14%2B-111318?style=flat-square" alt="macOS 14+" />
    <img src="https://img.shields.io/badge/Apple_Silicon-M1%2FM2%2FM3%2FM4-2ECCA8?style=flat-square" alt="Apple Silicon" />
    <img src="https://img.shields.io/badge/Swift-6.0-F05138?style=flat-square" alt="Swift 6" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-8599FA?style=flat-square" alt="MIT License" /></a>
  </p>
</div>

---

Hold **Fn** in any app, speak naturally, and release — or double-tap **Fn** for hands-free mode. Flow transcribes completely on-device with CoreML / Apple Neural Engine and pastes straight where your cursor is, with zero accounts, zero subscriptions, and zero cloud audio uploads.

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

Download **`Flow-2.9.0-arm64.dmg`** from [GitHub Releases](https://github.com/korisame/Flow/releases/latest), drag `FlowSwift.app` into `Applications`, and clear macOS quarantine once (this open-source release is ad-hoc signed without a paid Apple Developer ID certificate):

```sh
xattr -dr com.apple.quarantine /Applications/FlowSwift.app
```

On first launch, Flow automatically matches your macOS language (**English, 简体中文, Español, Français, Deutsch, Italiano**) and walks you through a **3-step onboarding guide**: choosing and downloading your preferred speech model (with instant switching across all 6 UI languages anytime), granting permissions, and trying your first dictation.

---

## Interface & Built-in Model Selector

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/panel.png" alt="Flow menu bar panel" width="380" />
        <br />
        <sub><strong>Menu bar control center</strong> — live waveform, stats, history search, and instant paste/copy</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/models.png" alt="Built-in CoreML model selector" width="380" />
        <br />
        <sub><strong>1-click Model Selector</strong> — download, switch live, or clear model cache</sub>
      </td>
    </tr>
  </table>
  <br />
  <img src="docs/assets/hud.png" alt="Flow floating HUD pill" width="430" />
  <br />
  <sub><strong>Floating HUD pill</strong> — subtle dark glass status near your cursor with live preview on Parakeet models</sub>
</div>

### Pick the right model for your Mac

No Python or terminal setup needed. Flow downloads CoreML models natively from Hugging Face directly inside the app and recommends the best default based on your Mac's RAM:

| Model | Size | RAM | Languages | Strengths |
|---|---:|---:|---|---|
| **Parakeet Ultra** *(recommended on 16 GB+)* | ~595 MB | 16 GB+ | 25 European langs | Highest Parakeet accuracy + live preview on ANE |
| **Parakeet v3** | ~425 MB | 8 GB+ | 25 European langs | Fast everyday balance of speed & quality + live preview |
| **Parakeet Redux** *(recommended on 8 GB)* | ~180 MB | 8 GB+ | 25 European langs | Ultra-light 2-bit weights, near-instant load + live preview |
| **Parakeet v2 (English)** | ~425 MB | 8 GB+ | English only | Fastest CoreML accuracy for English-only workflows |
| **SenseVoice Small** | ~250 MB | 8 GB+ | 50+ (EU & Asia) | Compact CTC coverage for European + Asian languages |
| **Custom Local MLX Profile** *(power users)* | custom | 16 GB+ | 99 languages | Run local MLX Whisper (e.g. Large v3 6-bit) via `asr-profile.json` |

---

## Why Flow?

| Feature | Flow | Paid cloud dictation apps |
|---|---|---|
| **Price & license** | Free & open source (MIT) | \$10–\$20 / month subscriptions |
| **Privacy** | 100% on-device audio & text | Audio sent to remote servers |
| **Native stack** | Pure SwiftUI + CoreML / ANE | Electron wrappers / heavy webviews |
| **Multi-model switching** | 5 built-in CoreML models + local MLX hook | Locked to cloud endpoint |
| **Local safety net** | Keeps last 5 recordings on-device for 1-click retry | Lost if network drops |

### Everyday dictation polish

- **6-language native experience**: Auto-detects **English, 简体中文, Español, Français, Deutsch, and Italiano** from macOS (with live in-app switching, localized `.lproj` permission prompts, and Chinese-aware `SenseVoice Small` default recommendation).
- **Fast capture mechanics**: Hold **Fn** for push-to-talk (adaptive `40–250ms` tail capture so final syllables never clip), double-tap **Fn** for hands-free mode, or press **Esc** anytime to cancel immediately.
- **Custom dictionary & personal aliases**: Teach Flow your project names, colleagues, and custom rules (e.g. `claudio -> Claude`), plus auto-discover recurring capitalized terms from your local history.
- **Smart filler removal & verbal commands**: Strips hesitation fillers (`um`, `uh`, `uhm`, `ehm`, `euh`, `ähm`, `äh`) and converts spoken formatting across all 6 languages (`new line`, `punto interrogativo`, `nueva línea`, `问号`, `fragezeichen`, with Italian/Spanish/German natural-phrase guards).
- **Resilient pasting everywhere**: Single fast Accessibility snapshot with fallback `ax-char-count-delta` confirmation for Electron/Monaco editors, non-blocking clipboard restoration, and automatic clipboard retention if paste isn't confirmed.
- **Incremental long dictation & recovery**: Optional silence-aligned `[22s, 28s]` chunked decoding cuts wait time on long monologues; the last 5 audio clips are stored privately (`0600`) in `~/.flow/audio-recovery` for one-click retranscription.
- **Optional offline punctuation cleanup**: Runs FullStop locally when configured without rewriting your wording.

---

## Build from Source

Requires **macOS 14+**, **Xcode / Swift 6 toolchain**, and Apple Silicon (for Neural Engine execution):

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

## Validation Summary (`2.9.0`)

- Compiles all four targets (`FlowCore`, `FlowCLI`, `FlowApp`, `FlowCoreTests`) cleanly under `.swiftLanguageMode(.v6)` in both debug and release builds, with `plutil -lint` verified on `Info.plist` and all 6 `.lproj/InfoPlist.strings` bundles.
- `swift test -j 2`: **94 Swift unit tests passed**, 0 failures (`1` env-gated integration test `TranscriberLifecycleIntegrationTests` skipped unless `FLOW_ASR_QA_AUDIO` is provided; `95` total executed).
- Python unit tests (`-B -m unittest discover -s Tests/FlowCoreTests`): **25 tests passed**.
- Note: UI screenshots above were rendered in v2.8.0 directly from Flow's SwiftUI views with synthetic demo data; physical microphone capture and foreground Accessibility paste are exercised in interactive desktop sessions.

---

<details>
<summary><strong>Release History (v2.8.0 – v2.5.2)</strong></summary>

### 2.8.0
- Added built-in CoreML Model Selector (`Parakeet Ultra`, `Parakeet v3`, `Parakeet Redux`, `Parakeet v2`, `SenseVoice Small`, plus optional custom MLX worker profile) with 1-click download progress, live switching, cache deletion, and RAM-aware default recommendations.
- Added 3-step first-run onboarding guide, public DMG / 1-line `install.sh` / Homebrew cask packaging (`korisame/tap/flow`), GitHub Actions CI, and refreshed README screenshots.

### 2.7.0
- Enabled Swift 6 language mode across all targets, replaced polling recorder watchdog with generation-scoped `DispatchSourceTimer`, added `AVAudioEngineConfigurationChange` recovery, and extracted `HotkeyStateMachine`.
- Split monolithic `AppDelegate` into focused controllers (`HotkeyController`, `DictationPipeline`, `IPCController`, `MemoryLifecycleManager`, `MenuBarController`, `DictionaryPanels`, `LaunchAgentManager`, `FlowNotifier`) + rotating `0600` file logger (`~/.flow/app.log`).
- Added history search, custom `user_aliases`, non-blocking popover paste/copy, IT/EN filler cleanup with natural-Italian verbal command guards, silence-aligned incremental long dictation (`ChunkSplitter`), AX timeout clamping, and graceful `SIGTERM` socket cleanup.

### 2.6.4 – 2.6.0
- Spoken-language verification and timestamped/chunked Whisper recovery for long recordings.
- Private local 5-recording audio recovery store with one-click retranscription.
- Optional serialized on-demand MLX Whisper worker profile with bounded timeouts and memory guards.

### 2.5.4 – 2.5.2
- Adaptive AX paste verification (removing unconditional sleeps), serialized `ModelSession` gate, conservative dictionary matching, UTF-16 caret checks, and multi-item clipboard preservation.

</details>

## License & Support

Released under the [MIT License](LICENSE). If Flow saves you time every day, you can [buy me a coffee on Ko-fi](https://ko-fi.com/shaungori).
