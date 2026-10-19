# Flow

Current version: **2.5.3**. Native macOS SwiftUI dictation app, local Core ML transcription and optional offline punctuation cleanup.

## Build and verify

Requires macOS 14+, Swift/Xcode tooling and the pinned FluidAudio 0.17.3 dependency.

```sh
swift test -j 1
swift build -c release -j 1
/bin/bash make-app.sh
```

The packaging script builds a staging bundle under `.build`, resolves SwiftPM's actual release output directory, and reuses the installed FlowSwift app's signing identity when available. This preserves macOS permission matching when the same certificate remains in your keychain. Set `CODESIGN_IDENTITY` to your own identity on another machine; `CODESIGN_IDENTITY="-" /bin/bash make-app.sh` creates an ad-hoc development build, which can require granting permissions again.

Transcription uses only Parakeet Ultra Core ML pinned to revision `95eaa59a39d4394f047a4dc5cce480388a60d1b6`. Optional cleanup keeps processing local and preserves original text on failure. The current local installation has cleanup disabled. Model weights, recordings, transcript databases, local settings and compiled binaries are excluded.

The source was reconstructed in September 2026 and subsequently updated to Ultra. Version 2.5.3 was built and installed on 19 October 2026. Historical recovery limitations are documented in RECOVERY.md.

## Changes and validation in 2.5.3

- Hiding the HUD replaces its live/busy content with static idle content, so a completed dictation cannot leave an invisible repeating animation running. Microphone-level polling also stops when the HUD enters processing.
- Status-item width follows actual content geometry changes, including elapsed-time digit growth, without a permanent 0.5-second sizing poll. The panel's recording mark settles with a finite animation when idle.
- IPC status/health includes `asrLoaded`, distinct from `modelReady`, to verify actual model residency. The existing 15-minute ASR idle timeout and explicit unload-models action are preserved.

Validation: 35 Swift tests passed; 7 synthetic AppKit/SwiftUI checks covered recording/processing/hide/resume and status widths (23 → 70 → 84.5 → 23 points), including no repeated idle width callbacks. Release build, installed signing, IPC, accessibility, input hook, and explicit model unloading passed. Synthetic UI checks use a stub recorder/config; physical microphone, Fn-key and foreground paste were not exercised.

## Changes and validation in 2.5.2

- Conservative dictionary correction keeps ordinary words such as Italian `firma` and English `codes`, rejects ambiguous matches, and preserves punctuation and numbers between terms.
- Destructive voice commands act only on standalone utterances; explicit punctuation commands remain available.
- Clipboard restoration preserves images, file references, multiple items, and a new user copy made during dictation.
- Draft replacement checks the caret and uses UTF-16 text ranges, including emoji.
- Local IPC queues partial replies under backpressure instead of losing them.
- Live previews copy only the latest 18 seconds of audio and cancel on stop/reset; memory unloading is deferred while busy.

Validation: 35 Swift tests passed, release app/CLI built, a synthetic Italian Ultra transcription succeeded, and installed IPC/signing/accessibility/input-hook checks passed. Physical microphone, Fn-key and foreground-paste acceptance were not simulated. These checks are not an accuracy benchmark.

Known limitation: emergency reset does not yet cancel local transcriptions already queued for processing; their result can still be pasted when processing finishes.

## Distribution status

The latest published release is the historical v1.1.0 Python/Whisper app. It does not contain the current 2.5.3 Swift source. Build 2.5.3 from source; a current standalone installer has not been published.

Offline punctuation cleanup additionally requires a local Python environment with the worker dependencies and FullStop model weights. Configure `FLOW_PUNCTUATION_PYTHON` and `FLOW_PUNCTUATION_MODEL` for your installation; see RECOVERY.md for the current local defaults. Without these resources, cleanup preserves the original transcription.
