# Flow

Current version: **2.5.2**. Native macOS SwiftUI dictation app, local Core ML transcription and optional offline punctuation cleanup.

## Build and verify

Requires macOS 14+, Swift/Xcode tooling and the pinned FluidAudio 0.17.3 dependency.

```sh
swift test
swift build -c release
/bin/bash make-app.sh
```

The packaging script builds a staging bundle and reuses the installed FlowSwift app's signing identity when available. This preserves macOS permission matching when the same certificate remains in your keychain. Set `CODESIGN_IDENTITY` to your own identity on another machine; `CODESIGN_IDENTITY="-" /bin/bash make-app.sh` creates an ad-hoc development build, which can require granting permissions again.

Transcription uses only Parakeet Ultra Core ML pinned to revision `95eaa59a39d4394f047a4dc5cce480388a60d1b6`. Optional cleanup keeps processing local and preserves original text on failure. The current local installation has cleanup disabled. Model weights, recordings, transcript databases, local settings and compiled binaries are excluded.

The source was reconstructed in September 2026 and subsequently updated to Ultra. Version 2.5.2 was built and installed on 12 October 2026. Historical recovery limitations are documented in RECOVERY.md.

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

The latest published release is the historical v1.1.0 Python/Whisper app. It does not contain the current 2.5.2 Swift source. Build 2.5.2 from source; a current standalone installer has not been published.

Offline punctuation cleanup additionally requires a local Python environment with the worker dependencies and FullStop model weights. Configure `FLOW_PUNCTUATION_PYTHON` and `FLOW_PUNCTUATION_MODEL` for your installation; see RECOVERY.md for the current local defaults. Without these resources, cleanup preserves the original transcription.
