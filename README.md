# Flow

Current version: **2.7.0**. Native macOS SwiftUI dictation app, local speech recognition and optional offline punctuation cleanup.

## Build and verify

Requires macOS 14+, Swift/Xcode tooling and the pinned FluidAudio 0.17.3 dependency.

```sh
swift test -j 1
swift build -c release -j 1
/bin/bash make-app.sh
```

The packaging script builds a staging bundle under `.build`, resolves SwiftPM's actual release output directory, and reuses the installed FlowSwift app's signing identity when available. This preserves macOS permission matching when the same certificate remains in your keychain. Set `CODESIGN_IDENTITY` to your own identity on another machine; `CODESIGN_IDENTITY="-" /bin/bash make-app.sh` creates an ad-hoc development build, which can require granting permissions again.

Without a private ASR profile, transcription uses Parakeet Ultra Core ML pinned to revision `95eaa59a39d4394f047a4dc5cce480388a60d1b6`. An optional offline Whisper MLX profile loads a speech worker on first use and releases it after idle. Optional cleanup keeps processing local and preserves original text on failure. Model weights, recordings, transcript databases, local settings and compiled binaries are excluded.

The source was reconstructed in September 2026 and subsequently updated to Ultra. Historical recovery limitations are documented in RECOVERY.md.

## Changes and validation in 2.7.0

- **Concurrency, Swift 6, and reliability**: Compiled all four targets under `.swiftLanguageMode(.v6)`. Replaced `Recorder`'s polling thread with a generation-scoped `DispatchSourceTimer`, added `AVAudioEngineConfigurationChange` recovery, extracted a pure `HotkeyStateMachine` covering push-to-talk/hands-free/Escape/IPC transitions, switched the punctuation worker pipe to non-blocking `poll` I/O with parent-PID watchdog, kept warm Whisper workers alive across application-level `.reported` errors, and added clean `SIGTERM` shutdown handling.
- **Latency and resource efficiency**: Adaptive post-release tail capture (`0.04s–0.25s`), reused audio tap buffers, gated live-preview buffering, single `0.25s`-timeout pre-paste AX snapshot with `ax-char-count-delta` confirmation fallback, post-paste browser URL lookup, off-main clipboard restore scheduling, cached regexes and snippets, quieter Whisper worker logging (`verbose: None`, `clean_up_tokenization_spaces=False`), and optional silence-aligned `[22s, 28s]` incremental chunk decoding for long recordings (`ChunkSplitter`).
- **Modular architecture and daily UX**: Split `AppDelegate` into focused components (`HotkeyController`, `DictationPipeline`, `IPCController`, `MemoryLifecycleManager`, `MenuBarController`, `DictionaryPanels`, `LaunchAgentManager`, `FlowNotifier`) backed by rotating file logging (`FlowLogger` -> `~/.flow/app.log` mode `0600`). Added history search (`HistoryDB.search`), popover paste/copy without blocking main, ASR engine switcher, custom `user_aliases`, EN/IT hesitation filler cleanup with Italian verbal-command false-positive guards, and HUD timer cleanup.
- **Validation**: Swift 6 debug and release builds pass; 87 Swift unit tests pass (plus the env-gated `TranscriberLifecycleIntegrationTests` passing against local Whisper MLX); 25 Python unit tests pass; `FlowCLI` smoke checks (`process`, `inspect-audio`, `transcribe-profile`) pass; and the signed staging `.app` passes `codesign --verify --strict --deep` and isolated `FLOW_SMOKE_TEST=1` IPC v1 (`health`, `status`, `stop`, `cancel`, `SIGTERM` socket cleanup) checks.

## Changes in 2.6.4

Whisper dictation always uses the transcription task. When automatic language detection is uncertain and the first transcript also scores poorly, Flow checks up to two other languages supported by the audio and switches only if a candidate has significantly stronger decoding evidence.

## Changes in 2.6.3

Long Whisper recordings use timestamps and independent decoding windows even when an older local profile requests no timestamps. A larger per-window token allowance and temperature fallback prevent dense speech from being silently skipped. Sustained repetition triggers one recovery pass using independent short windows without dictionary prompts. If recovery still loops or loses an entire voiced window, Flow reports an error instead of deleting the tail and presenting a shortened transcript. Request time allowance grows with audio length. The qualified short-dictation settings remain unchanged.

Before recognition, Flow saves the five most recent original recordings locally in its private `audio-recovery` directory, with matching text after successful transcription. The history panel can reveal those recordings or retranscribe the latest one into history and the clipboard. Retrying does not paste into the currently focused application. Audio persists across restarts; a new sixth recording retires the oldest audio and matching text. Recording files use owner-only permissions. Disk-write failure is reported explicitly while recognition continues. This does not make recognition infallible or recover audio from a crash during microphone capture.

## Changes in 2.6.0

The selected speech model now appears consistently in settings, status, history and IPC. The optional Whisper worker starts when a recording begins, shares one serialized process, and exits after 30 seconds idle by default. It uses Flow's existing dictionary as ASR hints when enabled. Periodic live preview is disabled for this heavier on-demand engine. Model startup and request timeouts, bounded pipe messages, child exit recovery, and a 1 GiB available-memory / 3 GiB swap-growth guard bound the runtime. App exit also stops its owned child.

The existing Ultra path, deterministic text processing, clipboard and paste behavior remain unchanged. Profile installation and rollback are described in [local speech profiles](docs/local-speech-profiles.md). No weights or private benchmark recordings are distributed with the source.

## Changes and validation in 2.5.4

- Insertion no longer pays unconditional 60ms and 120ms sleeps. Clipboard writes finish before Cmd+V; AX verification begins immediately and polls more frequently for the first 200ms. The previous 1.32-second post-key verification budget is preserved, and clipboard restoration keeps a conservative 1.2-second grace period after confirmation. Unconfirmed insertion still preserves the recovery copy and never retries the paste.
- Model load, inference and cleanup share a serial asynchronous gate. Concurrent warmups reuse one model; a reload waits for previous cleanup, and cleanup waits for active inference. Idle evictions carry an activity generation so a new recording invalidates stale work before its preload Task starts. A cancelled preview skips decoding if cancellation arrived during model loading.
- Parakeet Ultra weights/revision, FluidAudio dependency, compute units, decoder configuration and text processing are unchanged. The 15-minute idle-release policy remains in place.

Validation: 51 Swift tests pass, including controlled-clock insertion tests, model lifecycle concurrency/failure/cancellation regressions, and an opt-in real CoreML lifecycle test (`FLOW_ASR_QA_AUDIO=<existing fixture> swift test -j 1`). Three fixed synthetic audio fixtures produced identical transcripts before and after this change; warmup and unload/reload also preserved the transcript. These are regression checks, not a new accuracy benchmark. Insertion tests use a simulated target and a real isolated pasteboard; they do not send keystrokes to foreground applications. Removal of the 180ms fixed wait is not a claim of a measured 180ms improvement in every application, and cold CoreML loading can still take seconds.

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

The latest published release is the historical v1.1.0 Python/Whisper app. It does not contain the current Swift app. Build 2.7.0 from source.

Offline punctuation cleanup additionally requires a local Python environment with the worker dependencies and FullStop model weights. Configure `FLOW_PUNCTUATION_PYTHON` and `FLOW_PUNCTUATION_MODEL` for your installation; see RECOVERY.md for the current local defaults. Without these resources, cleanup preserves the original transcription.
