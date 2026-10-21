# Local speech profiles

Flow keeps the built-in pinned Ultra model as its default. To select an existing local Whisper MLX installation, save `~/.flow/asr-profile.json` and restart Flow. Paths belong to this machine; they are never committed. This file is trusted local configuration and selects an executable with your user permissions. Flow does not download a runtime or weights for this optional mode.

Example, with placeholders to replace:

```json
{
  "version": 1,
  "display_name": "Whisper Large v3, 6 bit",
  "model_label": "your-pinned-ASR-revision;affine6-g64",
  "selection_id": "whisper-large-affine6-dictionary",
  "executable": "/absolute/path/to/asr-venv/bin/FlowSpeechRecognizer",
  "worker_kind": "mlx-whisper",
  "use_dictionary": true,
  "idle_unload_seconds": 30,
  "startup_timeout_seconds": 150,
  "request_timeout_seconds": 180,
  "engine_config": {
    "model_path": "/absolute/path/to/local-whisper-weights",
    "generate_options": {
      "temperature": 0,
      "sample_len": 256,
      "verbose": false,
      "return_timestamps": false
    }
  }
}
```

The executable must be a working Python interpreter in an environment containing `mlx-audio`, MLX and `psutil`. The tested runtime uses mlx-audio 0.6.1 and MLX 0.32.4. Give the actual executable a recognizable name; a symlink or argv label alone need not change its system-visible identity. When copying a Python executable, preserve its virtual-environment detection and dynamic-library search paths, then verify its imports and actual process name. The worker script is bundled with Flow. Its model loader is strict and offline, and all model assets must already exist locally.

At launch Flow validates profile paths without loading the model. First recording preloads it; transcription waits for the same worker. The existing “Free model when idle” setting controls idle eviction; leave it enabled to release the worker after the profile's interval. The worker is also stopped when Flow exits. A malformed profile produces an error instead of silently selecting a different model. Remove the profile and restart to return to Ultra; preserve existing Flow configuration and FluidAudio models.

The existing dictionary is supplied separately on each request. It is an ASR hint, not a guarantee of correct names or quantities. Whisper may hallucinate phrases on non-speech; Flow's existing audio gate still runs before transcription. Test actual noisy recordings for your environment. Fixed defaults do not establish accuracy for another speaker or workload.

## Verification

```sh
swift test -j 2
swift build -c release -j 2
.build/release/FlowCLI transcribe-profile /path/to/profile.json /path/to/existing.wav
.build/release/FlowCLI inspect-audio /path/to/existing.wav
FLOW_ASR_QA_PROFILE=/path/to/profile.json FLOW_ASR_QA_AUDIO=/path/to/existing.wav swift test -j 2 --filter TranscriberLifecycleIntegrationTests
```

`transcribe-profile` reports text, load/decode time, the worker PID and actual unloaded state. The original `transcribe` CLI command always uses Ultra for a reproducible baseline. IPC `health` reports `asrSelection`, `asrModel`, `asrLoaded`, and `asrWorkerPID` while a child exists. `modelReady` means initialization completed; it is separate from residency. The opt-in lifecycle test never opens a microphone or pastes text. The local debug notification action `asr_file:<existing.wav>` tests the installed app's ASR alone, writes a private `~/.flow/asr-qa-last.json`, and schedules the normal idle release.

For reproducible comparisons, pin model/runtime revisions, retain raw outputs and failed attempts, distinguish split-recording from whole-recording tests, and measure actual child exit. Under ordinary background load, timings are provisional; process RSS alone does not account for all Metal/CoreML memory. Inference optimizations for unrelated generative targets are not evidence of ASR support.
