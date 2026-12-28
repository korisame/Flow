# Local speech profiles

Flow keeps the built-in pinned Ultra model as its default. To select an existing local speech worker (native Rust Metal or legacy MLX Whisper/Cohere), save `~/.flow/asr-profile.json` and restart Flow. Paths belong to this machine; they are never committed. This file is trusted local configuration and selects an executable with your user permissions. Flow does not download a runtime or weights for this optional mode.

## Native Rust Metal worker (`native-cohere-v2`, recommended)

Build the standalone binary (zero Python runtime, links only Apple system frameworks):

```sh
cd engines/flow-speech-worker
CMAKE_POLICY_VERSION_MINIMUM=3.5 cargo build --release
```

Install `target/release/FlowSpeechWorker` and point `~/.flow/asr-profile.json` to a `cohere-transcribe-2.0` GGUF model (such as `cohere-transcribe-2.0-Q5_K_M.gguf`):

```json
{
  "version": 1,
  "display_name": "Cohere Transcribe 2.0 (Q5_K_M Rust Metal)",
  "model_label": "cohere-transcribe-2.0-q5_k_m-rust",
  "selection_id": "cohere-transcribe-2.0-q5_k_m-rust",
  "executable": "/absolute/path/to/FlowSpeechWorker",
  "worker_kind": "native-cohere-v2",
  "use_dictionary": false,
  "idle_unload_seconds": 180,
  "startup_timeout_seconds": 30,
  "request_timeout_seconds": 90,
  "engine_config": {
    "model_path": "/absolute/path/to/cohere-transcribe-2.0-Q5_K_M.gguf",
    "transcript_mode": "clean",
    "backend": "metal",
    "no_mmap": false,
    "n_threads": 4
  }
}
```

Weights are memory-mapped read-only (`no_mmap: false`) so macOS can reclaim clean pages under memory pressure without swapping. Flow streams sanitized little-endian Float32 PCM inline over `stdin` (`pcm_f32_bytes` + `sample_rate`) with zero temporary WAV files on disk, warms pages asynchronously via `madvise(MADV_WILLNEED)`, supports cooperative cancellation over `SIGUSR1`, and exits cleanly when `FLOW_SPEECH_PARENT_PID` terminates.

## Legacy Python MLX profile (`mlx-whisper` / `mlx-cohere-v2`)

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

Since 2.6.3, recordings longer than 30 seconds override unsafe legacy generation options: timestamped decoding, no previous-text conditioning, a minimum 400-token window budget, and temperature fallback are mandatory for long audio. Healthy short recordings retain the profile's options. Sustained repetition triggers an independent 20-second-window recovery pass without prompts; a failed recovery is an error, not a shortened success. Request timeout grows by 1.5 seconds for each audio second beyond 30, in addition to the profile's base timeout. No runtime or weights are downloaded.

The app retains the five latest original recordings privately under its data directory's `audio-recovery` folder. History exposes reveal and retranscribe actions. A retry writes history and clipboard only, never an automatic paste. Audio and successful text survive app restart. When a sixth recording arrives, the oldest recording and matching text are removed. A storage failure is reported without preventing recognition.

```sh
swift test -j 2
swift build -c release -j 2
.build/release/FlowCLI transcribe-profile /path/to/profile.json /path/to/existing.wav
.build/release/FlowCLI inspect-audio /path/to/existing.wav
FLOW_ASR_QA_PROFILE=/path/to/profile.json FLOW_ASR_QA_AUDIO=/path/to/existing.wav swift test -j 2 --filter TranscriberLifecycleIntegrationTests
```

`transcribe-profile` reports text, load/decode time, the worker PID and actual unloaded state. The original `transcribe` CLI command always uses Ultra for a reproducible baseline. IPC `health` reports `asrSelection`, `asrModel`, `asrLoaded`, and `asrWorkerPID` while a child exists. `modelReady` means initialization completed; it is separate from residency. The opt-in lifecycle test never opens a microphone or pastes text. The local debug notification action `asr_file:<existing.wav>` tests the installed app's ASR alone, writes a private `~/.flow/asr-qa-last.json`, and schedules the normal idle release.

For reproducible comparisons, pin model/runtime revisions, retain raw outputs and failed attempts, distinguish split-recording from whole-recording tests, and measure actual child exit. Under ordinary background load, timings are provisional; process RSS alone does not account for all Metal/CoreML memory. Inference optimizations for unrelated generative targets are not evidence of ASR support.

## Release latency diagnostics

History now contains an additive, nullable `latency_json` column. Existing rows
and the legacy `timings.csv` format remain unchanged. The JSON records monotonic
seconds since boot for the stop request (Fn release for push-to-talk), completion
of capture including its existing 250 ms tail, enqueue/dequeue, recognition,
paste dispatch, and successful AX confirmation. Dispatch is not proof that text
appeared. Missing confirmation remains absent, including when verification is
disabled. Hands-free uses its stop request; file-only tests have no key-release
milestone and must not be reported as physical release latency.

`modelWaitS` measures the remaining model/session wait at transcription time,
not total startup hidden behind recording. `modelWasLoadedAtStop` distinguishes
residency at release. Worker startup separately reports imports/materialization;
worker recognition reports first-use versus repeated requests and generation
versus post-generation release. This does not measure microphone hardware lag.

Optional `engine_config` flags `flow_encoder_reuse` and `flow_tokenizer_only`
select Flow-owned adapters. Both default off until qualified locally. Adapters
are gated on the exact MLX Audio, MLX and Transformers versions pinned in
`speech-runtime-requirements.txt`; other versions use the unmodified loader and
encoder. No installed dependency is edited. The encoder cache is bounded to two
windows, cleared after each request, and reuses features only for equal inputs
including padding. Short recordings can have different language-detection and
decoding padding; those features must not be substituted. The tokenizer-only
loader retains the same local HF tokenizer and alignment-head metadata while
omitting the unused HF audio feature extractor. It preserves strict weight
loading and offline operation. The experimental batching path was rejected after measurement and is not shipped.

`flow_shared_language_window` is a separate, explicit qualification option: for
short clips, language identification consumes the exact zero-padded first decode
window. The upstream default instead includes an encoded-silence tail for that
language pass. Decoding input stays unchanged, but language-ID input does change;
this is not a claim of mathematical equivalence. Enable only after automatic
language and exact transcript parity against the default on representative
Italian/English recordings. Neither a fixed language hint nor a cached previous
language is used. All features remain request-local.

Further locally qualified options (also off by default) are:

- `flow_cross_attention_reuse`: reuse the decoder's audio key/value projections
  between language detection and transcription only when encoded audio is the
  same object or identical in shape, dtype and values. Self-attention starts
  empty for every new prompt. A single audio window is retained and cleared
  after the request, including failures. This changes no arithmetic on a hit.
- `flow_fast_attention`: `encoder`, `decoder`, or `all` selects MLX's fused
  scaled dot-product attention. Query/key pre-scaling and additive masks match
  the pinned implementation. Softmax operation ordering differs, so qualify
  exact transcripts and automatic language IDs locally. Requests requiring
  attention scores for word alignment or streaming keep the original attention.
- `flow_dense_encoder`: expand the existing affine quantized encoder values
  into half-precision arrays during key-down preload. It uses the same local
  weight files and dictionary. Dense and quantized matrix multiplication can
  round differently, so transcript parity is required. This adds active memory
  only for the worker's lifetime; no expanded model is saved to disk.

The existing preload begins before microphone recording starts. Preparation is
included in worker startup `prepare_s`, not hidden from startup totals. History's
remaining model wait reveals when a short dictation finishes before preparation.
Startup diagnostics also record expanded layer count and active/peak MLX bytes.
These options preserve the existing 30-second idle unload and do not load a
worker at application launch. Numerical parity on finite fixtures does not
establish universal accuracy; preserve the original profile for rollback.
