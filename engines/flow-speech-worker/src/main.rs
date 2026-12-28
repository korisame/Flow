//! Persistent native Rust Metal ASR worker for FlowSwift.

mod protocol;
mod wav;

use protocol::{
    normalize_language_arg, EngineConfig, ErrorResponse, ReadyResponse, TranscribeResponse,
    UnloadResponse, WarmupResponse, WorkerRequest,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;
use transcribe_cpp::{
    disable_logging, Error as TranscribeError, Model, ModelOptions, RunOptions, Session,
    SessionOptions, Task, TimestampKind, TranscriptStyle,
};

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MIN_SAMPLES_20MS: usize = 320;

#[cfg(target_os = "macos")]
fn boost_process_priority() {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        fn setiopolicy_np(iotype: i32, scope: i32, policy: i32) -> i32;
    }
    // QOS_CLASS_USER_INTERACTIVE = 0x21; IOPOL_TYPE_DISK = 0, SCOPE_PROCESS = 0, IOPOL_IMPORTANT = 1
    unsafe {
        let _ = pthread_set_qos_class_self_np(0x21, 0);
        let _ = setiopolicy_np(0, 0, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn boost_process_priority() {}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn emit<T: Serialize>(out: &mut impl Write, payload: &T) -> io::Result<()> {
    let mut line = serde_json::to_vec(payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    line.push(b'\n');
    out.write_all(&line)?;
    out.flush()
}

fn read_bounded_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>) -> io::Result<usize> {
    buf.clear();
    let mut limited = Read::by_ref(reader).take((MAX_REQUEST_BYTES + 1) as u64);
    let n = limited.read_until(b'\n', buf)?;
    if n > MAX_REQUEST_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "request line exceeds 1 MiB",
        ));
    }
    Ok(n)
}

fn run_transcribe(
    session: &mut Session,
    pcm: &[f32],
    style: TranscriptStyle,
    language: Option<String>,
    spec_k_drafts: i32,
) -> Result<(String, Option<String>), String> {
    if pcm.len() < MIN_SAMPLES_20MS {
        return Ok((String::new(), None));
    }
    let opts = RunOptions {
        task: Task::Transcribe,
        timestamps: TimestampKind::None,
        transcript_style: style,
        language,
        spec_k_drafts,
        ..Default::default()
    };
    match session.run(pcm, &opts) {
        Ok(transcript) => Ok((transcript.text.trim().to_string(), transcript.language)),
        Err(TranscribeError::OutputTruncated { message, partial }) => {
            if let Some(p) = partial {
                let text = p.text.trim().to_string();
                if !text.is_empty() {
                    eprintln!("[warn] output truncated, returning partial: {message}");
                    return Ok((text, p.language));
                }
            }
            Err(format!("output_truncated: {message}"))
        }
        Err(TranscribeError::OutputRepetition { message, partial }) => {
            if let Some(p) = partial {
                let text = p.text.trim().to_string();
                if !text.is_empty() {
                    eprintln!("[warn] output repetition stopped, returning partial: {message}");
                    return Ok((text, p.language));
                }
            }
            Err(format!("output_repetition: {message}"))
        }
        Err(err) => Err(err.to_string()),
    }
}

fn serve(config_path: &str) -> i32 {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let t0 = Instant::now();

    let cfg = match fs::read_to_string(config_path)
        .map_err(|e| format!("failed to read config: {e}"))
        .and_then(|s| EngineConfig::from_json_str(&s).map_err(|e| format!("invalid config: {e}")))
    {
        Ok(c) => c,
        Err(err) => {
            let _ = emit(
                &mut out,
                &ReadyResponse {
                    ready: false,
                    load_s: None,
                    backend: None,
                    error: Some(err),
                    timing: None,
                },
            );
            return 1;
        }
    };

    if !Path::new(&cfg.model_path).exists() {
        let _ = emit(
            &mut out,
            &ReadyResponse {
                ready: false,
                load_s: None,
                backend: None,
                error: Some(format!("model path does not exist: {}", cfg.model_path)),
                timing: None,
            },
        );
        return 1;
    }

    let model_opts = ModelOptions {
        backend: cfg.resolved_backend(),
        device: None,
        no_mmap: cfg.no_mmap,
        metadata_only: false,
    };

    let t_load = Instant::now();
    let model = match Model::load_with(&cfg.model_path, &model_opts) {
        Ok(m) => m,
        Err(err) => {
            let _ = emit(
                &mut out,
                &ReadyResponse {
                    ready: false,
                    load_s: None,
                    backend: None,
                    error: Some(format!("model load failed: {err}")),
                    timing: None,
                },
            );
            return 1;
        }
    };

    let sess_opts = SessionOptions {
        n_threads: cfg.n_threads.max(1),
        ..Default::default()
    };
    let mut session = match model.session_with(&sess_opts) {
        Ok(s) => s,
        Err(err) => {
            let _ = emit(
                &mut out,
                &ReadyResponse {
                    ready: false,
                    load_s: None,
                    backend: None,
                    error: Some(format!("session init failed: {err}")),
                    timing: None,
                },
            );
            return 1;
        }
    };
    let model_load_s = t_load.elapsed().as_secs_f64();
    let load_s = t0.elapsed().as_secs_f64();
    let backend_name = model.backend().trim().to_ascii_lowercase();

    let mut ready_timing = BTreeMap::new();
    ready_timing.insert("model_load_s".to_string(), round4(model_load_s));
    if emit(
        &mut out,
        &ReadyResponse {
            ready: true,
            load_s: Some(round4(load_s)),
            backend: Some(backend_name),
            error: None,
            timing: Some(ready_timing),
        },
    )
    .is_err()
    {
        return 1;
    }

    let style = cfg.resolved_style();
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut line_buf = Vec::with_capacity(4096);
    let mut first_request = 1.0f64;

    loop {
        match read_bounded_line(&mut reader, &mut line_buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                let _ = emit(
                    &mut out,
                    &ErrorResponse {
                        error: format!("read_error: {err}"),
                    },
                );
                break;
            }
        }
        let line = match std::str::from_utf8(&line_buf) {
            Ok(s) => s.trim(),
            Err(err) => {
                let _ = emit(
                    &mut out,
                    &ErrorResponse {
                        error: format!("invalid_utf8: {err}"),
                    },
                );
                continue;
            }
        };
        if line.is_empty() {
            continue;
        }
        let req: WorkerRequest = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(err) => {
                let _ = emit(
                    &mut out,
                    &ErrorResponse {
                        error: format!("invalid_json: {err}"),
                    },
                );
                continue;
            }
        };

        if let Some(op) = req.operation.as_deref() {
            if op == "unload" {
                drop(session);
                drop(model);
                let _ = emit(&mut out, &UnloadResponse { unloaded: true });
                return 0;
            }
            if op == "warmup" {
                let _ = emit(
                    &mut out,
                    &WarmupResponse {
                        warmed: true,
                        wall_s: 0.0,
                    },
                );
                continue;
            }
        }

        let audio_path = match req.audio_path.as_deref().map(str::trim) {
            Some(p) if !p.is_empty() => p,
            _ => {
                let _ = emit(
                    &mut out,
                    &ErrorResponse {
                        error: "missing audio_path".into(),
                    },
                );
                continue;
            }
        };

        let t_req = Instant::now();
        let pcm = match wav::load_wav_mono_16k(Path::new(audio_path)) {
            Ok(p) => p,
            Err(err) => {
                let _ = emit(
                    &mut out,
                    &ErrorResponse {
                        error: format!("wav_error: {err}"),
                    },
                );
                first_request = 0.0;
                continue;
            }
        };

        let req_lang = normalize_language_arg(req.language.as_deref());
        match run_transcribe(
            &mut session,
            &pcm,
            style,
            req_lang.clone(),
            cfg.spec_k_drafts,
        ) {
            Ok((text, detected_lang)) => {
                let wall_s = t_req.elapsed().as_secs_f64();
                let mut timing = BTreeMap::new();
                timing.insert("generate_s".to_string(), round4(wall_s));
                timing.insert("first_request".to_string(), first_request);
                let out_lang = req_lang.or(detected_lang);
                if emit(
                    &mut out,
                    &TranscribeResponse {
                        text,
                        language: out_lang,
                        wall_s: round4(wall_s),
                        timing,
                    },
                )
                .is_err()
                {
                    break;
                }
            }
            Err(err) => {
                let _ = emit(&mut out, &ErrorResponse { error: err });
            }
        }
        first_request = 0.0;
    }

    0
}

#[derive(Deserialize)]
struct BenchClipIn {
    id: String,
    path: String,
    #[serde(rename = "expectedLang")]
    expected_lang: String,
}

#[derive(Serialize)]
struct BenchResultOut {
    id: String,
    #[serde(rename = "expectedLang")]
    expected_lang: String,
    #[serde(rename = "passMode")]
    pass_mode: String,
    #[serde(rename = "audioS")]
    audio_s: f64,
    #[serde(rename = "inferS")]
    infer_s: f64,
    rtfx: f64,
    text: String,
    extra: String,
}

#[derive(Serialize)]
struct BenchReportOut {
    engine: String,
    model: String,
    #[serde(rename = "loadS")]
    load_s: f64,
    results: Vec<BenchResultOut>,
}

fn run_bench(model_path: &str, manifest_path: &str, out_path: &str, engine_name: &str) -> i32 {
    let manifest_raw = match fs::read_to_string(manifest_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read manifest: {e}");
            return 2;
        }
    };
    let clips: Vec<BenchClipIn> = match serde_json::from_str(&manifest_raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("invalid manifest: {e}");
            return 2;
        }
    };

    let mut loaded: Vec<(BenchClipIn, Vec<f32>, f64)> = Vec::with_capacity(clips.len());
    for clip in clips {
        match wav::load_wav_mono_16k(Path::new(&clip.path)) {
            Ok(pcm) => {
                let dur = pcm.len() as f64 / wav::TARGET_SAMPLE_RATE as f64;
                loaded.push((clip, pcm, dur));
            }
            Err(e) => {
                eprintln!("failed to load {}: {e}", clip.path);
                return 2;
            }
        }
    }

    let t0 = Instant::now();
    let model = match Model::load_with(
        model_path,
        &ModelOptions {
            backend: transcribe_cpp::Backend::Metal,
            device: None,
            no_mmap: false,
            metadata_only: false,
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("model load failed: {e}");
            return 1;
        }
    };
    let mut session = match model.session_with(&SessionOptions {
        n_threads: 4,
        ..Default::default()
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("session init failed: {e}");
            return 1;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "[{engine_name}] loaded {} clips in {load_s:.3}s backend={:?}",
        loaded.len(),
        model.backend()
    );

    let mut results = Vec::with_capacity(loaded.len() + 1);
    for (idx, (clip, pcm, dur)) in loaded.iter().enumerate() {
        let t1 = Instant::now();
        let text = match run_transcribe(&mut session, pcm, TranscriptStyle::Clean, None, -1) {
            Ok((t, _)) => t,
            Err(e) => {
                eprintln!("[{engine_name}] clip {} failed: {e}", clip.id);
                return 1;
            }
        };
        let dt = t1.elapsed().as_secs_f64();
        let mode = if idx == 0 { "cold_auto" } else { "warm_auto" };
        let rtfx = dur / dt.max(1e-6);
        eprintln!("[{engine_name}][{mode}] {} ({dur:.1}s): {dt:.3}s (rtfx={rtfx:.1}x) -> {text}", clip.id);
        results.push(BenchResultOut {
            id: clip.id.clone(),
            expected_lang: clip.expected_lang.clone(),
            pass_mode: mode.to_string(),
            audio_s: (dur * 100.0).round() / 100.0,
            infer_s: round4(dt),
            rtfx: (rtfx * 10.0).round() / 10.0,
            text,
            extra: "lang=auto".to_string(),
        });
    }

    // Warm repeat of clip 0
    if let Some((clip, pcm, dur)) = loaded.first() {
        let t1 = Instant::now();
        match run_transcribe(&mut session, pcm, TranscriptStyle::Clean, None, -1) {
            Ok((text, _)) => {
                let dt = t1.elapsed().as_secs_f64();
                let rtfx = dur / dt.max(1e-6);
                results.push(BenchResultOut {
                    id: clip.id.clone(),
                    expected_lang: clip.expected_lang.clone(),
                    pass_mode: "warm_auto".to_string(),
                    audio_s: (dur * 100.0).round() / 100.0,
                    infer_s: round4(dt),
                    rtfx: (rtfx * 10.0).round() / 10.0,
                    text,
                    extra: "lang=auto".to_string(),
                });
            }
            Err(e) => {
                eprintln!("[{engine_name}] warm repeat failed: {e}");
                return 1;
            }
        }
    }

    let report = BenchReportOut {
        engine: engine_name.to_string(),
        model: model_path.to_string(),
        load_s: round4(load_s),
        results,
    };
    let serialized = serde_json::to_vec_pretty(&report).unwrap();
    if let Err(e) = fs::write(out_path, serialized) {
        eprintln!("failed to write {out_path}: {e}");
        return 1;
    }
    eprintln!("[{engine_name}] DONE -> {out_path}");
    0
}

fn main() {
    disable_logging();
    boost_process_priority();

    let args: Vec<String> = env::args().skip(1).collect();
    let code = match args.as_slice() {
        [cfg] => serve(cfg),
        [flag, model, manifest, out] if flag == "--bench" => {
            let name = Path::new(model)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("rust-metal");
            run_bench(model, manifest, out, name)
        }
        [flag, model, manifest, out, name] if flag == "--bench" => {
            run_bench(model, manifest, out, name)
        }
        _ => {
            eprintln!("Usage: FlowSpeechWorker <config.json>");
            eprintln!("       FlowSpeechWorker --bench <model.gguf> <manifest.json> <out.json> [name]");
            2
        }
    };
    std::process::exit(code);
}
