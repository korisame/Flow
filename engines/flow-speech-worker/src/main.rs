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
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use transcribe_cpp::{
    disable_logging, CancelToken, Error as TranscribeError, Model, ModelOptions, RunOptions,
    Session, SessionOptions, Task, TimestampKind, TranscriptStyle,
};

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_PCM_BYTES: usize = 64 * 1024 * 1024;
const MIN_SAMPLES_20MS: usize = 320;
#[cfg(target_os = "macos")]
const MADVISE_CHUNK_BYTES: usize = 16 * 1024 * 1024;

#[cfg(unix)]
static CANCEL_PIPE_WRITE_FD: AtomicI32 = AtomicI32::new(-1);

#[cfg(unix)]
mod sys_unix {
    use std::ffi::c_void;

    #[cfg(target_os = "macos")]
    pub const SIGUSR1: i32 = 30;
    #[cfg(not(target_os = "macos"))]
    pub const SIGUSR1: i32 = 10;

    pub const ESRCH: i32 = 3;
    pub const F_GETFL: i32 = 3;
    pub const F_SETFL: i32 = 4;
    #[cfg(target_os = "macos")]
    pub const O_NONBLOCK: i32 = 4;
    #[cfg(not(target_os = "macos"))]
    pub const O_NONBLOCK: i32 = 0o4000;

    #[cfg(target_os = "macos")]
    pub const PROT_READ: i32 = 1;
    #[cfg(target_os = "macos")]
    pub const MAP_PRIVATE: i32 = 2;
    #[cfg(target_os = "macos")]
    pub const MADV_WILLNEED: i32 = 3;

    extern "C" {
        pub fn pipe(fds: *mut i32) -> i32;
        pub fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        pub fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
        pub fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
        pub fn close(fd: i32) -> i32;
        pub fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        pub fn kill(pid: i32, sig: i32) -> i32;
        #[cfg(target_os = "macos")]
        pub fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        #[cfg(target_os = "macos")]
        pub fn setiopolicy_np(iotype: i32, scope: i32, policy: i32) -> i32;
        #[cfg(target_os = "macos")]
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        #[cfg(target_os = "macos")]
        pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        #[cfg(target_os = "macos")]
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
}

#[cfg(unix)]
extern "C" fn handle_sigusr1(_sig: i32) {
    let fd = CANCEL_PIPE_WRITE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let byte: u8 = 1;
        unsafe {
            let _ = sys_unix::write(fd, &byte as *const u8 as *const _, 1);
        }
    }
}

#[cfg(unix)]
fn install_cancel_signal_watcher(active_cancel: Arc<Mutex<Option<CancelToken>>>) {
    let mut fds = [0i32; 2];
    if unsafe { sys_unix::pipe(fds.as_mut_ptr()) } != 0 {
        return;
    }
    let read_fd = fds[0];
    let write_fd = fds[1];
    unsafe {
        let flags = sys_unix::fcntl(write_fd, sys_unix::F_GETFL);
        if flags >= 0 {
            let _ = sys_unix::fcntl(write_fd, sys_unix::F_SETFL, flags | sys_unix::O_NONBLOCK);
        }
    }
    CANCEL_PIPE_WRITE_FD.store(write_fd, Ordering::Release);
    unsafe {
        let _ = sys_unix::signal(sys_unix::SIGUSR1, handle_sigusr1);
    }

    thread::spawn(move || {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe { sys_unix::read(read_fd, buf.as_mut_ptr() as *mut _, buf.len()) };
            if n > 0 {
                if let Ok(guard) = active_cancel.lock() {
                    if let Some(token) = guard.as_ref() {
                        token.cancel();
                    }
                }
            } else if n == 0 {
                break;
            } else {
                let err = io::Error::last_os_error().raw_os_error();
                if err == Some(4) {
                    continue; // EINTR
                }
                break;
            }
        }
        unsafe {
            let _ = sys_unix::close(read_fd);
        }
    });
}

#[cfg(not(unix))]
fn install_cancel_signal_watcher(_active_cancel: Arc<Mutex<Option<CancelToken>>>) {}

#[cfg(unix)]
fn spawn_parent_watchdog(active_cancel: Arc<Mutex<Option<CancelToken>>>) {
    let Ok(raw) = env::var("FLOW_SPEECH_PARENT_PID") else {
        return;
    };
    let Ok(ppid) = raw.trim().parse::<i32>() else {
        return;
    };
    if ppid <= 1 {
        return;
    }
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(1));
        let rc = unsafe { sys_unix::kill(ppid, 0) };
        if rc == -1 && io::Error::last_os_error().raw_os_error() == Some(sys_unix::ESRCH) {
            if let Ok(guard) = active_cancel.lock() {
                if let Some(token) = guard.as_ref() {
                    token.cancel();
                }
            }
            std::process::exit(0);
        }
    });
}

#[cfg(not(unix))]
fn spawn_parent_watchdog(_active_cancel: Arc<Mutex<Option<CancelToken>>>) {}

#[cfg(target_os = "macos")]
fn spawn_madvise_willneed(model_path: String, warming: Arc<AtomicBool>) {
    if warming
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    thread::spawn(move || {
        use std::os::unix::io::AsRawFd;
        struct ResetGuard(Arc<AtomicBool>);
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = ResetGuard(warming);

        let Ok(file) = fs::File::open(&model_path) else {
            return;
        };
        let Ok(meta) = file.metadata() else {
            return;
        };
        let len = meta.len() as usize;
        if len == 0 {
            return;
        }
        let ptr = unsafe {
            sys_unix::mmap(
                std::ptr::null_mut(),
                len,
                sys_unix::PROT_READ,
                sys_unix::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return;
        }
        let mut offset = 0usize;
        while offset < len {
            let chunk = MADVISE_CHUNK_BYTES.min(len - offset);
            unsafe {
                let _ = sys_unix::madvise(ptr.add(offset), chunk, sys_unix::MADV_WILLNEED);
            }
            offset += chunk;
        }
        unsafe {
            let _ = sys_unix::munmap(ptr, len);
        }
    });
}

#[cfg(not(target_os = "macos"))]
fn spawn_madvise_willneed(_model_path: String, _warming: Arc<AtomicBool>) {}

#[cfg(target_os = "macos")]
fn boost_process_priority() {
    // QOS_CLASS_USER_INTERACTIVE = 0x21; IOPOL_TYPE_DISK = 0, SCOPE_PROCESS = 0, IOPOL_IMPORTANT = 1
    unsafe {
        let _ = sys_unix::pthread_set_qos_class_self_np(0x21, 0);
        let _ = sys_unix::setiopolicy_np(0, 0, 1);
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
    active_cancel: Option<&Arc<Mutex<Option<CancelToken>>>>,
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

    let token = if let Some(slot) = active_cancel {
        let t = CancelToken::new();
        session.set_cancel_token(&t);
        if let Ok(mut guard) = slot.lock() {
            *guard = Some(t.clone());
        }
        Some(t)
    } else {
        None
    };

    let outcome = session.run(pcm, &opts);

    if let Some(slot) = active_cancel {
        if let Ok(mut guard) = slot.lock() {
            *guard = None;
        }
        session.clear_cancel_token();
    }
    drop(token);

    match outcome {
        Ok(transcript) => Ok((transcript.text.trim().to_string(), transcript.language)),
        Err(TranscribeError::Aborted { .. }) => Err("cancelled".into()),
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
    let active_cancel: Arc<Mutex<Option<CancelToken>>> = Arc::new(Mutex::new(None));
    let warming = Arc::new(AtomicBool::new(false));
    spawn_parent_watchdog(Arc::clone(&active_cancel));
    install_cancel_signal_watcher(Arc::clone(&active_cancel));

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
    if !cfg.no_mmap {
        spawn_madvise_willneed(cfg.model_path.clone(), Arc::clone(&warming));
    }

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
    let mut pcm_buf: Vec<u8> = Vec::new();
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
                if !cfg.no_mmap {
                    spawn_madvise_willneed(cfg.model_path.clone(), Arc::clone(&warming));
                }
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

        let t_req = Instant::now();
        let pcm = if let Some(n_bytes) = req.pcm_f32_bytes {
            if n_bytes > MAX_PCM_BYTES || n_bytes % 4 != 0 {
                let _ = emit(
                    &mut out,
                    &ErrorResponse {
                        error: format!("invalid pcm_f32_bytes: {n_bytes}"),
                    },
                );
                break;
            }
            if pcm_buf.len() < n_bytes {
                pcm_buf.resize(n_bytes, 0);
            }
            if n_bytes > 0 {
                if let Err(err) = reader.read_exact(&mut pcm_buf[..n_bytes]) {
                    let _ = emit(
                        &mut out,
                        &ErrorResponse {
                            error: format!("pcm_read_error: {err}"),
                        },
                    );
                    break;
                }
            }
            let sr = req.sample_rate.unwrap_or(wav::TARGET_SAMPLE_RATE);
            match wav::pcm_from_le_f32_bytes(&pcm_buf[..n_bytes], sr) {
                Ok(p) => p,
                Err(err) => {
                    let _ = emit(
                        &mut out,
                        &ErrorResponse {
                            error: format!("pcm_error: {err}"),
                        },
                    );
                    first_request = 0.0;
                    continue;
                }
            }
        } else {
            let audio_path = match req.audio_path.as_deref().map(str::trim) {
                Some(p) if !p.is_empty() => p,
                _ => {
                    let _ = emit(
                        &mut out,
                        &ErrorResponse {
                            error: "missing audio_path or pcm_f32_bytes".into(),
                        },
                    );
                    continue;
                }
            };
            match wav::load_wav_mono_16k(Path::new(audio_path)) {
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
            }
        };

        let req_lang = normalize_language_arg(req.language.as_deref());
        match run_transcribe(
            &mut session,
            &pcm,
            style,
            req_lang.clone(),
            cfg.spec_k_drafts,
            Some(&active_cancel),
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
                if emit(&mut out, &ErrorResponse { error: err }).is_err() {
                    break;
                }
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
        "[{engine_name}] loaded {} clips in {load_s:.3}s backend={}",
        loaded.len(),
        model.backend()
    );

    let mut results = Vec::with_capacity(loaded.len() + 1);
    for (idx, (clip, pcm, dur)) in loaded.iter().enumerate() {
        let t1 = Instant::now();
        let text = match run_transcribe(&mut session, pcm, TranscriptStyle::Clean, None, -1, None) {
            Ok((t, _)) => t,
            Err(e) => {
                eprintln!("[{engine_name}] clip {} failed: {e}", clip.id);
                return 1;
            }
        };
        let dt = t1.elapsed().as_secs_f64();
        let mode = if idx == 0 { "cold_auto" } else { "warm_auto" };
        let rtfx = dur / dt.max(1e-6);
        eprintln!(
            "[{engine_name}][{mode}] {} ({dur:.1}s): {dt:.3}s (rtfx={rtfx:.1}x) -> {text}",
            clip.id
        );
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

    if let Some((clip, pcm, dur)) = loaded.first() {
        let t1 = Instant::now();
        match run_transcribe(&mut session, pcm, TranscriptStyle::Clean, None, -1, None) {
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
