//! JSONL protocol & configuration schema compatible with FlowSwift's ASRWorkerProcess.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use transcribe_cpp::{Backend, TranscriptStyle};

pub const COHERE_SUPPORTED_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

fn default_transcript_mode() -> String {
    "clean".to_string()
}

fn default_backend() -> String {
    "metal".to_string()
}

fn default_threads() -> i32 {
    4
}

fn default_spec_k_drafts() -> i32 {
    -1
}

#[derive(Debug, Clone, Deserialize)]
pub struct EngineConfig {
    pub model_path: String,
    #[serde(default = "default_transcript_mode")]
    pub transcript_mode: String,
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default)]
    pub no_mmap: bool,
    #[serde(default = "default_threads")]
    pub n_threads: i32,
    #[serde(default = "default_spec_k_drafts")]
    pub spec_k_drafts: i32,
}

impl EngineConfig {
    /// Accepts either a flat engine config JSON or a profile wrapper containing `engine_config`.
    pub fn from_json_str(raw: &str) -> Result<Self, serde_json::Error> {
        #[derive(Deserialize)]
        struct Wrapper {
            engine_config: EngineConfig,
        }
        if let Ok(w) = serde_json::from_str::<Wrapper>(raw) {
            return Ok(w.engine_config);
        }
        serde_json::from_str::<EngineConfig>(raw)
    }

    pub fn resolved_backend(&self) -> Backend {
        match self.backend.trim().to_ascii_lowercase().as_str() {
            "metal" => Backend::Metal,
            "auto" => Backend::Auto,
            "cpu" => Backend::Cpu,
            "cpu_accel" | "cpuaccel" => Backend::CpuAccel,
            _ => Backend::Metal,
        }
    }

    pub fn resolved_style(&self) -> TranscriptStyle {
        match self.transcript_mode.trim().to_ascii_lowercase().as_str() {
            "verbatim" => TranscriptStyle::Verbatim,
            _ => TranscriptStyle::Clean,
        }
    }
}

/// Map an incoming language hint to a Cohere-supported ISO code or `None` (`auto`).
pub fn normalize_language_arg(raw: Option<&str>) -> Option<String> {
    let clean = raw?.trim().to_ascii_lowercase().replace('_', "-");
    if clean.is_empty() || clean == "auto" {
        return None;
    }
    let base = clean.split('-').next()?;
    if COHERE_SUPPORTED_LANGUAGES.contains(&base) {
        Some(base.to_string())
    } else {
        None
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct WorkerRequest {
    #[serde(default)]
    pub operation: Option<String>,
    #[serde(default)]
    pub audio_path: Option<String>,
    #[serde(default)]
    pub pcm_f32_bytes: Option<usize>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub language: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ReadyResponse {
    pub ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timing: Option<BTreeMap<String, f64>>,
}

#[derive(Debug, Serialize)]
pub struct TranscribeResponse {
    pub text: String,
    pub language: Option<String>,
    pub wall_s: f64,
    pub timing: BTreeMap<String, f64>,
}

#[derive(Debug, Serialize)]
pub struct UnloadResponse {
    pub unloaded: bool,
}

#[derive(Debug, Serialize)]
pub struct WarmupResponse {
    pub warmed: bool,
    pub wall_s: f64,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flat_and_wrapped_engine_config() {
        let flat = r#"{"model_path":"/tmp/m.gguf"}"#;
        let cfg = EngineConfig::from_json_str(flat).unwrap();
        assert_eq!(cfg.model_path, "/tmp/m.gguf");
        assert_eq!(cfg.resolved_backend(), Backend::Metal);
        assert_eq!(cfg.resolved_style(), TranscriptStyle::Clean);
        assert!(!cfg.no_mmap);
        assert_eq!(cfg.n_threads, 4);

        let wrapped = r#"{"version":1,"engine_config":{"model_path":"/tmp/m2.gguf","transcript_mode":"verbatim","backend":"cpu","no_mmap":true,"n_threads":6}}"#;
        let cfg2 = EngineConfig::from_json_str(wrapped).unwrap();
        assert_eq!(cfg2.model_path, "/tmp/m2.gguf");
        assert_eq!(cfg2.resolved_backend(), Backend::Cpu);
        assert_eq!(cfg2.resolved_style(), TranscriptStyle::Verbatim);
        assert!(cfg2.no_mmap);
        assert_eq!(cfg2.n_threads, 6);
    }

    #[test]
    fn normalizes_language_hints() {
        assert_eq!(normalize_language_arg(Some("it-IT")).as_deref(), Some("it"));
        assert_eq!(normalize_language_arg(Some(" EN_us ")).as_deref(), Some("en"));
        assert_eq!(normalize_language_arg(Some("auto")), None);
        assert_eq!(normalize_language_arg(Some("sv-SE")), None);
        assert_eq!(normalize_language_arg(None), None);
    }

    #[test]
    fn serializes_protocol_responses() {
        let mut timing = BTreeMap::new();
        timing.insert("generate_s".to_string(), 0.42);
        timing.insert("first_request".to_string(), 1.0);
        let resp = TranscribeResponse {
            text: "Ciao mondo.".into(),
            language: Some("it".into()),
            wall_s: 0.42,
            timing,
        };
        let v: serde_json::Value = serde_json::to_value(resp).unwrap();
        assert_eq!(v["text"], "Ciao mondo.");
        assert_eq!(v["language"], "it");
        assert_eq!(v["timing"]["first_request"], 1.0);
    }

    #[test]
    fn parses_inline_pcm_request() {
        let raw = r#"{"pcm_f32_bytes":16,"sample_rate":16000,"language":"it"}"#;
        let req: WorkerRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.pcm_f32_bytes, Some(16));
        assert_eq!(req.sample_rate, Some(16000));
        assert_eq!(req.language.as_deref(), Some("it"));
        assert!(req.audio_path.is_none());
    }
}
