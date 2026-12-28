//! Minimal zero-dependency RIFF WAV loader outputting 16 kHz mono float32 PCM.

use std::fmt;
use std::fs;
use std::path::Path;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const MAX_WAV_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavError(pub String);

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WavError {}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Read a WAV file from disk into mono float32 PCM at 16 kHz.
pub fn load_wav_mono_16k(path: &Path) -> Result<Vec<f32>, WavError> {
    let meta = fs::metadata(path).map_err(|e| WavError(format!("cannot stat wav: {e}")))?;
    if meta.len() > MAX_WAV_BYTES {
        return Err(WavError(format!("wav exceeds max size ({MAX_WAV_BYTES} bytes)")));
    }
    let bytes = fs::read(path).map_err(|e| WavError(format!("cannot read wav: {e}")))?;
    parse_wav_mono_16k(&bytes)
}

/// Parse RIFF WAV bytes into mono float32 PCM resampled to 16 kHz.
pub fn parse_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>, WavError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError("invalid RIFF/WAVE header".into()));
    }

    let mut fmt_tag: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = read_u32_le(bytes, pos + 4)
            .ok_or_else(|| WavError("truncated chunk header".into()))? as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or_else(|| WavError("chunk size overflow".into()))?;
        if payload_end > bytes.len() {
            // Allow a slightly truncated trailing data chunk only if we already have header bytes.
            if chunk_id == b"data" && fmt_tag.is_some() {
                data_slice = Some(&bytes[payload_start..]);
                break;
            }
            return Err(WavError("truncated chunk payload".into()));
        }
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(WavError("fmt chunk too short".into()));
            }
            let raw_tag = read_u16_le(payload, 0).unwrap();
            channels = read_u16_le(payload, 2).unwrap();
            sample_rate = read_u32_le(payload, 4).unwrap();
            bits_per_sample = read_u16_le(payload, 14).unwrap();

            let resolved_tag = if raw_tag == 0xFFFE {
                if payload.len() < 40 {
                    return Err(WavError("WAVE_FORMAT_EXTENSIBLE fmt chunk too short".into()));
                }
                // First two bytes of SubFormat GUID encode the base format tag (1=PCM, 3=IEEE_FLOAT).
                read_u16_le(payload, 24).unwrap()
            } else {
                raw_tag
            };
            fmt_tag = Some(resolved_tag);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        let padded_size = chunk_size + (chunk_size & 1);
        pos = payload_start
            .checked_add(padded_size)
            .ok_or_else(|| WavError("chunk offset overflow".into()))?;
    }

    let tag = fmt_tag.ok_or_else(|| WavError("missing fmt chunk".into()))?;
    let data = data_slice.ok_or_else(|| WavError("missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(WavError("invalid channel count or sample rate".into()));
    }

    let bytes_per_sample = match (tag, bits_per_sample) {
        (1, 16) => 2usize,
        (1, 24) => 3usize,
        (3, 32) => 4usize,
        _ => {
            return Err(WavError(format!(
                "unsupported WAV format tag={tag} bits={bits_per_sample}"
            )))
        }
    };

    let ch = channels as usize;
    let frame_stride = bytes_per_sample
        .checked_mul(ch)
        .ok_or_else(|| WavError("frame stride overflow".into()))?;
    let n_frames = data.len() / frame_stride;
    let mut mono = Vec::with_capacity(n_frames);
    let inv_ch = 1.0 / (ch as f32);

    for f in 0..n_frames {
        let frame_off = f * frame_stride;
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = frame_off + c * bytes_per_sample;
            let sample = match (tag, bits_per_sample) {
                (1, 16) => {
                    let v = i16::from_le_bytes([data[off], data[off + 1]]);
                    (v as f32) / 32768.0
                }
                (1, 24) => {
                    let raw = (data[off] as i32)
                        | ((data[off + 1] as i32) << 8)
                        | ((data[off + 2] as i32) << 16);
                    let signed = (raw << 8) >> 8;
                    (signed as f32) / 8_388_608.0
                }
                (3, 32) => read_f32_le(data, off).unwrap_or(0.0),
                _ => unreachable!(),
            };
            acc += sanitize_sample(sample);
        }
        mono.push(acc * inv_ch);
    }

    if sample_rate == TARGET_SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }
    Ok(resample_linear(&mono, sample_rate, TARGET_SAMPLE_RATE))
}

/// Decode raw little-endian IEEE 754 float32 mono PCM bytes, sanitizing non-finite
/// samples and resampling to 16 kHz when `sample_rate != TARGET_SAMPLE_RATE`.
pub fn pcm_from_le_f32_bytes(bytes: &[u8], sample_rate: u32) -> Result<Vec<f32>, WavError> {
    if bytes.len() % 4 != 0 {
        return Err(WavError("pcm_f32_bytes must be a multiple of 4".into()));
    }
    if sample_rate == 0 {
        return Err(WavError("invalid sample rate".into()));
    }
    let count = bytes.len() / 4;
    let mut mono = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(4) {
        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        mono.push(sanitize_sample(sample));
    }
    if sample_rate == TARGET_SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }
    Ok(resample_linear(&mono, sample_rate, TARGET_SAMPLE_RATE))
}

fn resample_linear(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr {
        return input.to_vec();
    }
    let duration = input.len() as f64 / src_sr as f64;
    let out_len = (duration * dst_sr as f64).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = (input.len() - 1) as f64;
    let scale = (input.len() as f64) / (out_len as f64);

    for i in 0..out_len {
        let pos = (i as f64 * scale).clamp(0.0, last);
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = input[idx];
        let s1 = input[(idx + 1).min(input.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_wav(tag: u16, channels: u16, sr: u32, bits: u16, payload: &[u8], extra_chunk: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched below
        buf.extend_from_slice(b"WAVE");

        if extra_chunk {
            buf.extend_from_slice(b"JUNK");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&[1, 2, 3, 0]); // odd size padded
        }

        buf.extend_from_slice(b"fmt ");
        let byte_rate = sr * channels as u32 * (bits as u32 / 8);
        let block_align = channels * (bits / 8);
        if tag == 0xFFFE {
            buf.extend_from_slice(&40u32.to_le_bytes());
            buf.extend_from_slice(&0xFFFEu16.to_le_bytes());
            buf.extend_from_slice(&channels.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&byte_rate.to_le_bytes());
            buf.extend_from_slice(&block_align.to_le_bytes());
            buf.extend_from_slice(&bits.to_le_bytes());
            buf.extend_from_slice(&22u16.to_le_bytes()); // cbSize
            buf.extend_from_slice(&bits.to_le_bytes()); // validBits
            buf.extend_from_slice(&0u32.to_le_bytes()); // channelMask
            let subfmt: u16 = if bits == 32 { 3 } else { 1 };
            buf.extend_from_slice(&subfmt.to_le_bytes());
            buf.extend_from_slice(&[0u8; 14]);
        } else {
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&channels.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&byte_rate.to_le_bytes());
            buf.extend_from_slice(&block_align.to_le_bytes());
            buf.extend_from_slice(&bits.to_le_bytes());
        }

        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            buf.push(0);
        }

        let riff_size = (buf.len() - 8) as u32;
        buf[4..8].copy_from_slice(&riff_size.to_le_bytes());
        buf
    }

    #[test]
    fn parses_float32_and_sanitizes_nonfinite() {
        let samples = [0.0f32, 0.25, -0.5, f32::NAN, f32::INFINITY, 2.0];
        let mut payload = Vec::new();
        for s in samples {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        let wav = build_wav(3, 1, 16_000, 32, &payload, true);
        let parsed = parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(parsed, vec![0.0, 0.25, -0.5, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn parses_pcm16_stereo_to_mono() {
        let frames: [(i16, i16); 2] = [(16384, -16384), (16384, 16384)];
        let mut payload = Vec::new();
        for (l, r) in frames {
            payload.extend_from_slice(&l.to_le_bytes());
            payload.extend_from_slice(&r.to_le_bytes());
        }
        let wav = build_wav(1, 2, 16_000, 16, &payload, false);
        let parsed = parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].abs() < 1e-6);
        assert!((parsed[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn parses_pcm24_extensible_and_resamples() {
        // 32 kHz -> 16 kHz halves sample count
        let mut payload = Vec::new();
        for _ in 0..8 {
            // +0.5 in 24-bit signed LE = 0x400000
            payload.extend_from_slice(&[0x00, 0x00, 0x40]);
        }
        let wav = build_wav(0xFFFE, 1, 32_000, 24, &payload, false);
        let parsed = parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(parsed.len(), 4);
        assert!((parsed[0] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(parse_wav_mono_16k(b"NOPE").is_err());
        assert!(parse_wav_mono_16k(b"RIFF\x04\x00\x00\x00WAVE").is_err());
    }

    #[test]
    fn decodes_inline_le_f32_pcm_and_resamples() {
        let samples = [0.0f32, 0.5, -0.5, f32::NAN, f32::INFINITY, 1.5];
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let decoded = pcm_from_le_f32_bytes(&bytes, 16_000).unwrap();
        assert_eq!(decoded, vec![0.0, 0.5, -0.5, 0.0, 0.0, 1.0]);

        let half = pcm_from_le_f32_bytes(&bytes, 32_000).unwrap();
        assert_eq!(half.len(), 3);
        assert!(pcm_from_le_f32_bytes(&[0u8; 3], 16_000).is_err());
    }
}
