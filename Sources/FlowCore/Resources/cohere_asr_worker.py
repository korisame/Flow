#!/usr/bin/env python3
"""Persistent offline JSONL speech worker for MLX Cohere Transcribe 2.0."""

from __future__ import annotations

import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

COHERE_SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


def normalize_language_arg(raw_lang: Any) -> str:
    """Map an incoming language hint to a Cohere-supported code or 'auto'."""
    if not isinstance(raw_lang, str):
        return "auto"
    clean = raw_lang.strip().lower().replace("_", "-")
    if not clean:
        return "auto"
    base = clean.split("-", 1)[0]
    return base if base in COHERE_SUPPORTED_LANGUAGES else "auto"


def read_audio_mono_float32(audio_path: str, target_sr: int = 16000):
    """Load audio file as mono float32 numpy array at target_sr."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(audio_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr and data.size > 0:
        duration = data.shape[0] / float(sr)
        new_len = max(1, int(round(duration * target_sr)))
        x_old = np.linspace(0.0, 1.0, num=data.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return data


def _emit(proto_out: Any, payload: dict[str, Any]) -> None:
    proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    proto_out.flush()


def _supports_fast_path(model: Any) -> bool:
    model_dict = getattr(model, "model", None)
    return (
        isinstance(model_dict, dict)
        and "encoder" in model_dict
        and "decoder" in model_dict
        and hasattr(model, "_frontend")
        and hasattr(model, "_tokenizer")
        and hasattr(model, "prompt_tokens")
        and hasattr(model, "make_cache")
        and hasattr(model, "decode")
        and hasattr(model, "config")
    )


def _clear_mlx_cache(mx: Any) -> None:
    try:
        mx.eval([])
    except Exception:
        pass
    try:
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass


def transcribe_fast(
    model: Any,
    mx: Any,
    audio: Any,
    *,
    language: str,
    transcript_mode: str,
    max_tokens: int,
) -> str:
    """Transcribe mono float32 waveform without 48 per-layer encoder evals and with async decoder pipelining."""
    if not _supports_fast_path(model):
        res = model.generate(
            audio,
            language=language,
            transcript_mode=transcript_mode,
            max_tokens=max_tokens,
            verbose=False,
        )
        mx.eval([])
        return (getattr(res, "text", None) or "").strip()

    waveform = mx.array(audio, dtype=mx.float32)
    waveform = model._frontend._normalize_waveform(waveform)
    if waveform.size == 0:
        return ""

    prompt = model.prompt_tokens(language or "auto", transcript_mode)
    max_pos = int(model.config.decoder_config.get("max_position_embeddings", 4096))
    budget = min(int(max_tokens), max(1, max_pos - len(prompt)))

    sr = int(getattr(model, "sample_rate", 16000))
    chunk_size = 35 * sr
    search_size = 5 * sr
    window = 1600
    n_samples = int(waveform.shape[0])

    enc = model.model["encoder"]
    dec = model.model["decoder"]
    dtype = enc.subsampler.layers[0].weight.dtype
    eos_id = int(model.config.eos_token_id)

    segments_text: list[str] = []
    position = 0
    while position < n_samples:
        end = min(position + chunk_size, n_samples)
        if end < n_samples:
            start = max(position, end - search_size)
            if start < end - window:
                candidates = range(start, end - window, window)
                end = min(
                    candidates,
                    key=lambda i: float(mx.mean(waveform[i : i + window] ** 2).item()),
                )

        features, lengths = model._frontend([waveform[position:end]])
        features = features.astype(dtype)
        x, lengths = enc.subsampler(features, lengths)
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        for layer in enc.layers:
            x = layer(x, valid)
        encoded = enc.out_norm(x)
        memory = dec.proj(encoded)

        cache = model.make_cache()
        logits = model.decode(mx.array([prompt]), memory, valid, cache)
        next_tok = mx.argmax(logits[:, -1], axis=-1)
        mx.async_eval(next_tok)

        tokens: list[int] = []
        for _ in range(budget):
            cur = next_tok
            logits = model.decode(cur[:, None], memory, valid, cache)
            next_tok = mx.argmax(logits[:, -1], axis=-1)
            mx.async_eval(next_tok)
            token = int(cur.item())
            if token == eos_id:
                break
            tokens.append(token)
        mx.eval(next_tok)

        seg_text = model._tokenizer.decode(tokens, skip_special_tokens=True).strip()
        segments_text.append(seg_text)
        position = end

    joined = "".join(segments_text)
    has_cjk = any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in joined)
    no_space = language in ("ja", "zh") or (language in (None, "auto") and has_cjk)
    separator = "" if no_space else " "
    return separator.join(segments_text).strip()


def _boost_process_priority() -> None:
    """Request interactive QoS and important disk I/O so dictation isn't starved."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes

        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.pthread_set_qos_class_self_np(0x21, 0)  # QOS_CLASS_USER_INTERACTIVE
        libc.setiopolicy_np(0, 0, 1)  # IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, IOPOL_IMPORTANT
    except Exception:
        pass


def serve(config_path: str, proto_in: Any = None, proto_out: Any = None) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    _boost_process_priority()

    pin = proto_in or sys.stdin
    pout = proto_out or sys.stdout

    t_start = time.perf_counter()
    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        engine_cfg = cfg["engine_config"] if isinstance(cfg.get("engine_config"), dict) else cfg
        model_path = str(engine_cfg.get("model_path") or "").strip()
        if not model_path:
            raise ValueError("Missing engine_config.model_path")
        model_dir = Path(model_path)
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory does not exist: {model_path}")

        transcript_mode = str(engine_cfg.get("transcript_mode") or "clean").strip()
        if transcript_mode not in ("clean", "verbatim"):
            transcript_mode = "clean"
        max_tokens = int(engine_cfg.get("max_tokens") or 2048)

        t_imp0 = time.perf_counter()
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model

        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(64 * 1024 * 1024)

        wired_budget = 0
        if hasattr(mx, "set_wired_limit") and hasattr(mx, "device_info"):
            try:
                max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
                if max_ws > 0:
                    wired_budget = min(2_400_000_000, max_ws // 2)
            except Exception:
                wired_budget = 0

        imports_s = time.perf_counter() - t_imp0
        t_mod0 = time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr):
            model = load_model(str(model_dir))
            mx.eval(model.parameters())
        model_load_s = time.perf_counter() - t_mod0
    except Exception as exc:
        _emit(pout, {"ready": False, "error": str(exc)})
        return 1

    load_s = time.perf_counter() - t_start
    _emit(
        pout,
        {
            "ready": True,
            "load_s": round(load_s, 4),
            "timing": {
                "imports_s": round(imports_s, 4),
                "model_load_s": round(model_load_s, 4),
            },
        },
    )

    first_request = 1
    while True:
        line = pin.readline()
        if not line:
            break
        raw_line = line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except Exception as exc:
            _emit(pout, {"error": f"invalid_json: {exc}"})
            continue

        op = req.get("operation")
        if op == "unload":
            model = None
            gc.collect()
            try:
                _clear_mlx_cache(mx)
                active_bytes = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
            except Exception:
                active_bytes = 0
            _emit(pout, {"unloaded": True, "active_mlx_bytes": active_bytes})
            return 0

        if op == "warmup":
            try:
                t_w0 = time.perf_counter()
                with contextlib.redirect_stdout(sys.stderr):
                    if hasattr(model, "parameters"):
                        mx.eval(model.parameters())
                wall_s = time.perf_counter() - t_w0
                _emit(pout, {"warmed": True, "wall_s": round(wall_s, 4)})
            except Exception as exc:
                _clear_mlx_cache(mx)
                _emit(pout, {"warmed": False, "error": str(exc)})
            continue

        audio_path = req.get("audio_path")
        if not isinstance(audio_path, str) or not audio_path.strip():
            _emit(pout, {"error": "missing audio_path"})
            continue

        try:
            t_req0 = time.perf_counter()
            audio = read_audio_mono_float32(audio_path.strip())
            req_lang = normalize_language_arg(req.get("language"))
            if wired_budget > 0:
                try:
                    mx.set_wired_limit(wired_budget)
                except Exception:
                    pass
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    text = transcribe_fast(
                        model,
                        mx,
                        audio,
                        language=req_lang,
                        transcript_mode=transcript_mode,
                        max_tokens=max_tokens,
                    )
            finally:
                if wired_budget > 0:
                    try:
                        mx.set_wired_limit(0)
                    except Exception:
                        pass
            wall_s = time.perf_counter() - t_req0
            out_lang = None if req_lang == "auto" else req_lang
            _emit(
                pout,
                {
                    "text": text,
                    "language": out_lang,
                    "wall_s": round(wall_s, 4),
                    "timing": {
                        "generate_s": round(wall_s, 4),
                        "first_request": first_request,
                    },
                },
            )
            first_request = 0
        except Exception as exc:
            _clear_mlx_cache(mx)
            _emit(pout, {"error": str(exc)})
            first_request = 0

    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("Usage: cohere_asr_worker.py <profile_config.json>\n")
        return 2
    return serve(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
