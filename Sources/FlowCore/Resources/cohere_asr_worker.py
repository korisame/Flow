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


def serve(config_path: str, proto_in: Any = None, proto_out: Any = None) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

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

        if req.get("operation") == "unload":
            model = None
            gc.collect()
            try:
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                active_bytes = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
            except Exception:
                active_bytes = 0
            _emit(pout, {"unloaded": True, "active_mlx_bytes": active_bytes})
            return 0

        audio_path = req.get("audio_path")
        if not isinstance(audio_path, str) or not audio_path.strip():
            _emit(pout, {"error": "missing audio_path"})
            continue

        try:
            t_req0 = time.perf_counter()
            audio = read_audio_mono_float32(audio_path.strip())
            req_lang = normalize_language_arg(req.get("language"))
            with contextlib.redirect_stdout(sys.stderr):
                res = model.generate(
                    audio,
                    language=req_lang,
                    transcript_mode=transcript_mode,
                    max_tokens=max_tokens,
                    verbose=False,
                )
                mx.eval([])
            wall_s = time.perf_counter() - t_req0
            text = (getattr(res, "text", None) or "").strip()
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
