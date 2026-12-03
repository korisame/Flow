"""Flow's on-demand, offline Whisper ASR protocol. No text-generation model."""
import contextlib
import gc
import json
import os
import pathlib
import sys
import threading
import time
import traceback

from flow_whisper_transcription import recognize, UnreliableTranscription

sys.dont_write_bytecode = True

import psutil

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def watch_resources():
    expected = int(os.environ.get("FLOW_SPEECH_PARENT_PID", os.getppid()))
    if os.getppid() != expected:
        os._exit(0)
    try:
        parent = psutil.Process(expected)
        created = parent.create_time()
    except psutil.Error:
        os._exit(0)
    swap = psutil.swap_memory().used
    low = 0
    while True:
        time.sleep(1)
        try:
            if not parent.is_running() or parent.create_time() != created:
                os._exit(0)
            low = low + 1 if psutil.virtual_memory().available < 1024**3 else 0
            if low >= 3 or psutil.swap_memory().used - swap > 3 * 1024**3:
                print("Flow speech resource limit reached; releasing worker", file=sys.stderr, flush=True)
                os._exit(73)
        except psutil.Error:
            os._exit(0)


def format_hotwords_prompt(hotwords):
    """Join non-empty hotwords with a trailing period so Whisper keeps punctuation."""
    if not hotwords:
        return None
    terms = [str(term).strip() for term in hotwords if term is not None and str(term).strip()]
    if not terms:
        return None
    return ", ".join(terms) + "."


def main():
    config = json.loads(pathlib.Path(sys.argv[1]).read_text())
    threading.Thread(target=watch_resources, daemon=True, name="Flow speech resource guard").start()
    try:
        start = time.perf_counter()
        if psutil.virtual_memory().available < 1024**3:
            raise RuntimeError("Available memory below 1 GiB")
        if not pathlib.Path(config["model_path"]).is_dir():
            raise ValueError("Local ASR weights missing")
        with contextlib.redirect_stdout(sys.stderr):
            import mlx.core as mx
            from mlx_audio.stt.utils import load_model
            from flow_whisper_runtime import (
                capture_language_scores, cross_attention_reuse, encoder_reuse, fused_attention,
                prepare_dense_encoder, supported_runtime, tokenizer_only_loader,
            )
            imports_complete = time.perf_counter()
            mx.random.seed(20261021)
            mx.set_cache_limit(128 * 1024**2)
            mx.set_wired_limit(2 * 1024**3)
            compatible = supported_runtime()
            fast_start = compatible and config.get("flow_tokenizer_only", False)
            with tokenizer_only_loader(fast_start):
                model = load_model(config["model_path"], strict=True)
            mx.synchronize()
            loaded = time.perf_counter()
            dense_layers = prepare_dense_encoder(model, compatible and config.get("flow_dense_encoder", False))
            gc.collect()
            mx.clear_cache()
            mx.synchronize()
        startup = {"imports_s": imports_complete - start,
                   "materialize_s": loaded - imports_complete,
                   "prepare_s": time.perf_counter() - loaded,
                   "dense_encoder_layers": dense_layers,
                   "active_mlx_bytes": mx.get_active_memory(),
                   "peak_mlx_bytes": mx.get_peak_memory(),
                   "load_s": time.perf_counter() - start}
        print(json.dumps(dict(ready=True, load_s=startup["load_s"], timing=startup)), flush=True)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(dict(ready=False, error="Flow speech model could not load")), flush=True)
        return 1

    request_count = 0
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("operation") == "unload":
                mx.synchronize()
                model = None
                gc.collect()
                mx.clear_cache()
                mx.synchronize()
                print(json.dumps(dict(unloaded=True, active_mlx_bytes=mx.get_active_memory())), flush=True)
                continue
            if model is None:
                raise RuntimeError("Model unloaded")
            start = time.perf_counter()
            options = dict(config.get("generate_options", {}))
            if "hotwords" in request:
                if not options.get("initial_prompt"):
                    prompt = format_hotwords_prompt(request["hotwords"])
                    if prompt:
                        options["initial_prompt"] = prompt
                else:
                    options["hotwords"] = request["hotwords"]
            if request.get("language"):
                options["language"] = request["language"]
            with contextlib.redirect_stdout(sys.stderr):
                # Alignment and streaming consume raw attention weights, which
                # SDPA intentionally does not materialize. Preserve their path.
                needs_scores = any(options.get(key) for key in ("word_timestamps", "stream", "generation_stream"))
                attention_mode = config.get("flow_fast_attention", "off") if compatible and not needs_scores else "off"
                with (
                    fused_attention(model, attention_mode),
                    cross_attention_reuse(model, compatible and config.get("flow_cross_attention_reuse", False)) as cross_stats,
                    encoder_reuse(model, enabled=compatible and config.get("flow_encoder_reuse", False),
                                  shared_language_window=config.get("flow_shared_language_window", False)) as stats,
                    capture_language_scores(model) as language_scores,
                ):
                    text, language, recovery = recognize(
                        model,
                        request["audio_path"],
                        options,
                        mx.synchronize,
                        language_scores=language_scores,
                        preferred_languages=request.get("preferred_languages"),
                    )
                generated = time.perf_counter()
                gc.collect()
                mx.clear_cache()
            stats.update(cross_stats)
            stats.update(recovery)
            stats.update(generate_s=generated - start,
                         release_s=time.perf_counter() - generated,
                         first_request=int(request_count == 0),
                         fused_encoder=int(attention_mode in ("encoder", "all")),
                         fused_decoder=int(attention_mode in ("decoder", "all")))
            request_count += 1
            print(json.dumps(dict(text=text, language=language, wall_s=time.perf_counter() - start, timing=stats), ensure_ascii=False), flush=True)
        except UnreliableTranscription:
            print(json.dumps(dict(error="La trascrizione contiene ripetizioni anomale o parti non riconosciute anche dopo il recupero."), ensure_ascii=False), flush=True)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps(dict(error="Flow speech transcription failed")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
