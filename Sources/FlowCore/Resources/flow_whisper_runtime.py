"""Flow-owned, reversible adapters for the pinned MLX Audio Whisper runtime.

No weights, language hints, prompts or decode settings are changed. Encoder
reuse is allowed only for equal tensors, including their padding. Short clips
have different detection/decode padding and must not reuse one for the other.
"""
import contextlib
import importlib.metadata
import json
import time
import types
from pathlib import Path

SUPPORTED = {"mlx-audio": "0.6.1", "mlx": "0.32.4", "transformers": "5.20.2"}


def supported_runtime():
    try:
        return all(importlib.metadata.version(name) == version for name, version in SUPPORTED.items())
    except importlib.metadata.PackageNotFoundError:
        return False


@contextlib.contextmanager
def tokenizer_only_loader(enabled):
    """The audio frontend uses MLX directly; WhisperProcessor's feature
    extractor is unused. Load the very same local HF tokenizer without it.
    Only replace the hook while loading this one serially owned model.
    """
    if not enabled:
        yield
        return
    from mlx_audio.stt.models.whisper.whisper import Model
    from transformers import WhisperTokenizer

    original = Model.__dict__["post_load_hook"]

    def post_load(model, model_path):
        tokenizer = WhisperTokenizer.from_pretrained(str(model_path), local_files_only=True)
        model._processor = types.SimpleNamespace(tokenizer=tokenizer)
        config_path = Path(model_path) / "generation_config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text())
            if "alignment_heads" in config:
                model.set_alignment_heads(config["alignment_heads"])
        return model

    Model.post_load_hook = staticmethod(post_load)
    try:
        yield
    finally:
        Model.post_load_hook = original


@contextlib.contextmanager
def encoder_reuse(model, enabled=True, shared_language_window=False):
    """Bounded request-local cache; never reuse across recordings."""
    stats = {"encoder_calls": 0, "encoder_hits": 0, "encoder_s": 0.0}
    if not enabled:
        yield stats
        return
    import mlx.core as mx
    from mlx_audio.stt.models.whisper.audio import N_FRAMES, pad_or_trim

    original = model.encoder
    original_detect = model._detect_language
    cached = []

    def remember(inputs, features):
        # At most two first-window feature tensors per request.
        cached.append((inputs, features))
        if len(cached) > 2:
            cached.pop(0)

    def encode(inputs):
        for previous, features in cached:
            if inputs.shape == previous.shape and inputs.dtype == previous.dtype:
                if bool(mx.array_equal(inputs, previous).item()):
                    stats["encoder_hits"] += 1
                    return features
        started = time.perf_counter()
        features = original(inputs)
        mx.eval(features)
        stats["encoder_s"] += time.perf_counter() - started
        stats["encoder_calls"] += 1
        remember(inputs, features)
        return features

    def detect(mel, language=None):
        if shared_language_window and language is None and model.is_multilingual:
            # Use the exact padded window that the first decoding pass consumes.
            # This preserves decoding input but changes short-clip language-ID
            # padding. It is a separately qualified option, never implicit.
            content_frames = mel.shape[-2] - N_FRAMES
            if 0 < content_frames < N_FRAMES:
                mel = pad_or_trim(mel[:content_frames], N_FRAMES, axis=-2).astype(model.dtype)
        return original_detect(mel, language=language)

    model.encoder = encode
    model._detect_language = detect
    try:
        yield stats
    finally:
        model.encoder = original
        model._detect_language = original_detect
        cached.clear()
