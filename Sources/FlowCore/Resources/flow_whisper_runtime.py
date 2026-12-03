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
def capture_language_scores(model):
    """Observe Whisper's acoustic probabilities during its normal decode."""
    scores = {}
    original = getattr(model, "detect_language", None)
    if original is None:
        yield scores
        return

    def detect(*args, **kwargs):
        tokens, probabilities = original(*args, **kwargs)
        if isinstance(probabilities, dict):
            scores.clear()
            scores.update(probabilities)
        return tokens, probabilities

    model.detect_language = detect
    try:
        yield scores
    finally:
        model.detect_language = original


@contextlib.contextmanager
def cross_attention_reuse(model, enabled=False):
    """Share only audio-derived K/V across independent decode prompts.

    Self-attention always starts empty. Audio must be the same object or
    bit-identical in shape, dtype and values. Retain one window per request.
    """
    stats = {"cross_cache_hits": 0}
    if not enabled:
        yield stats
        return
    import mlx.core as mx

    original = model.decoder
    cached = []

    def decode(tokens, audio_features, kv_cache=None):
        if kv_cache is None:
            if cached:
                previous, cross_kv = cached[0]
                identical = audio_features is previous or (
                    audio_features.shape == previous.shape and audio_features.dtype == previous.dtype
                    and bool(mx.array_equal(audio_features, previous).item()))
                if identical:
                    empty = mx.zeros((tokens.shape[0], 0, audio_features.shape[-1]), dtype=audio_features.dtype)
                    kv_cache = [((empty, empty), pair) for pair in cross_kv]
                    stats["cross_cache_hits"] += 1
            result = original(tokens, audio_features, kv_cache=kv_cache)
            cached[:] = [(audio_features, [pair[1] for pair in result[1]])]
            return result
        return original(tokens, audio_features, kv_cache=kv_cache)

    model.decoder = decode
    try:
        yield stats
    finally:
        model.decoder = original
        cached.clear()


def prepare_dense_encoder(model, enabled=False):
    """Expand existing affine quantized values during on-key-down loading.

    No model files or quantization values change. Dense GEMM has different
    rounding from quantized GEMM, so exact transcript regression is required.
    Expanded arrays belong only to the worker and leave with idle unload.
    """
    if not enabled:
        return 0
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    replacements = []
    for name, layer in model.encoder.named_modules():
        if not isinstance(layer, nn.QuantizedLinear):
            continue
        if layer.mode != "affine":
            raise ValueError("Dense encoder requires affine quantized weights")
        weight = mx.dequantize(layer.weight, layer.scales, layer.biases,
                               group_size=layer.group_size, bits=layer.bits,
                               mode=layer.mode)
        mx.eval(weight)
        dense = nn.Linear(weight.shape[1], weight.shape[0], bias="bias" in layer)
        dense.weight = weight
        if "bias" in layer:
            dense.bias = layer.bias
        replacements.append((name, dense))
    model.encoder.update_modules(tree_unflatten(replacements))
    return len(replacements)


def fused_qkv_attention(attention, q, k, v, mask=None):
    """Same pre-scaling and additive mask as pinned Whisper, using MLX SDPA.

    SDPA accumulates softmax in float32. It does not return attention scores;
    callers needing alignment/streaming scores must use the original method.
    Floating-point operation ordering differs, so transcript parity is a gate.
    """
    import mlx.core as mx

    batch, context, state = q.shape
    scale = (state // attention.n_head) ** -0.25
    q = q.reshape(batch, context, attention.n_head, -1).transpose(0, 2, 1, 3) * scale
    k = k.reshape(k.shape[0], -1, attention.n_head, state // attention.n_head).transpose(0, 2, 1, 3) * scale
    v = v.reshape(v.shape[0], -1, attention.n_head, state // attention.n_head).transpose(0, 2, 1, 3)
    # Keep the upstream mask slicing, including single-token cached decoding.
    additive_mask = mask[:context, :context] if mask is not None else None
    output = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=additive_mask)
    return output.transpose(0, 2, 1, 3).reshape(batch, context, state), None


@contextlib.contextmanager
def fused_attention(model, mode="off"):
    """Request-local, reversible override, never a dependency-file patch."""
    if mode not in ("encoder", "decoder", "all"):
        yield
        return
    replaced = []
    try:
        modules = []
        if mode in ("encoder", "all"):
            encoder = model.encoder
            modules.extend(block.attn for block in encoder.blocks)
        if mode in ("decoder", "all"):
            decoder = model.decoder
            for block in decoder.blocks:
                modules.append(block.attn)
                if block.cross_attn is not None:
                    modules.append(block.cross_attn)
        for attention in modules:
            replaced.append((attention, attention.qkv_attention))
            attention.qkv_attention = types.MethodType(fused_qkv_attention, attention)
        yield
    finally:
        for attention, original in reversed(replaced):
            attention.qkv_attention = original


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
        tokenizer = WhisperTokenizer.from_pretrained(
            str(model_path), local_files_only=True, clean_up_tokenization_spaces=False
        )
        tokenizer.clean_up_tokenization_spaces = False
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
            if inputs is previous:
                stats["encoder_hits"] += 1
                return features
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
