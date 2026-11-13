"""Long-form safeguards, independent of MLX model internals."""
import re


class UnreliableTranscription(RuntimeError):
    pass


def repetition_loop(text):
    """Reject sustained decode loops, not ordinary repeated words or stutters."""
    words = re.findall(r"\w+", text.casefold())
    for width in range(1, min(13, len(words) // 6 + 1)):
        repeats = 16 if width == 1 else 6
        for start in range(len(words) - width * repeats + 1):
            phrase = words[start:start + width]
            if all(words[start + offset * width:start + (offset + 1) * width] == phrase
                   for offset in range(1, repeats)):
                return True
    return False


def safe_options(options, duration, retry=False):
    result = dict(options)
    # A no-timestamp decode advances a full 30 seconds even if its token budget
    # ended early. Previous output can then propagate a loop over the rest of
    # the recording. Keep the qualified short-dictation path unchanged.
    if duration > 30 or retry:
        result.update(return_timestamps=True, condition_on_previous_text=False,
                      temperature=(0.0, 0.2, 0.4, 0.6))
        result["sample_len"] = max(400, int(result.get("sample_len") or 0))
    if retry:
        for key in ("hotwords", "initial_prompt", "prompt", "prefix"):
            result.pop(key, None)
    return result


def exhausted_without_timestamps(result, options, model):
    """Dense short speech can hit the same cap within a single 30-s window."""
    if options.get("return_timestamps", True):
        return False
    context = getattr(getattr(model, "dims", None), "n_text_ctx", 448)
    # Leave a small margin for a full dictionary prompt in the decoder context.
    budget = min(int(options.get("sample_len") or context // 2) - 1, context // 2 - 8)
    return any(len(segment.get("tokens", [])) >= budget for segment in (getattr(result, "segments", None) or []))


def recognize(model, path, options, synchronize=lambda: None):
    """One normal pass, then independent short windows only on a decode loop.

    A failed retry raises rather than deleting the repeated tail and claiming a
    complete transcript. The caller owns durable audio recovery.
    """
    import soundfile as sf

    info = sf.info(path)
    duration = info.frames / info.samplerate
    primary_options = safe_options(options, duration)
    primary = model.generate(path, **primary_options)
    synchronize()
    if not repetition_loop(primary.text) and not exhausted_without_timestamps(primary, primary_options, model):
        return primary.text, primary.language, {"audio_s": duration, "recovery_pass": 0}

    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise UnreliableTranscription("Unsupported recovery audio format")
    texts = []
    language = options.get("language") or primary.language
    del primary
    for start in range(0, len(audio), rate * 20):
        clip = audio[start:start + rate * 20]
        retry_options = safe_options(options, len(clip) / rate, retry=True)
        if language:
            retry_options["language"] = language
        recovered = model.generate(clip, **retry_options)
        synchronize()
        if repetition_loop(recovered.text):
            raise UnreliableTranscription("Repeated speech recognition loop; original audio retained")
        # Never report a successful recovery that silently lost an entire
        # voiced window. Three 30-ms windows match the app's speech gate.
        if not recovered.text.strip():
            voiced = sum(float((clip[i:i + 480] ** 2).mean()) >= 0.018 ** 2
                         for i in range(0, len(clip), 480))
            if voiced >= 3:
                raise UnreliableTranscription("Voiced audio was not transcribed; original audio retained")
        texts.append(recovered.text.strip())
    text = " ".join(part for part in texts if part)
    if not text or repetition_loop(text):
        raise UnreliableTranscription("Speech recognition recovery failed; original audio retained")
    return text, language, {"audio_s": duration, "recovery_pass": 1}
