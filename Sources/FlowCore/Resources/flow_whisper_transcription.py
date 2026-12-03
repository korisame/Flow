"""Language and long-form safeguards for Flow's Whisper transcription."""
import math
import re


class UnreliableTranscription(RuntimeError):
    pass


_NON_LATIN_LANGUAGES = frozenset({
    "ar", "be", "bg", "bn", "bo", "el", "fa", "gu", "he", "hi", "hy", "ja",
    "ka", "kk", "km", "kn", "ko", "lo", "mk", "ml", "mn", "mr", "my", "ne",
    "pa", "ps", "ru", "sd", "si", "sr", "ta", "te", "tg", "th", "uk", "ur",
    "yi", "zh",
})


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
    result = dict(options, task="transcribe")
    if result.get("verbose") is False:
        # mlx_audio uses `disable=verbose is not False` on tqdm, so False prints bars to stderr.
        result["verbose"] = None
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


def mean_logprob(result):
    """Whisper reports one decode score per window, copied to its segments."""
    weighted_score = duration = 0.0
    for segment in getattr(result, "segments", ()) or ():
        if segment["text"].strip():
            seconds = segment["end"] - segment["start"]
            weighted_score += seconds * segment["avg_logprob"]
            duration += seconds
    return weighted_score / duration if duration else -math.inf


def transcribe_with_language_check(model, audio, options, language_scores, synchronize, stats,
                                 preferred_languages=None):
    language_scores.clear()
    original = model.generate(audio, **options)
    synchronize()
    if not language_scores or options.get("language"):
        return original

    # Whisper can produce fluent foreign text in transcribe mode after a bad
    # language guess. Compare up to three plausible source languages when both
    # the acoustic choice and the resulting transcript have weak evidence.
    probabilities = language_scores.copy()
    original_probability = probabilities.get(original.language, 0)
    original_score = mean_logprob(original)
    if not original_probability or original_probability >= 0.8 or original_score >= -0.45:
        return original
    preferred = [str(code).strip().lower() for code in (preferred_languages or ()) if str(code).strip()]
    candidates = sorted(probabilities, key=probabilities.get, reverse=True)
    raw_alternatives = [code for code in candidates if code != original.language and probabilities[code] >= 0.08]
    if original.language not in _NON_LATIN_LANGUAGES:
        raw_alternatives = [
            code for code in raw_alternatives
            if code not in _NON_LATIN_LANGUAGES or code in preferred or probabilities[code] >= 0.25
        ]
    alternatives = raw_alternatives[:2]
    for code in preferred:
        if code != original.language and code not in alternatives and probabilities.get(code, 0) >= 0.02:
            alternatives.append(code)
            if len(alternatives) >= 3:
                break
    best = original
    best_score = original_score + 0.1 * math.log(original_probability)
    for language in alternatives:
        stats["language_retries"] += 1
        result = model.generate(audio, **dict(options, language=language))
        synchronize()
        decode_score = mean_logprob(result)
        score = decode_score + 0.1 * math.log(probabilities[language])
        if (score > best_score and decode_score >= original_score + 0.2
                and result.text.strip() and not repetition_loop(result.text)
                and not exhausted_without_timestamps(result, options, model)):
            best, best_score = result, score
    stats["language_corrections"] += int(best.language != original.language)
    return best


def recognize(model, path, options, synchronize=lambda: None, *, language_scores=None,
              preferred_languages=None):
    """Decode in the spoken language and recover incomplete or looping audio."""
    import soundfile as sf

    info = sf.info(path)
    duration = info.frames / info.samplerate
    stats = {"audio_s": duration, "recovery_pass": 0, "language_retries": 0, "language_corrections": 0}
    if language_scores is None:
        language_scores = {}
    primary_options = safe_options(options, duration)
    primary = transcribe_with_language_check(
        model, path, primary_options, language_scores, synchronize, stats,
        preferred_languages=preferred_languages,
    )
    if not repetition_loop(primary.text) and not exhausted_without_timestamps(primary, primary_options, model):
        return primary.text, primary.language, stats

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
    stats["recovery_pass"] = 1
    return text, language, stats
