"""Run with the installed speech Python; no model or microphone required."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
try:
    import soundfile as sf
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"Optional MLX speech runtime dependency missing: {exc.name}") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Sources/FlowCore/Resources"))
from flow_whisper_runtime import capture_language_scores
from flow_whisper_transcription import recognize, repetition_loop, safe_options, exhausted_without_timestamps, UnreliableTranscription
from whisper_asr_worker import format_hotwords_prompt


class LanguageModel:
    def __init__(self, probabilities, decodes):
        self.probabilities = probabilities
        self.decodes = decodes
        self.calls = []

    def detect_language(self):
        return None, self.probabilities

    def generate(self, audio, **options):
        self.calls.append(options)
        language = options.get("language")
        if language is None:
            _, probabilities = self.detect_language()
            language = max(probabilities, key=probabilities.get)
        text, logprob = self.decodes[language]
        return SimpleNamespace(text=text, language=language,
                               segments=[dict(start=0, end=1, text=text, avg_logprob=logprob)])


class SpokenLanguageTests(unittest.TestCase):
    def recognize_fixture(self, model, options, preferred_languages=None):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "speech.wav")
            sf.write(path, [0.1] * 16000, 16000)
            original_detect = model.detect_language
            with capture_language_scores(model) as scores:
                result = recognize(
                    model,
                    path,
                    options,
                    language_scores=scores,
                    preferred_languages=preferred_languages,
                )
            self.assertEqual(model.detect_language, original_detect)
            return result

    def test_ambiguous_audio_retries_plausible_languages_using_decode_evidence(self):
        model = LanguageModel({"sl": 0.40, "it": 0.29, "en": 0.11, "de": 0.07}, {
            "sl": ("Zaprite vrata ob petih.", -1.06),
            "it": ("Chiudi la porta alle cinque.", -0.52),
            "en": ("Please close the door at five.", -0.22),
        })
        text, language, stats = self.recognize_fixture(model, {"task": "translate", "hotwords": ["Example"]})
        self.assertEqual((text, language), ("Please close the door at five.", "en"))
        self.assertEqual(stats["language_corrections"], 1)
        self.assertEqual([options.get("language") for options in model.calls], [None, "it", "en"])
        self.assertTrue(all(options["task"] == "transcribe" and options["hotwords"] == ["Example"]
                            for options in model.calls))

    def test_a_small_score_gain_does_not_override_the_acoustic_choice(self):
        model = LanguageModel({"it": 0.54, "en": 0.40}, {
            "it": ("Chiudi la porta alle cinque.", -0.50),
            "en": ("Close the door at five.", -0.34),
        })
        _, language, stats = self.recognize_fixture(model, {})
        self.assertEqual(language, "it")
        self.assertEqual(stats["language_retries"], 1)
        self.assertEqual(stats["language_corrections"], 0)

    def test_confident_detection_and_explicit_hints_each_decode_once(self):
        for probabilities, options, language in [
            ({"hr": 0.86, "en": 0.12}, {}, "hr"),
            ({"hr": 0.12, "en": 0.86}, {"language": "hr"}, "hr"),
            ({"hr": 0.51, "en": 0.45}, {}, "hr"),
        ]:
            with self.subTest(probabilities=probabilities, options=options):
                score = -0.30 if probabilities["hr"] == 0.51 else -0.55
                model = LanguageModel(probabilities, {"hr": ("Zatvori vrata u pet sati.", score)})
                _, actual, stats = self.recognize_fixture(model, options)
                self.assertEqual(actual, language)
                self.assertEqual(len(model.calls), 1)
                self.assertEqual(stats["language_retries"], 0)

    def test_ambiguous_latin_audio_skips_low_confidence_non_latin_and_checks_preferred(self):
        model = LanguageModel(
            {"en": 0.32, "he": 0.12, "es": 0.10, "it": 0.04},
            {
                "en": ("Because of me uh looking.", -0.95),
                "he": ("תודה מי", -0.35),
                "es": ("Por eso mi login.", -0.90),
                "it": ("Scusami, torniamo al login.", -0.30),
            },
        )
        text, language, stats = self.recognize_fixture(model, {}, preferred_languages=["it", "en"])
        self.assertEqual((text, language), ("Scusami, torniamo al login.", "it"))
        self.assertEqual(stats["language_corrections"], 1)
        self.assertEqual([options.get("language") for options in model.calls], [None, "es", "it"])

    def test_non_latin_retry_is_still_allowed_for_preferred_or_higher_probability(self):
        model = LanguageModel(
            {"en": 0.32, "he": 0.12},
            {
                "en": ("Uncertain text.", -0.95),
                "he": ("תודה רבה", -0.25),
            },
        )
        text, language, stats = self.recognize_fixture(model, {}, preferred_languages=["he", "en"])
        self.assertEqual((text, language), ("תודה רבה", "he"))
        self.assertEqual(stats["language_corrections"], 1)
        self.assertEqual([options.get("language") for options in model.calls], [None, "he"])

    def test_format_hotwords_prompt_terminates_with_period(self):
        self.assertEqual(format_hotwords_prompt(["PEC", " RID ", "", None]), "PEC, RID.")
        self.assertIsNone(format_hotwords_prompt([]))


class RecognitionTests(unittest.TestCase):
    def test_sustained_loop_is_detected_even_after_good_text(self):
        self.assertTrue(repetition_loop("A useful beginning. " + "Se non lo fai, " * 80))
        self.assertTrue(repetition_loop("merci " * 20))
        self.assertFalse(repetition_loop("No, no, no. La prima opzione e la seconda opzione."))
        self.assertFalse(repetition_loop("We need a plan. " * 3))

    def test_long_audio_cannot_reenable_unsafe_profile_settings(self):
        original = {"return_timestamps": False, "condition_on_previous_text": True,
                    "temperature": 0, "sample_len": 256, "hotwords": ["Example"]}
        short = safe_options(original, 30)
        self.assertEqual(short, dict(original, task="transcribe"))
        long = safe_options(original, 450)
        self.assertTrue(long["return_timestamps"])
        self.assertFalse(long["condition_on_previous_text"])
        self.assertGreaterEqual(long["sample_len"], 400)
        self.assertEqual(original["return_timestamps"], False)
        self.assertNotIn("verbose", short)
        quiet = safe_options({"verbose": False, "hotwords": ["Example"]}, 30)
        self.assertIsNone(quiet["verbose"])
        retry = safe_options(original, 20, retry=True)
        self.assertNotIn("hotwords", retry)

    def test_dense_short_speech_hitting_a_token_cap_requires_recovery(self):
        output = SimpleNamespace(segments=[{"tokens": list(range(255))}])
        self.assertTrue(exhausted_without_timestamps(output, {"return_timestamps": False, "sample_len": 256}, object()))
        self.assertFalse(exhausted_without_timestamps(output, {"return_timestamps": True, "sample_len": 256}, object()))
        output.segments[0]["tokens"] = list(range(20))
        self.assertFalse(exhausted_without_timestamps(output, {"return_timestamps": False, "sample_len": 256}, object()))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "dense.wav")
            sf.write(path, [0.1] * 16000, 16000)
            class Model:
                calls = 0
                def generate(self, audio, **options):
                    self.calls += 1
                    return SimpleNamespace(text="Prefix only" if self.calls == 1 else "The missing ending is recovered.",
                                           segments=[{"tokens": list(range(255))}] if self.calls == 1 else [], language="en")
            text, _, stats = recognize(Model(), path, {"return_timestamps": False, "sample_len": 256})
            self.assertEqual(text, "The missing ending is recovered.")
            self.assertEqual(stats["recovery_pass"], 1)

    def test_retry_covers_every_sample_and_keeps_final_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "fixture.wav")
            sf.write(path, [0.1] * (45 * 16000 + 7), 16000, subtype="FLOAT")
            calls = []
            class Model:
                def generate(self, audio, **options):
                    calls.append((audio, options))
                    text = "broken phrase repeats " * 20 if len(calls) == 1 else ["Opening.", "Middle.", "Final seven samples."][len(calls) - 2]
                    return SimpleNamespace(text=text, language="it")
            text, language, stats = recognize(Model(), path, {"hotwords": ["Example"]})
            self.assertEqual(text, "Opening. Middle. Final seven samples.")
            self.assertEqual(sum(len(call[0]) for call in calls[1:]), 45 * 16000 + 7)
            self.assertEqual([len(call[0]) for call in calls[1:]], [320000, 320000, 80007])
            self.assertTrue(all("hotwords" not in call[1] for call in calls[1:]))
            self.assertEqual(language, "it")
            self.assertEqual(stats["recovery_pass"], 1)

    def test_failed_retry_does_not_return_a_silently_shortened_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "fixture.wav")
            sf.write(path, [0.1] * 16000, 16000, subtype="FLOAT")
            class Model:
                def generate(self, audio, **options):
                    return SimpleNamespace(text="a phrase that loops " * 20, language="en")
            with self.assertRaises(UnreliableTranscription):
                recognize(Model(), path, {})
            self.assertTrue(Path(path).exists())

    def test_healthy_audio_needs_only_one_model_call(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "fixture.wav")
            sf.write(path, [0.1] * 16000, 16000)
            class Model:
                def generate(self, audio, **options):
                    return SimpleNamespace(text="A complete short dictation.", language="en")
            text, _, stats = recognize(Model(), path, {})
            self.assertEqual(text, "A complete short dictation.")
            self.assertEqual(stats["recovery_pass"], 0)


    def test_empty_voiced_recovery_window_is_an_error_not_a_missing_paragraph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "fixture.wav")
            sf.write(path, [0.1] * 16000, 16000, subtype="FLOAT")
            class Model:
                calls = 0
                def generate(self, audio, **options):
                    self.calls += 1
                    return SimpleNamespace(text="a decode loop repeats " * 20 if self.calls == 1 else "", language="en")
            with self.assertRaises(UnreliableTranscription):
                recognize(Model(), path, {})


if __name__ == "__main__":
    unittest.main()
