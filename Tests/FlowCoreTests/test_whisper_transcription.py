"""Run with the installed speech Python; no model or microphone required."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Sources/FlowCore/Resources"))
from flow_whisper_transcription import recognize, repetition_loop, safe_options, exhausted_without_timestamps, UnreliableTranscription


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
        self.assertEqual(short, original)
        long = safe_options(original, 450)
        self.assertTrue(long["return_timestamps"])
        self.assertFalse(long["condition_on_previous_text"])
        self.assertGreaterEqual(long["sample_len"], 400)
        self.assertEqual(original["return_timestamps"], False)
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
