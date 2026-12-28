import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

RESOURCES_DIR = Path(__file__).resolve().parents[2] / "Sources" / "FlowCore" / "Resources"
if str(RESOURCES_DIR) not in sys.path:
    sys.path.insert(0, str(RESOURCES_DIR))

import cohere_asr_worker


def _write_pcm16_wav(path: Path, nframes: int = 1600, sr: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * nframes, *([0] * nframes)))


class _FakeResult:
    def __init__(self, text: str, language: str = "auto"):
        self.text = text
        self.language = language


class _FakeArray:
    def __init__(self, nframes: int = 1600):
        self.ndim = 1
        self.size = nframes
        self.shape = (nframes,)


class CohereWorkerProtocolTests(unittest.TestCase):
    def test_normalize_language_arg(self):
        self.assertEqual(cohere_asr_worker.normalize_language_arg(None), "auto")
        self.assertEqual(cohere_asr_worker.normalize_language_arg("it-IT"), "it")
        self.assertEqual(cohere_asr_worker.normalize_language_arg("EN_us"), "en")
        self.assertEqual(cohere_asr_worker.normalize_language_arg("ru"), "auto")

    def test_serve_ready_transcribe_error_and_unload(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "model"
            model_dir.mkdir()
            wav_path = tmp_dir / "sample.wav"
            _write_pcm16_wav(wav_path)

            profile_path = tmp_dir / "engine.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "model_path": str(model_dir),
                        "transcript_mode": "clean",
                        "max_tokens": 512,
                    }
                ),
                encoding="utf-8",
            )

            calls = []

            class FakeModel:
                def parameters(self):
                    return []

                def generate(self, audio, **kwargs):
                    calls.append(kwargs)
                    if kwargs.get("language") == "fr":
                        raise RuntimeError("boom_fr")
                    return _FakeResult("Test Cohere ok.", language=kwargs.get("language", "auto"))

            clear_calls = []
            cache_limits = []
            wired_calls = []
            fake_mx = types.SimpleNamespace(
                eval=lambda *_args, **_kwargs: None,
                set_cache_limit=lambda limit: cache_limits.append(limit),
                set_wired_limit=lambda limit: wired_calls.append(limit),
                device_info=lambda: {"max_recommended_working_set_size": 12_000_000_000},
                clear_cache=lambda: clear_calls.append(1),
                get_active_memory=lambda: 1234,
            )
            fake_mlx = types.ModuleType("mlx")
            fake_mlx.core = fake_mx

            fake_utils = types.ModuleType("mlx_audio.stt.utils")
            fake_utils.load_model = lambda path: FakeModel()
            fake_stt = types.ModuleType("mlx_audio.stt")
            fake_stt.utils = fake_utils
            fake_ma = types.ModuleType("mlx_audio")
            fake_ma.stt = fake_stt

            patched_modules = {
                "mlx": fake_mlx,
                "mlx.core": fake_mx,
                "mlx_audio": fake_ma,
                "mlx_audio.stt": fake_stt,
                "mlx_audio.stt.utils": fake_utils,
            }
            try:
                import numpy  # noqa: F401
                import soundfile  # noqa: F401
            except ModuleNotFoundError:
                fake_sf = types.ModuleType("soundfile")
                fake_sf.read = lambda _p, dtype="float32": (_FakeArray(), 16000)
                fake_np = types.ModuleType("numpy")
                patched_modules["soundfile"] = fake_sf
                patched_modules["numpy"] = fake_np

            pin = io.StringIO(
                "\n".join(
                    [
                        json.dumps({"operation": "warmup"}),
                        json.dumps({"audio_path": str(wav_path), "hotwords": ["IGNORED"]}),
                        json.dumps({"audio_path": str(wav_path), "language": "fr"}),
                        json.dumps({"audio_path": str(wav_path), "language": "it-IT"}),
                        json.dumps({"operation": "unload"}),
                    ]
                )
                + "\n"
            )
            pout = io.StringIO()

            with mock.patch.dict(sys.modules, patched_modules):
                rc = cohere_asr_worker.serve(str(profile_path), proto_in=pin, proto_out=pout)

            self.assertEqual(rc, 0)
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(cache_limits, [64 * 1024 * 1024])
            self.assertEqual(wired_calls, [2_400_000_000, 0, 2_400_000_000, 0, 2_400_000_000, 0])
            lines = [json.loads(line) for line in pout.getvalue().strip().splitlines()]
            self.assertTrue(lines[0]["ready"])
            self.assertTrue(lines[1]["warmed"])
            self.assertEqual(lines[2]["text"], "Test Cohere ok.")
            self.assertIsNone(lines[2]["language"])
            self.assertEqual(lines[2]["timing"]["first_request"], 1)
            self.assertEqual(lines[3]["error"], "boom_fr")
            self.assertEqual(lines[4]["language"], "it")
            self.assertEqual(lines[4]["timing"]["first_request"], 0)
            self.assertTrue(lines[5]["unloaded"])
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0]["transcript_mode"], "clean")
            self.assertNotIn("hotwords", calls[0])
            self.assertEqual(len(clear_calls), 2)


if __name__ == "__main__":
    unittest.main()
