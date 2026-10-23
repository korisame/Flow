"""Opt-in MLX integration checks; run with the existing Flow speech runtime."""
from pathlib import Path
import sys
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Sources/FlowCore/Resources'))
from flow_whisper_runtime import encoder_reuse


class Model:
    dtype = mx.float32
    is_multilingual = True

    def __init__(self):
        self.calls = 0
        self.encoder = self.encode

    def encode(self, inputs):
        self.calls += 1
        return inputs * 2

    def _detect_language(self, mel, language=None):
        self.detected_input = mel
        return language or 'it'


class EncoderReuseTests(unittest.TestCase):
    def test_equal_values_share_features_but_different_padding_does_not(self):
        model = Model()
        inputs = mx.array([[[1.0], [0.0]]])
        with encoder_reuse(model) as stats:
            first = model.encoder(inputs)
            second = model.encoder(mx.array([[[1.0], [0.0]]]))
            third = model.encoder(mx.array([[[1.0], [-0.5]]]))
            self.assertTrue(bool(mx.array_equal(first, second).item()))
            self.assertFalse(bool(mx.array_equal(first, third).item()))
            self.assertEqual(stats['encoder_hits'], 1)
            self.assertEqual(model.calls, 2)

    def test_request_boundary_and_exception_restore_original_encoder(self):
        model = Model()
        original = model.encoder
        with self.assertRaises(RuntimeError):
            with encoder_reuse(model):
                model.encoder(mx.ones((1, 2, 1)))
                raise RuntimeError('fixture failure')
        self.assertEqual(model.encoder, original)
        with encoder_reuse(model) as stats:
            model.encoder(mx.ones((1, 2, 1)))
            self.assertEqual(stats['encoder_hits'], 0)
        self.assertEqual(model.calls, 2)

    def test_short_window_normalization_is_explicit_and_keeps_decode_padding(self):
        mel = mx.concatenate([mx.ones((5, 2)), mx.full((3000, 2), -0.5)], axis=0)
        model = Model()
        with encoder_reuse(model):
            model._detect_language(mel)
            self.assertTrue(bool(mx.array_equal(model.detected_input, mel).item()))
        with encoder_reuse(model, shared_language_window=True):
            self.assertEqual(model._detect_language(mel), 'it')
            self.assertEqual(model.detected_input.shape, (3000, 2))
            self.assertEqual(model.detected_input[5, 0].item(), 0)
        with encoder_reuse(model, shared_language_window=True):
            self.assertEqual(model._detect_language(mel, language='en'), 'en')
            self.assertTrue(bool(mx.array_equal(model.detected_input, mel).item()))

    def test_disabled_adapter_leaves_model_untouched(self):
        model = Model()
        original = model.encoder
        with encoder_reuse(model, enabled=False):
            self.assertEqual(model.encoder, original)


if __name__ == '__main__':
    unittest.main()
