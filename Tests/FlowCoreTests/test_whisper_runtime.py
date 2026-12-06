"""Opt-in MLX integration checks; run with the existing Flow speech runtime."""
from pathlib import Path
import sys
import unittest

try:
    import mlx.core as mx
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"Optional MLX speech runtime dependency missing: {exc.name}") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Sources/FlowCore/Resources'))
from flow_whisper_runtime import encoder_reuse, cross_attention_reuse, fused_attention, fused_qkv_attention, prepare_dense_encoder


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
    def setUp(self):
        try:
            import mlx_audio.stt.models.whisper.audio  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional mlx_audio dependency missing: {exc.name}")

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


class FusedAttentionTests(unittest.TestCase):
    def test_matches_original_scaling_and_masks(self):
        try:
            from mlx_audio.stt.models.whisper.whisper import MultiHeadAttention
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional mlx_audio dependency missing: {exc.name}")

        attention = MultiHeadAttention(32, 4)
        mx.random.seed(32)
        for query_count, key_count, masked in [(5, 5, False), (5, 5, True), (1, 9, True), (3, 9, False)]:
            q = mx.random.normal((1, query_count, 32)).astype(mx.float16)
            k = mx.random.normal((1, key_count, 32)).astype(mx.float16)
            v = mx.random.normal((1, key_count, 32)).astype(mx.float16)
            mask = mx.triu(mx.full((10, 10), -float('inf'), dtype=mx.float16), k=1) if masked else None
            expected, scores = attention.qkv_attention(q, k, v, mask)
            actual, omitted_scores = fused_qkv_attention(attention, q, k, v, mask)
            self.assertTrue(bool(mx.allclose(expected, actual, atol=0.005, rtol=0.005).item()))
            self.assertIsNotNone(scores)
            self.assertIsNone(omitted_scores)

    def test_override_restores_encoder_and_decoder_after_failure(self):
        from types import SimpleNamespace
        try:
            from mlx_audio.stt.models.whisper.whisper import MultiHeadAttention
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional mlx_audio dependency missing: {exc.name}")

        encoder = MultiHeadAttention(32, 4)
        decoder = MultiHeadAttention(32, 4)
        cross = MultiHeadAttention(32, 4)
        model = SimpleNamespace(encoder=SimpleNamespace(blocks=[SimpleNamespace(attn=encoder)]),
                                decoder=SimpleNamespace(blocks=[SimpleNamespace(attn=decoder, cross_attn=cross)]))
        originals = [attention.qkv_attention for attention in (encoder, decoder, cross)]
        with self.assertRaises(RuntimeError):
            with fused_attention(model, 'encoder'):
                self.assertNotEqual(encoder.qkv_attention, originals[0])
                self.assertEqual(decoder.qkv_attention, originals[1])
                raise RuntimeError('fixture failure')
        self.assertEqual([attention.qkv_attention for attention in (encoder, decoder, cross)], originals)
        with fused_attention(model, 'all'):
            for attention, original in zip((encoder, decoder, cross), originals):
                self.assertNotEqual(attention.qkv_attention, original)
        self.assertEqual([attention.qkv_attention for attention in (encoder, decoder, cross)], originals)

    def test_disabled_or_unknown_mode_does_not_require_model_internals(self):
        for mode in ('off', 'unknown'):
            with fused_attention(object(), mode):
                pass


class PreparedRuntimeTests(unittest.TestCase):
    def test_dense_encoder_preserves_quantized_values_and_bias(self):
        import mlx.nn as nn
        from types import SimpleNamespace

        encoder = nn.Sequential(nn.Linear(64, 32, bias=True), nn.Linear(32, 64, bias=False))
        nn.quantize(encoder, group_size=32, bits=6)
        original = encoder.layers[0]
        expected = mx.dequantize(original.weight, original.scales, original.biases,
                                 group_size=32, bits=6)
        bias = original.bias
        model = SimpleNamespace(encoder=encoder)
        self.assertEqual(prepare_dense_encoder(model), 0)
        self.assertEqual(prepare_dense_encoder(model, True), 2)
        self.assertTrue(bool(mx.array_equal(encoder.layers[0].weight, expected).item()))
        self.assertTrue(bool(mx.array_equal(encoder.layers[0].bias, bias).item()))
        self.assertNotIn('bias', encoder.layers[1])



class CrossAttentionReuseTests(unittest.TestCase):
    def test_real_decoder_reuses_only_audio_projection_and_matches_all_logits(self):
        from types import SimpleNamespace
        try:
            from mlx_audio.stt.models.whisper.whisper import TextDecoder
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional mlx_audio dependency missing: {exc.name}")

        decoder = TextDecoder(512, 32, 32, 4, 2)
        decoder.set_dtype(mx.float16)
        mx.eval(decoder.parameters())
        model = SimpleNamespace(decoder=decoder)
        audio = mx.random.normal((1, 8, 32)).astype(mx.float16)
        tokens = mx.array([[1, 2, 3, 4]])
        expected = decoder(tokens, audio)
        with cross_attention_reuse(model, True) as stats:
            model.decoder(mx.array([[1]]), audio)
            actual = model.decoder(tokens, audio)
            self.assertEqual(stats['cross_cache_hits'], 1)
            self.assertTrue(bool(mx.array_equal(actual[0], expected[0]).item()))
            # A separate prompt must start self-attention from position zero.
            actual = model.decoder(tokens, mx.array(audio))
            self.assertEqual(stats['cross_cache_hits'], 2)
            self.assertEqual(actual[1][0][0][0].shape[1], 4)
            self.assertTrue(bool(mx.array_equal(actual[0], expected[0]).item()))
            model.decoder(tokens, audio + 0.5)
            self.assertEqual(stats['cross_cache_hits'], 2)
        self.assertIs(model.decoder, decoder)
        with cross_attention_reuse(model, True) as stats:
            model.decoder(tokens, audio)
            self.assertEqual(stats['cross_cache_hits'], 0)

    def test_exception_restores_decoder_and_disabled_mode_needs_no_model(self):
        from types import SimpleNamespace

        original = object()
        model = SimpleNamespace(decoder=original)
        with self.assertRaises(RuntimeError):
            with cross_attention_reuse(model, True):
                raise RuntimeError('fixture failure')
        self.assertIs(model.decoder, original)
        with cross_attention_reuse(object()) as stats:
            self.assertEqual(stats['cross_cache_hits'], 0)


if __name__ == '__main__':
    unittest.main()
