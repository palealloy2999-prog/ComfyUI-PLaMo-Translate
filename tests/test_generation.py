import types
import unittest
from unittest.mock import patch
import os
from pathlib import Path
import subprocess
import sys

import torch
from transformers.cache_utils import DynamicCache
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from test_translation import loader, spec

engine = __import__(spec.name + ".plamo.safetensors.generation", fromlist=["DecodeState"])
integration = __import__(spec.name + ".plamo.safetensors.inference_ops", fromlist=["attention_type"])


class GenerationTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "cudaMallocAsync requires CUDA")
    def test_async_allocator_has_no_capture_lifetime_warning(self):
        env = os.environ.copy()
        env["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        result = subprocess.run([sys.executable, "-m", "unittest", "test_generation.GenerationTests.test_cuda_graph_matches_eager_and_stops_at_eos", "-q"],
                                cwd=Path(__file__).parent, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("uncaptured free", result.stderr)
        self.assertNotIn("freeAsync() was called", result.stderr)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph requires CUDA")
    def test_cuda_graph_matches_eager_and_stops_at_eos(self):
        model_type = get_class_from_dynamic_module("modeling_plamo.Plamo3ForCausalLM", str(loader.SUPPORT), local_files_only=True)
        config = model_type.config_class(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=32,
                                         window_size=8, sliding_window_pattern=2, rope_scaling_factor=1,
                                         initial_context_length=None, pad_token_id=3, tie_word_embeddings=False)
        model = model_type(config).eval().to(device="cuda", dtype=torch.bfloat16)
        native_type = integration.attention_type(type(model.model.layers.layers[0].mixer))
        for i, layer in enumerate(model.model.layers.layers):
            attention = native_type(config, i).to(device="cuda", dtype=torch.bfloat16)
            attention.load_state_dict(layer.mixer.state_dict())
            layer.mixer = attention
        previous = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        try:
            for length in (3, 12):
                inputs = torch.full((1, length), 4, device="cuda", dtype=torch.long)
                eager = engine.generate(model, inputs, 12, [], use_cuda_graph=False)
                graph = engine.generate(model, inputs, 12, [])
                self.assertTrue(torch.equal(eager, graph))
                eos = eager[0, length].item()
                stopped = engine.generate(model, inputs, 12, [eos])
                self.assertEqual(stopped.shape[1], length + 1)
            original = engine._next_token
            def interrupt_after_prefill(*args):
                result = original(*args)
                engine.model_management.interrupt_current_processing(True)
                return result
            try:
                with patch.object(engine, "_next_token", side_effect=interrupt_after_prefill):
                    with self.assertRaises(engine.model_management.InterruptProcessingException):
                        engine.generate(model, inputs, 12, [])
            finally:
                engine.model_management.interrupt_current_processing(False)
        finally:
            torch.set_grad_enabled(previous)

    def test_sliding_and_full_cache_match_reference_across_window(self):
        model_type = get_class_from_dynamic_module("modeling_plamo.Plamo3ForCausalLM", str(loader.SUPPORT), local_files_only=True)
        config = model_type.config_class(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=32,
                                         window_size=8, sliding_window_pattern=2, rope_scaling_factor=1,
                                         initial_context_length=None, pad_token_id=3, tie_word_embeddings=False)
        model = model_type(config).eval()
        native_type = integration.attention_type(type(model.model.layers.layers[0].mixer))
        native = []
        for i, layer in enumerate(model.model.layers.layers):
            attention = native_type(config, i)
            attention.load_state_dict(layer.mixer.state_dict())
            native.append(attention)
        for prompt_length in (3, 12):
            state = engine.DecodeState(model, prompt_length + 12, prompt_length)
            reference = DynamicCache(config=config)
            for step in range(12):
                length = prompt_length if step == 0 else 1
                total = prompt_length + max(step, 0)
                hidden = torch.randn(1, length, config.hidden_size)
                state.prepare()
                query = torch.arange(total - length, total)
                keys = torch.arange(total)
                mask = torch.zeros(length, total).masked_fill(keys[None] > query[:, None], -float("inf"))[None, None]
                for i, layer in enumerate(model.model.layers.layers):
                    expected = layer.mixer(hidden, attention_mask=mask, past_states=reference)[0]
                    actual = native[i](hidden, past_states=state)[0]
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                if step:
                    state.position.add_(1)
                state.prefill = False

    def test_local_ring_does_not_keep_evicted_values(self):
        config = types.SimpleNamespace(num_key_value_heads=1, head_dim=2, window_size=3)
        rotary = lambda x, seq_len: (torch.ones(1, 1, seq_len, 2), torch.zeros(1, 1, seq_len, 2))
        attention = types.SimpleNamespace(full_attn=False, layer_idx=0, rotary_emb=rotary)
        model = types.SimpleNamespace(config=config, device=torch.device("cpu"), dtype=torch.float32,
                                      model=types.SimpleNamespace(layers=types.SimpleNamespace(layers=[types.SimpleNamespace(mixer=attention)])))
        state = engine.DecodeState(model, 8, 5)
        prefix = torch.arange(5).float().view(1, 1, 5, 1).expand(-1, -1, -1, 2)
        state.update(prefix, prefix, attention)
        state.prefill = False
        state.prepare()
        key = torch.full((1, 1, 1, 2), 5.)
        actual, _ = state.update(key, key, attention)
        torch.testing.assert_close(actual[0, 0, :, 0], torch.tensor([3., 4., 5.]))
        self.assertTrue(state.mask(False).all())


if __name__ == "__main__":
    unittest.main()
