"""H3 reconstruction and backend lifetime checks with deterministic inference."""

from contextlib import ExitStack
import sys
import types
import unittest
from unittest.mock import Mock, patch

import test_translation as fixtures


t = fixtures.t
segments_module = sys.modules[fixtures.spec.name + ".plamo.text_segments"]


class H3TranslationTests(unittest.TestCase):
    setUp = fixtures.TranslationTests.setUp
    tearDown = fixtures.TranslationTests.tearDown

    def plan(self, text, source="en", target="ja"):
        return segments_module.translation_segments(text, source, target, t.LANGUAGES)

    def run_mock(self, text, expected_inputs, outputs, expected, source="ja", target="en"):
        def infer(path, prompts, device, keep_alive):
            inputs = []
            for parts in prompts:
                content = next(value for structural, value in parts if not structural and value not in ("reference", "term", "translation"))
                header = next(value for structural, value in parts if structural and value.startswith("<|plamo:tag|>input"))
                input_language = header.split("<|plamo:val|>")[1].split("<|")[0] if "<|plamo:val|>" in header else "Auto"
                output_language = parts[-1][1].split("<|plamo:val|>")[1].split("<|")[0]
                inputs.append((content, input_language, output_language))
                self.assertIn((False, "reference"), parts)
                self.assertIn((False, "term"), parts)
                self.assertIn((False, "translation"), parts)
            self.assertEqual(inputs, expected_inputs)
            return outputs

        with patch.object(t, "translate_gguf_segments", side_effect=infer) as mocked:
            result = fixtures.node.execute(source, text, target, "sub/model.gguf", "term,translation", "reference", device="CPU")
        self.assertEqual(result.result, (text, expected))
        self.assertEqual(result.ui, {"translation": [expected]})
        self.assertEqual(mocked.call_count, bool(expected_inputs))

    def test_required_dialogue_examples(self):
        self.run_mock("<d>[japanese]こんにちは</d>", [], [], "<d>[japanese]こんにちは</d>")
        self.run_mock("<d>[english]こんにちは</d>", [("こんにちは", "ja", "en")], ["Hello"], "<d>[english]Hello</d>")
        self.run_mock("<d>[english]Good morning.</d>", [], [], "<d>[english]Good morning.</d>", target="ja")

    def test_multiple_languages_and_exact_boundaries(self):
        text = " \r\n地の文\t<d>[ ENGLISH ]\nこんにちは\t</d><d>[ Japanese ]Hello! </d>\n<d>[fr] おはよう </d>\n 終わり\r\n"
        self.run_mock(text, [("地の文", "ja", "en"), ("こんにちは", "ja", "en"), ("Hello!", "en", "ja"), ("おはよう", "ja", "fr"), ("終わり", "ja", "en")],
                      [" Narrative ", "Hello", "こんにちは！", "Bonjour", "End"],
                      " \r\nNarrative\t<d>[ ENGLISH ]\nHello\t</d><d>[ Japanese ]こんにちは！ </d>\n<d>[fr] Bonjour </d>\n End\r\n")

    def test_unsupported_empty_and_same_language_never_reach_inference(self):
        text = '<d>[klingon] 翻訳しない "引用" </d>\n<d>[en] \t\r\n</d>\n<d>[ja]こんにちは。</d>\n<d>[en]Good morning.</d>'
        with patch.object(t, "model_path", side_effect=AssertionError("no inference needed")):
            self.assertEqual(t.translate(text, "en", "ja", "missing"), text)

    def test_all_existing_language_codes_and_alias_normalization(self):
        for code in t.LANGUAGES:
            with self.subTest(code=code):
                plan = self.plan(f"<d>[ {code.upper()} ]確認Hello</d>")
                self.assertEqual([(s.text, s.source, s.target) for s in plan if s.target], [("確認Hello", "Auto", code)])
        for alias in ("japanese", "JAPANESE", " ja "):
            with self.subTest(alias=alias):
                self.run_mock(f"<d>[{alias}]Hello</d>", [("Hello", "en", "ja")], ["こんにちは"], f"<d>[{alias}]こんにちは</d>")

    def test_misspelled_japanese_label_is_unsupported(self):
        self.assertNotIn("japanease", segments_module.LABELS)
        self.run_mock('地の文 <d>[japanease]Hello "秘密"</d>', [("地の文", "ja", "en")], ["Narrative"],
                      'Narrative <d>[japanease]Hello "秘密"</d>')
        with patch.object(t, "model_path", side_effect=AssertionError("unsupported label must not invoke inference")):
            self.assertEqual(t.translate("<d>[japanease]Hello</d>", "en", "ja", "missing"), "<d>[japanease]Hello</d>")

    def test_conservative_dialogue_detection_ignores_narration_source(self):
        for body, source in [("出発", "Auto"), ("こんにちは Hello", "Auto"), ("你好", "Auto"), ("123", "Auto"), ("bonjour é", "Auto"), ("おはよう。", "ja"), ("Good morning.", "en")]:
            with self.subTest(body=body):
                spans = [s for s in self.plan(f"<d>[fr]{body}</d>", source="ko") if s.target]
                self.assertEqual([(s.text, s.source, s.target) for s in spans], [(body, source, "fr")])

    def test_plain_and_unclosed_tags_use_original_whole_input(self):
        for text in ("  原文。\n次の文。\n", "<d>[english]こんにちは", '未完了 "こんにちは'):
            self.assertIsNone(self.plan(text))
            self.run_mock(text, [(text, "ja", "en")], ["  original path output \n"], "  original path output \n")

    def test_quotes_in_narration_and_dialogue(self):
        self.run_mock('彼女は "発進準備完了" と告げる。', [("彼女は", "ja", "en"), ("と告げる。", "ja", "en")], ["She", "announces."], 'She "発進準備完了" announces.')
        self.run_mock('<d>[english]これは "秘密" です。</d>', [("これは", "ja", "en"), ("です。", "ja", "en")], ["This", "is."], '<d>[english]This "秘密" is.</d>')
        # Quoted Japanese must not make otherwise-English dialogue ambiguous.
        self.run_mock('<d>[english]Hello "秘密".</d>', [], [], '<d>[english]Hello "秘密".</d>')

    def test_quotes_exact_bytes_escapes_multiline_and_whole_tag_priority(self):
        quoted = '" 一行目\r\n二行目 \\"引用\\" \\n "'
        whole_tag = '"<d>[english]こんにちは</d>"'
        text = f'開始 {quoted}\t{whole_tag}\n"two" 終了'
        self.run_mock(text, [("開始", "ja", "en"), ("終了", "ja", "en")], ["Start", "End"], f'Start {quoted}\t{whole_tag}\n"two" End')
        self.run_mock(f'{quoted}\n{whole_tag} "two"', [], [], f'{quoted}\n{whole_tag} "two"')
        self.assertEqual(segments_module.quoted_ranges(r'\"unprotected\" "protected"'), [(16, 27)])
        self.assertEqual(segments_module.quoted_ranges('"a\\\\" tail'), [(0, 5)])

    def test_unmatched_quote_does_not_hide_following_dialogue(self):
        self.run_mock('開始 "未完 <d>[english]こんにちは</d>', [('開始 "未完', "ja", "en"), ("こんにちは", "ja", "en")], ["Unclosed", "Hello"], 'Unclosed <d>[english]Hello</d>')

    def test_quote_crossing_tag_boundary_takes_priority(self):
        text = '<d>[english]開始 "秘密</d> 続き" 終了'
        self.run_mock(text, [('<d>[english]開始', "ja", "en"), ("終了", "ja", "en")], ["Start", "End"], 'Start "秘密</d> 続き" End')

    def backend_fixture(self, backend, stack, responses):
        if backend == "gguf":
            model = Mock(metadata={"general.architecture": "plamo3", "plamo3.context_length": 520})
            model.tokenize.side_effect = lambda data, **kwargs: list(data)
            model.token_bos.return_value = 1
            model.create_completion.side_effect = responses
            load = Mock(return_value=model)
            stack.enter_context(patch.dict(sys.modules, {"llama_cpp": types.SimpleNamespace(Llama=load, llama_supports_gpu_offload=lambda: True)}))
            return load, model
        import torch
        tokenizer = Mock(bos_token_id=1, pad_token_id=3)
        tokenizer.encode.side_effect = lambda value, **kwargs: list(value.encode())
        tokenizer.convert_tokens_to_ids.side_effect = lambda value: {t.STOP[0]: 16, t.STOP[1]: 1}[value]
        tokenizer.decode.side_effect = responses
        model = Mock(device=torch.device("cpu"), config=types.SimpleNamespace(max_position_embeddings=520))
        model.generate.side_effect = lambda **kwargs: torch.cat([kwargs["input_ids"], torch.tensor([[100, 16]])], dim=1)
        load = stack.enter_context(patch.object(fixtures.loader, "load_model", return_value=(model, tokenizer)))
        stack.enter_context(patch.object(t, "model_path", return_value=self.root))
        return load, model

    def test_both_backends_load_once_reset_state_and_budget_each_segment(self):
        for backend in ("gguf", "safetensors"):
            with self.subTest(backend=backend), ExitStack() as stack:
                outputs = ["Narrative", "Hello", "終了"]
                responses = [{"choices": [{"text": value, "finish_reason": "stop"}]} for value in outputs] if backend == "gguf" else outputs
                load, model = self.backend_fixture(backend, stack, responses)
                with patch.object(t, "generation_budget", wraps=t.generation_budget) as budget:
                    result = t.translate('地の文 <d>[english]こんにちは</d> <d>[ja]The end.</d> "秘密"', "ja", "en", "sub/model.gguf", device="CPU")
                self.assertEqual(result, 'Narrative <d>[english]Hello</d> <d>[ja]終了</d> "秘密"')
                load.assert_called_once()
                self.assertEqual(budget.call_count, 3)
                self.assertEqual(len({call.args[0] for call in budget.call_args_list}), 3)
                completion = model.create_completion if backend == "gguf" else model.generate
                for call, budget_call in zip(completion.call_args_list, budget.call_args_list):
                    self.assertEqual(call.kwargs["max_tokens" if backend == "gguf" else "max_new_tokens"], 520 - budget_call.args[0])
                if backend == "gguf":
                    self.assertEqual(model.reset.call_count, 3)
                    model.close.assert_called_once()
                else:
                    self.assertTrue(all("past_key_values" not in call.kwargs for call in completion.call_args_list))
                self.assertIsNone(t.MODEL_CACHE.resource)

    def test_later_failure_and_cancellation_discard_partial_results_and_release(self):
        from comfy import model_management
        for backend in ("gguf", "safetensors"):
            for failure in (RuntimeError("second segment failed"), model_management.InterruptProcessingException()):
                with self.subTest(backend=backend, failure=type(failure)), ExitStack() as stack:
                    response = {"choices": [{"text": "first", "finish_reason": "stop"}]} if backend == "gguf" else "first"
                    load, model = self.backend_fixture(backend, stack, [response, failure])
                    # Keep-alive must not retain a resource after a later error.
                    stack.enter_context(patch.object(t, "retained_model_key", return_value=(backend, "test")))
                    with self.assertRaises(type(failure)):
                        t.translate("地の文 <d>[en]こんにちは</d>", "ja", "en", "sub/model.gguf", device="CPU", keep_alive=30000)
                    load.assert_called_once()
                    if backend == "gguf":
                        model.close.assert_called_once()
                    self.assertIsNone(t.MODEL_CACHE.resource)

    def test_native_safetensors_decode_runs_once_per_segment_with_shared_model(self):
        import torch
        engine = __import__(fixtures.spec.name + ".plamo.safetensors.generation", fromlist=["generate"])
        with ExitStack() as stack:
            load, model = self.backend_fixture("safetensors", stack, ["Narrative", "Hello"])
            model.plamo_native_decode = True
            stack.enter_context(patch.object(t.model_management, "get_torch_device", return_value=torch.device("cuda")))
            def generate(shared_model, inputs, count, stop_ids):
                self.assertIs(shared_model, model)
                return torch.cat([inputs, torch.tensor([[100, stop_ids[0]]])], dim=1)
            native = stack.enter_context(patch.object(engine, "generate", side_effect=generate))
            self.assertEqual(t.translate("地の文 <d>[en]こんにちは</d>", "ja", "en", "sub/model.gguf"), "Narrative <d>[en]Hello</d>")
            load.assert_called_once()
            self.assertEqual(native.call_count, 2)
            self.assertIsNot(native.call_args_list[0].args[1], native.call_args_list[1].args[1])
            model.generate.assert_not_called()
            self.assertIsNone(t.MODEL_CACHE.resource)


if __name__ == "__main__":
    unittest.main()
