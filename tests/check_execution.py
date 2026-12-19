"""Optional check using the installed ComfyUI execution engine."""
import asyncio
import copy
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_translation as fixtures
import execution
import nodes
from comfy_api.latest import io
from comfy_extras.nodes_primitive import StringMultiline


downstream_values = []


class Downstream(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="PLaMoTestDownstream", is_output_node=True, inputs=[io.String.Input("value", force_input=True)], outputs=[])

    @classmethod
    def execute(cls, value):
        downstream_values.append(value)
        return io.NodeOutput()


class ExecutionTests(unittest.TestCase):
    setUp = fixtures.TranslationTests.setUp
    tearDown = fixtures.TranslationTests.tearDown

    def test_all_glossary_sources_reach_real_translation_preparation_with_untranslated_lines(self):
        root = self.root / "glossary"
        root.mkdir()
        raw = "// ignored,wrong\n # ignored,wrong\n/* ignored,wrong\nmore,wrong */\n未対応,\n未対応\n,orphan\n入力,one,two,three,four,five,six,/* comment */\n入力,\n入力,duplicate"
        (root / "terms.csv").write_text(raw, encoding="utf-8")
        mappings = {"PalealloyPLaMoGlossaryFile": fixtures.package.PLaMoGlossaryFile,
                    "PalealloyPLaMoGlossaryEditor": fixtures.package.PLaMoGlossaryEditor,
                    "PalealloyPLaMoTranslate": fixtures.node, "PrimitiveStringMultiline": StringMultiline}
        server = SimpleNamespace(client_id="test", last_node_id=None, sockets_metadata={}, send_sync=lambda *args: None, queue_updated=lambda: None)

        def infer(path, prompts, *args):
            for parts in prompts:
                start = parts.index((True, "<|plamo:tag|>glossary")) + 1
                self.assertEqual(parts[start:start + 4], [(True, "<|plamo:index|>"), (False, "入力"),
                                                        (True, "<|plamo:item|>"), (False, "one,two,three,four,five,six")])
                self.assertNotIn((False, "未対応"), parts)
                self.assertEqual(parts.count((True, "<|plamo:index|>")), 1)
            return ["Translation"] * len(prompts)

        with patch.dict(nodes.NODE_CLASS_MAPPINGS, mappings), patch(fixtures.spec.name + ".plamo.glossary.GLOSSARY_DIRECTORY", root), patch.object(fixtures.t, "translate_gguf_segments", side_effect=infer) as backend:
            for source, inputs in (("PalealloyPLaMoGlossaryFile", {"file_path": "terms.csv", "encoding": "Auto", "skip_header": False}),
                                   ("PalealloyPLaMoGlossaryEditor", {"file_path": "deleted.csv", "encoding": "Auto", "filename": "draft", "text": raw}),
                                   ("PrimitiveStringMultiline", {"value": raw})):
                prompt = {
                    "1": {"class_type": source, "inputs": inputs},
                    "3": {"class_type": "PalealloyPLaMoTranslate", "inputs": {"source_language": "Auto", "text": "入力", "target_language": "英語 (en)", "model": "sub/model.gguf", "device": "CPU", "glossary": ["1", 0]}},
                }
                for targets in (None, ["3"]):
                    with self.subTest(source=source, targets=targets):
                        valid = asyncio.run(execution.validate_prompt("glossary", prompt, targets))
                        self.assertTrue(valid[0], valid)
                        runner = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0, "lru": 0})
                        run = runner.execute(copy.deepcopy(prompt), "glossary", {"client_id": "test"}, valid[2])
                        self.assertTrue(run.success, run.status_messages)
                        self.assertEqual(run.history_result["outputs"]["3"]["translation"], ["Translation"])
            self.assertEqual(backend.call_count, 6)

    def test_editor_queue_uses_current_text_even_if_selected_file_is_missing(self):
        editor = fixtures.package.PLaMoGlossaryEditor
        prompt = {
            "1": {"class_type": "PalealloyPLaMoGlossaryEditor", "inputs": {"file_path": "deleted.csv", "encoding": "Auto", "filename": "draft", "text": "入力,one,two,three,four,five,six,"}},
            "3": {"class_type": "PalealloyPLaMoTranslate", "inputs": {"source_language": "Auto", "text": "入力", "target_language": "英語 (en)", "model": "sub/model.gguf", "device": "CPU", "glossary": ["1", 0]}},
        }
        mappings = {"PalealloyPLaMoGlossaryEditor": editor, "PalealloyPLaMoTranslate": fixtures.node}
        server = SimpleNamespace(client_id="test", last_node_id=None, sockets_metadata={}, send_sync=lambda *args: None, queue_updated=lambda: None)
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, mappings), patch(fixtures.spec.name + ".plamo.nodes.translate", return_value="Translation") as infer:
            runner = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0, "lru": 0})
            for text in ("入力,one,two,three,four,five,six,", "入力,new unsaved text"):
                prompt["1"]["inputs"]["text"] = text
                valid = asyncio.run(execution.validate_prompt("editor", prompt, ["3"]))
                self.assertTrue(valid[0], valid)
                run = runner.execute(copy.deepcopy(prompt), "editor", {"client_id": "test"}, valid[2])
                self.assertTrue(run.success, run.status_messages)
                self.assertEqual(infer.call_args.args[4], text)
            self.assertEqual(infer.call_count, 2)

    def test_glossary_file_reaches_translation_and_reloads_after_external_edits(self):
        glossary = fixtures.package.PLaMoGlossaryFile
        input_dir = self.root / "input"
        input_dir.mkdir()
        path = input_dir / "元の用語集.csv"
        path.write_text("source,target\n会議,meeting,", encoding="utf-8")
        prompt = {
            "1": {"class_type": "PalealloyPLaMoGlossaryFile", "inputs": {"file_path": path.name, "encoding": "Auto", "skip_header": True}},
            "3": {"class_type": "PalealloyPLaMoTranslate", "inputs": {"source_language": "Auto", "text": "会議の予定", "target_language": "英語 (en)", "model": "sub/model.gguf", "device": "CPU", "glossary": ["1", 0]}},
            "4": {"class_type": "PLaMoTestDownstream", "inputs": {"value": ["3", 1]}},
        }
        mappings = {"PalealloyPLaMoGlossaryFile": glossary, "PalealloyPLaMoTranslate": fixtures.node, "PLaMoTestDownstream": Downstream}
        server = SimpleNamespace(client_id="test", last_node_id=None, sockets_metadata={}, send_sync=lambda *args: None, queue_updated=lambda: None)
        downstream_values.clear()
        node_module = fixtures.spec.name + ".plamo.nodes"
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, mappings), patch(fixtures.spec.name + ".plamo.glossary.GLOSSARY_DIRECTORY", input_dir), patch(node_module + ".translate", return_value="Translation") as infer, patch(node_module + ".read_glossary", wraps=fixtures.package.plamo.nodes.read_glossary) as read:
            runner = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0, "lru": 0})
            for identifier, targets in (("normal-file", None), ("button-file", ["3"])):
                valid = asyncio.run(execution.validate_prompt(identifier, prompt, targets))
                self.assertTrue(valid[0], valid)
                run = runner.execute(copy.deepcopy(prompt), identifier, {"client_id": "test"}, valid[2])
                self.assertTrue(run.success, run.status_messages)
                self.assertEqual(run.history_result["outputs"]["3"]["translation"], ["Translation"])
            self.assertEqual(read.call_count, 1)
            self.assertEqual(infer.call_count, 1)
            self.assertEqual(infer.call_args.args[4], "会議,meeting,")
            original = path.stat()
            path.write_text("source,target\n会議,session,", encoding="utf-8")
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertEqual(path.stat().st_size, original.st_size)
            run = runner.execute(copy.deepcopy(prompt), "updated-file", {"client_id": "test"}, ["3"])
            self.assertTrue(run.success, run.status_messages)
            self.assertEqual(read.call_count, 2)
            self.assertEqual(infer.call_count, 2)
            self.assertEqual(infer.call_args.args[4], "会議,session,")
            self.assertEqual(downstream_values, ["Translation"])
            self.assertNotIn("1", run.history_result["outputs"])
            self.assertNotIn("meeting", json.dumps(prompt))
            self.assertNotIn("session", json.dumps(prompt))
            self.assertEqual(list(input_dir.rglob("*")), [path])
            self.assertEqual(path.read_text(encoding="utf-8"), "source,target\n会議,session,")

    def test_h3_normal_and_button_partial_execution_share_translation(self):
        text = '地の文 <d>[english]こんにちは</d> <d>[japanese]こんにちは</d> "秘密"'
        expected = 'Narrative <d>[english]Hello</d> <d>[japanese]こんにちは</d> "秘密"'
        prompt = {
            "3": {"class_type": "PalealloyPLaMoTranslate", "inputs": {"source_language": "日本語 (ja)", "text": text, "target_language": "英語 (en)", "model": "sub/model.gguf", "device": "CPU"}},
            "4": {"class_type": "PLaMoTestDownstream", "inputs": {"value": ["3", 1]}},
        }
        mappings = {"PalealloyPLaMoTranslate": fixtures.node, "PLaMoTestDownstream": Downstream}
        server = SimpleNamespace(client_id="test", last_node_id=None, sockets_metadata={}, send_sync=lambda *args: None, queue_updated=lambda: None)
        outputs = []
        downstream_values.clear()
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, mappings), patch.object(fixtures.t, "translate_gguf_segments", return_value=["Narrative", "Hello"]) as infer:
            for identifier, targets in (("normal-h3", None), ("button-h3", ["3"])):
                valid = asyncio.run(execution.validate_prompt(identifier, prompt, targets))
                self.assertTrue(valid[0], valid)
                runner = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0, "lru": 0})
                run = runner.execute(copy.deepcopy(prompt), identifier, {"client_id": "test"}, valid[2])
                self.assertTrue(run.success, run.status_messages)
                outputs.append(run.history_result["outputs"]["3"]["translation"])
        self.assertEqual(outputs, [[expected], [expected]])
        self.assertEqual(downstream_values, [expected])
        self.assertEqual(infer.call_count, 2)
        self.assertEqual(infer.call_args_list[0], infer.call_args_list[1])

    def test_partial_execution_resolves_options_and_cache_changes(self):
        prompt = {
            "1": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "会議,meeting"}},
            "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "business context"}},
            "3": {"class_type": "PalealloyPLaMoTranslate", "inputs": {"source_language": "Auto", "text": " 会議\n", "target_language": "英語 (en)", "model": "sub/model.gguf", "glossary": ["1", 0], "context": ["2", 0]}},
            "4": {"class_type": "PLaMoTestDownstream", "inputs": {"value": ["3", 1]}},
        }
        mappings = {"PrimitiveStringMultiline": StringMultiline, "PalealloyPLaMoTranslate": fixtures.node, "PLaMoTestDownstream": Downstream}
        messages = []
        server = SimpleNamespace(client_id="test", last_node_id=None, sockets_metadata={}, send_sync=lambda *args: messages.append(args), queue_updated=lambda: None)
        downstream_values.clear()
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, mappings), patch(fixtures.spec.name + ".plamo.nodes.translate", side_effect=lambda text, source, target, model, glossary, context, device="CUDA", keep_alive=0: glossary + "|" + context) as infer:
            valid = asyncio.run(execution.validate_prompt("partial", prompt, ["3"]))
            self.assertTrue(valid[0], valid)
            self.assertEqual(valid[2], ["3"])
            runner = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0, "lru": 0})
            run = runner.execute(copy.deepcopy(prompt), "partial", {"client_id": "test"}, valid[2])
            self.assertTrue(run.success, run.status_messages)
            self.assertEqual(downstream_values, [])
            self.assertEqual(infer.call_args.args[-2:], ("会議,meeting", "business context"))
            self.assertEqual(run.history_result["outputs"]["3"]["translation"], ["会議,meeting|business context"])
            updated = copy.deepcopy(prompt)
            updated["1"]["inputs"]["value"] = "会議,conference"
            run = runner.execute(copy.deepcopy(updated), "changed-option", {"client_id": "test"}, ["3"])
            self.assertEqual(run.history_result["outputs"]["3"]["translation"], ["会議,conference|business context"])
            self.file.write_bytes(b"GGUFnew-model")
            count = infer.call_count
            run = runner.execute(copy.deepcopy(updated), "changed-model", {"client_id": "test"}, ["3"])
            self.assertEqual(infer.call_count, count + 1)
            run = runner.execute(copy.deepcopy(updated), "normal", {"client_id": "test"}, ["3", "4"])
            self.assertTrue(run.success)
            self.assertEqual(downstream_values, ["会議,conference|business context"])


if __name__ == "__main__":
    unittest.main()
