"""Optional check using the installed ComfyUI execution engine."""
import asyncio
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_translation as fixtures
import execution
import nodes
from comfy_api.latest import io
from comfy_extras.nodes_primitive import StringMultiline


class Downstream(io.ComfyNode):
    calls = 0

    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="PLaMoTestDownstream", is_output_node=True, inputs=[io.String.Input("value", force_input=True)], outputs=[])

    @classmethod
    def execute(cls, value):
        cls.calls += 1
        return io.NodeOutput()


class ExecutionTests(unittest.TestCase):
    setUp = fixtures.TranslationTests.setUp
    tearDown = fixtures.TranslationTests.tearDown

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
        Downstream.calls = 0
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, mappings), patch(fixtures.spec.name + ".nodes.translate", side_effect=lambda text, source, target, model, glossary, context, device="CUDA", keep_alive=0: glossary + "|" + context) as infer:
            valid = asyncio.run(execution.validate_prompt("partial", prompt, ["3"]))
            self.assertTrue(valid[0], valid)
            self.assertEqual(valid[2], ["3"])
            runner = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0, "lru": 0})
            runner.execute(prompt, "partial", {"client_id": "test"}, valid[2])
            self.assertTrue(runner.success, runner.status_messages)
            self.assertEqual(Downstream.calls, 0)
            self.assertEqual(infer.call_args.args[-2:], ("会議,meeting", "business context"))
            self.assertEqual(runner.history_result["outputs"]["3"]["translation"], ["会議,meeting|business context"])
            updated = copy.deepcopy(prompt)
            updated["1"]["inputs"]["value"] = "会議,conference"
            runner.execute(updated, "changed-option", {"client_id": "test"}, ["3"])
            self.assertEqual(runner.history_result["outputs"]["3"]["translation"], ["会議,conference|business context"])
            self.file.write_bytes(b"GGUFnew-model")
            count = infer.call_count
            runner.execute(updated, "changed-model", {"client_id": "test"}, ["3"])
            self.assertEqual(infer.call_count, count + 1)
            runner.execute(updated, "normal", {"client_id": "test"}, ["3", "4"])
            self.assertTrue(runner.success)
            self.assertEqual(Downstream.calls, 1)


if __name__ == "__main__":
    unittest.main()
