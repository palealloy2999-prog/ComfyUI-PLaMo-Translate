import asyncio
import hashlib
import json
import importlib.util
from pathlib import Path
import sys
import stat
import struct
import tempfile
import types
import unittest
from unittest.mock import patch


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent.parent))
spec = importlib.util.spec_from_file_location("plamo_translate_test", PACKAGE / "__init__.py", submodule_search_locations=[str(PACKAGE)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
t = sys.modules[spec.name + ".plamo.translation"]
node = package.PLaMoTranslate
loader = importlib.import_module(spec.name + ".plamo.safetensors.safetensors_loader")


def model_header(hidden=1536, heads=16, kv=1, layers=16, intermediate=6144, packed=False, tied=False):
    header = {"model.embed_tokens.weight": {"shape": [107520, hidden]},
              loader.LAYER + "0.mixer.q_norm.weight": {"shape": [128]},
              loader.LAYER + "0.mixer.k_norm.weight": {"shape": [128]}}
    if not tied:
        header["lm_head.weight"] = {"shape": [107520, hidden]}
    for i in range(layers):
        header[loader.LAYER + f"{i}.pre_mixer_norm.weight"] = {"shape": [hidden]}
    for name, rows, cols in [("mixer.o_proj", hidden, heads * 128), ("mixer.qkv_proj", (heads + 2 * kv) * 128, hidden), ("mlp.gate_up_proj", intermediate * 2, hidden)]:
        prefix = loader.LAYER + "0." + name
        header[prefix + (".weight_packed" if packed else ".weight")] = {"shape": [rows, cols // 2 if packed else cols]}
        if packed:
            header[prefix + ".weight_scale"] = {"shape": [rows, cols // 16]}
            header[prefix + ".weight_global_scale"] = {"shape": [1]}
    for key, entry in header.items():
        entry["dtype"] = "U8" if key.endswith(".weight_packed") else "F8_E4M3" if key.endswith(".weight_scale") else "F32" if key.endswith(".weight_global_scale") else "BF16"
    return header


def write_header(path, header):
    content = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(content)) + content)


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "LLM" / "sub").mkdir(parents=True)
        self.file = self.root / "LLM" / "sub" / "model.gguf"
        self.file.write_bytes(b"GGUFfixture")
        self.paths = patch.object(t.folder_paths, "models_dir", str(self.root))
        self.paths.start()

    def tearDown(self):
        t.MODEL_CACHE.clear()
        self.paths.stop()
        self.temp.cleanup()

    def test_v3_discovery_and_contract(self):
        extension = asyncio.run(package.comfy_entrypoint())
        self.assertEqual(asyncio.run(extension.get_node_list()), [node, package.PLaMoGlossaryFile, package.PLaMoGlossaryEditor])
        node.VALIDATE_CLASS()
        schema = node.define_schema()
        self.assertTrue(schema.is_output_node)
        self.assertEqual(schema.inputs[3].default, t.default_model.DEFAULT)
        self.assertIn("sub/model.gguf", schema.inputs[3].options)
        self.assertEqual([x.id for x in schema.inputs], ["source_language", "text", "target_language", "model", "glossary", "context", "device", "keep_alive"])
        self.assertEqual(schema.inputs[-2].default, "CUDA")
        self.assertEqual(schema.inputs[-1].id, "keep_alive")
        self.assertEqual(schema.inputs[-1].default, 0)
        self.assertEqual([x.id for x in schema.outputs], ["text", "translate_text"])
        self.assertEqual(len(t.LANGUAGES), 53)
        self.assertTrue(schema.inputs[-1].optional)
        self.assertTrue(schema.inputs[-3].force_input)

    def test_default_download_then_reuse(self):
        d = t.default_model
        data = b"GGUFtest"
        with patch.multiple(d, SIZE=len(data), SHA256=hashlib.sha256(data).hexdigest()), \
             patch.object(d.downloads, "chunks", return_value=[data]) as fetch, \
             patch.object(t, "gguf_runtime"), patch.object(t, "translate_gguf_segments", return_value=["ok"]):
            self.assertEqual(t.model_fingerprint(d.DEFAULT), "Q4_K_M-missing")
            fetch.assert_not_called()
            self.assertEqual(t.translate("hello", "Auto", "ja", d.DEFAULT), "ok")
            path = self.root / "LLM" / d.NAME
            self.assertEqual(path.read_bytes(), data)
            path.rename(self.file.parent / d.NAME)
            self.assertEqual(t.model_fingerprint(d.DEFAULT), t.model_fingerprint("sub/" + d.NAME))
            self.assertEqual(t.translate("hello", "Auto", "ja", d.DEFAULT), "ok")
            fetch.assert_called_once()

    def test_manual_setup_installs_once_and_reuses_nested_model(self):
        script = importlib.import_module(spec.name + ".setup_plamo")
        d, setup = script.default_model, script.setup_gguf
        data = b"GGUFtest"
        args = ["--cpu", "--models-directory", str(self.root)]
        with patch.multiple(d, SIZE=len(data), SHA256=hashlib.sha256(data).hexdigest()), \
             patch.object(d.downloads, "chunks", return_value=[data]) as fetch, \
             patch.object(setup.metadata, "version", side_effect=[setup.metadata.PackageNotFoundError(), "0.3.38", "0.3.38"]), \
             patch.object(setup.sysconfig, "get_platform", return_value="win-amd64"), \
             patch.object(setup, "WHEELHOUSE", self.root.resolve() / "wheelhouse"), \
             patch.object(setup.subprocess, "run") as run:
            script.main(args)
            path = self.file.parent / d.NAME
            (self.root / "LLM" / d.NAME).rename(path)
            script.main(args)
            path.write_bytes(b"GGUFfake")
            with self.assertRaises(ValueError):
                script.main(args)
            self.assertEqual(path.read_bytes(), b"GGUFfake")
            fetch.assert_called_once()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][-1], setup.wheel_url("cpu"))

    def test_default_download_failure(self):
        d = t.default_model
        for data in (b"GGUF", b"GGUFbad!", b"GGUFoversize"):
            with patch.object(d, "SIZE", 8), patch.object(d.downloads, "chunks", return_value=[data]):
                with self.assertRaises(ValueError):
                    d.download(self.root, lambda: None)
                self.assertEqual(list((self.root / "LLM").iterdir()), [self.file.parent])
        with patch.object(d.downloads, "HTTPSConnection") as connection:
            with self.assertRaises(RuntimeError):
                list(d.downloads.chunks("https://localhost/model", 8))
            with self.assertRaises(RuntimeError):
                list(d.downloads.chunks("https://github.com.example.org/wheel", 8, github=True))
            connection.assert_not_called()

    def test_first_translation_prepares_both_without_installing(self):
        d, setup = t.default_model, t.setup_gguf
        model, wheel = b"GGUFtest", b"wheel"
        digest = hashlib.sha256(wheel).hexdigest()
        with patch.dict(sys.modules, {"llama_cpp": None}), \
             patch.object(setup.metadata, "version", side_effect=setup.metadata.PackageNotFoundError), \
             patch.object(setup.sysconfig, "get_platform", return_value="win-amd64"), \
             patch.object(setup, "WHEELHOUSE", self.root.resolve() / "wheelhouse"), \
             patch.dict(setup.WHEELS, cpu=(len(wheel), "0.3.38", digest)), \
             patch.multiple(d, SIZE=len(model), SHA256=hashlib.sha256(model).hexdigest()), \
             patch.object(d.downloads, "chunks", side_effect=[[model], [wheel]]) as fetch, \
             patch.object(setup.subprocess, "run") as run:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "setup_gguf.py.*--cpu"):
                    t.translate("hello", "Auto", "ja", d.DEFAULT, device="CPU")
            self.assertEqual(fetch.call_count, 2)
            run.assert_not_called()
            path = setup.cached_wheel("cpu", lambda: None)
            with patch.object(sys, "argv", ["setup_gguf.py", "--cpu"]):
                setup.main()
            self.assertEqual(run.call_args.args[0][-1], path.as_uri() + "#sha256=" + digest)
            path.write_bytes(b"wrong")
            with self.assertRaises(RuntimeError):
                setup.prepare_missing_runtime("CPU", lambda: None)
            self.assertEqual(fetch.call_count, 2)

    def test_setup_selects_official_wheels(self):
        setup = importlib.import_module(spec.name + ".setup_gguf")
        for cuda, backend in [(None, "cpu"), ("12.4", "cu124"), ("12.6", "cu125"),
                              ("13.0", "cu130"), ("13.2", "cu132")]:
            self.assertEqual(setup.select_backend(cuda), backend)
            url = setup.wheel_url(backend)
            self.assertTrue(url.startswith("https://github.com/abetlen/llama-cpp-python/releases/download/"))
            self.assertRegex(url, r"win_amd64\.whl#sha256=[a-f0-9]{64}$")
        with self.assertRaises(RuntimeError):
            setup.select_backend("11.8")

    def test_empty_never_loads_model_and_preserves_text(self):
        original = " \n\t "
        with patch.object(t, "model_path", side_effect=AssertionError("must not load")):
            result = node.execute("Auto", original, "英語 (en)", "missing", "invalid glossary", "context")
            self.assertEqual(result.result, (original, ""))
            self.assertEqual(node.fingerprint_inputs(text=original, model="missing"), "empty")

    def test_whitespace_and_shared_execution(self):
        text = "  会議です。\n次の行\n"
        with patch.object(sys.modules[spec.name + ".plamo.nodes"], "translate", return_value="Translation") as infer:
            result = node.execute("Auto", text, "英語 (en)", "sub/model.gguf", "会議,meeting", "context")
        self.assertEqual(result.result, (text, "Translation"))
        infer.assert_called_once_with(text, "Auto", "英語 (en)", "sub/model.gguf", "会議,meeting", "context", device="CUDA", keep_alive=0)

    def test_glossary_first_separator_and_errors(self):
        self.assertEqual(t.parse_glossary("\n 原語 , 訳語,more \n"), [("原語", "訳語,more")])
        self.assertEqual(t.parse_glossary("管理画面,dashboard\n会議,meeting"), [("管理画面", "dashboard"), ("会議", "meeting")])
        for value in ("\ninvalid", ",b", "a,", "a => b"):
            with self.subTest(value=value):
                self.assertEqual(t.parse_glossary(value), [])
        self.assertEqual(t.parse_glossary("a,b\na,c"), [("a", "b")])

    def test_pfml_order_auto_and_explicit(self):
        parts = t.prompt_segments(" 原文\n", "Auto", "en", "原語,訳語", " 文脈 ")
        prompt = "".join(text for _, text in parts)
        self.assertEqual(prompt, "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>context<|plamo:msg|> 文脈 <|plamo:tag|>glossary<|plamo:index|>原語<|plamo:item|>訳語<|plamo:tag|>input<|plamo:msg|> 原文\n<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
        explicit = "".join(text for _, text in t.prompt_segments("hello", "en", "ja", " \n", " \t"))
        self.assertIn("input<|plamo:key|>lang<|plamo:val|>en", explicit)
        self.assertNotIn("glossary", explicit)
        self.assertNotIn("context", explicit)

    def test_glossary_line_and_block_comments(self):
        value = "\t// ignored,wrong /*\r\n # ignored,wrong /*\r\n/* disabled,wrong\r\nmore,wrong */\r\n入力,one,/* inline */two,\r\n/*before*/次,next/*after*/\r\n/**/ # disabled,wrong\r\nurl,https://example.test/#part\r\n"
        expected = [("入力", "one,two"), ("次", "next"), ("url", "https://example.test/#part")]
        self.assertEqual(t.parse_glossary(value), expected)
        parts = t.prompt_segments("原文", "Auto", "en", value)
        for original, translated in expected:
            self.assertIn((False, original), parts)
            self.assertIn((False, translated), parts)
        self.assertNotIn((False, "wrong"), parts)
        self.assertEqual(t.parse_glossary("/*key,wrong*/valid,right\n/**/other,next"), [("valid", "right"), ("other", "next")])

    def test_glossary_comments_preserve_line_boundaries_and_ignore_unclosed_block(self):
        self.assertEqual(t.parse_glossary("key,one/* comment\nends */two,three"), [("key", "one"), ("two", "three")])
        self.assertEqual(t.parse_glossary("valid,right\n/* draft,wrong\nmore,wrong"), [("valid", "right")])
        parts = t.prompt_segments("原文", "Auto", "en", "//a,b\n#c,d\n/*e,f\ng,h*/")
        self.assertNotIn((True, "<|plamo:tag|>glossary"), parts)

    def test_translation_glossary_trims_trailing_commas_and_skips_untranslated_lines(self):
        glossary = "未対応,\n未対応\n入力,one,two,three,four,five,six,\n次の入力,next,,, \t\n入力,\n入力\n空欄, , , \t"
        parts = t.prompt_segments("原文", "Auto", "en", glossary)
        start = parts.index((True, "<|plamo:tag|>glossary")) + 1
        self.assertEqual(parts[start:start + 8], [
            (True, "<|plamo:index|>"), (False, "入力"), (True, "<|plamo:item|>"), (False, "one,two,three,four,five,six"),
            (True, "<|plamo:index|>"), (False, "次の入力"), (True, "<|plamo:item|>"), (False, "next"),
        ])
        empty = t.prompt_segments("原文", "Auto", "en", "未対応,\n未対応\n空欄,,, \t")
        self.assertNotIn((True, "<|plamo:tag|>glossary"), empty)
        self.assertEqual(t.parse_glossary("入力,one,two,"), [("入力", "one,two")])

    def test_main_node_applies_translation_glossary_rules_to_each_prompt(self):
        def infer(path, prompts, *args):
            for parts in prompts:
                self.assertIn((False, "one,two"), parts)
                self.assertNotIn((False, "one,two,"), parts)
                self.assertNotIn((False, "未対応"), parts)
            return ["translated"] * len(prompts)
        for text in ("原文", "地の文 <d>[en]こんにちは</d>"):
            with self.subTest(text=text), patch.object(t, "translate_gguf_segments", side_effect=infer) as mocked:
                result = node.execute("ja", text, "en", "sub/model.gguf", "入力,one,two,\n未対応,\n未対応", device="CPU")
                self.assertEqual(result.result[0], text)
                mocked.assert_called_once()

    def test_literal_control_tokens_are_not_syntax(self):
        literal = "<|plamo:tag|><|plamo:bos|><|plamo:key|>"
        calls = []
        def encode(text, special):
            calls.append((text, special))
            return list(text.encode())
        parts = t.prompt_segments(literal, "Auto", "en", f"{literal},{literal}", literal)
        encoded = t.encode_segments(parts, encode, 1)
        self.assertEqual(bytes(encoded[1:]).decode(), "".join(s for _, s in parts))
        self.assertTrue(all(not t.CONTROL.search(s) for s, structural in calls if not structural))
        self.assertEqual(encoded[0], 1)

    def test_paths_discovery_and_file_replacement(self):
        self.assertEqual(t.list_models(), ["sub/model.gguf"])
        before = node.fingerprint_inputs(text="hello", model="sub/model.gguf")
        self.file.write_bytes(b"GGUFreplaced")
        self.assertNotEqual(before, node.fingerprint_inputs(text="hello", model="sub/model.gguf"))
        for name in ["../outside.gguf", "C:\\outside.gguf", "C:outside.gguf", "\\outside.gguf", "//server/share/file.gguf", "a\x00.gguf", str(self.file)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                t.model_path(name)
        self.file.write_bytes(b"bad!")
        self.assertEqual(t.list_models(), [])
        with self.assertRaises(ValueError):
            t.model_path("sub/model.gguf")

    def test_model_symlink_escape(self):
        outside = self.root / "outside.gguf"
        outside.write_bytes(b"GGUFoutside")
        link = self.root / "LLM" / "escape.gguf"
        try:
            link.symlink_to(outside)
        except OSError as error:
            self.skipTest(f"symlink unavailable: {error}")
        with self.assertRaises(ValueError):
            t.model_path("escape.gguf")

    def test_discovery_without_path_is_junction(self):
        # Older pathlib has no is_junction; discovery must not call it.
        with patch.object(Path, "is_junction", create=True, side_effect=AssertionError("unavailable on Python 3.10/3.11")):
            self.assertEqual(t.list_models(), ["sub/model.gguf"])

    def test_discovery_reparse_and_stat_failure(self):
        path = self.root / "LLM" / "sub"
        self.assertTrue(t.traversable_directory(path))
        reparse = types.SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        with patch.object(Path, "lstat", return_value=reparse):
            self.assertFalse(t.traversable_directory(path))
        with patch.object(Path, "lstat", side_effect=OSError("unreadable")):
            self.assertFalse(t.traversable_directory(path))

    @unittest.skipUnless(sys.platform == "win32", "Windows junction test")
    def test_windows_junction_escape(self):
        import _winapi
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "model.gguf").write_bytes(b"GGUFoutside")
        link = self.root / "LLM" / "junction"
        _winapi.CreateJunction(str(outside), str(link))
        try:
            self.assertFalse(t.traversable_directory(link))
            with self.assertRaises(ValueError):
                t.model_path("junction/model.gguf")
            self.assertNotIn("junction/model.gguf", t.list_models())
        finally:
            link.rmdir()
        self.assertTrue((outside / "model.gguf").exists())

    def test_standalone_and_folder_safetensors_discovery(self):
        directory = self.root / "LLM" / "safe"
        directory.mkdir()
        (directory / "config.json").write_text("{}")
        write_header(directory / "model.safetensors", model_header())
        write_header(self.root / "LLM" / "sub" / "renamed-nvfp4.safetensors", model_header(packed=True))
        self.assertEqual(t.model_path("safe"), directory)
        self.assertIn("safe", t.list_models())
        self.assertIn("sub/renamed-nvfp4.safetensors", t.list_models())
        # Checkpoint-owned Python is not part of the loader's authority.
        (directory / "modeling_plamo.py").write_text("raise AssertionError('must never import')")
        self.assertEqual(t.model_path("safe"), directory)

    def test_config_inference_has_no_size_or_filename_gate(self):
        for hidden, heads, kv, layers, intermediate, tied in [(1536, 16, 1, 16, 6144, False), (2560, 24, 4, 24, 10240, False), (4096, 32, 4, 32, 16384, False), (5120, 64, 8, 64, 25600, True)]:
            for packed in (False, True):
                config = loader.infer_config(model_header(hidden, heads, kv, layers, intermediate, packed, tied))
                self.assertEqual((config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"], config["num_hidden_layers"], config["intermediate_size"], config["tie_word_embeddings"]), (hidden, heads, kv, layers, intermediate, tied))

    def test_sharded_checkpoint_and_index_escape(self):
        directory = self.root / "LLM" / "shards"
        directory.mkdir()
        header = model_header()
        names = list(header)
        write_header(directory / "part-a.safetensors", {key: header[key] for key in names[:3]})
        write_header(directory / "part-b.safetensors", {key: header[key] for key in names[3:]})
        index = directory / "model.safetensors.index.json"
        mapping = {key: ("part-a.safetensors" if key in names[:3] else "part-b.safetensors") for key in header}
        index.write_text(json.dumps({"weight_map": mapping}))
        self.assertIn("shards", t.list_models())
        self.assertEqual(loader.inspect_checkpoint(directory, self.root / "LLM"), header)
        for invalid in ["../../outside.safetensors", "C:\\outside.safetensors", "\\\\server\\share\\a.safetensors"]:
            index.write_text(json.dumps({"weight_map": {"a": invalid}}))
            with self.assertRaises(ValueError):
                t.model_path("shards")

    def test_nvfp4_cpu_rejects_without_expansion(self):
        import torch
        path = self.root / "LLM" / "model.safetensors"
        write_header(path, model_header(packed=True))
        with patch("safetensors.safe_open", side_effect=AssertionError("must reject before tensor loading")):
            with self.assertRaisesRegex(RuntimeError, "NVFP4のCPU"):
                loader.load_model(path, device=torch.device("cpu"))

    def test_native_nvfp4_adapter_preserves_packed_weights_and_scales(self):
        import torch
        import comfy_kitchen as kitchen
        from unittest.mock import Mock
        tensors = {
            "layer.weight_packed": torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]], dtype=torch.uint8),
            "layer.weight_scale": torch.tensor([[4.0]], dtype=torch.float8_e4m3fn),
            "layer.weight_global_scale": torch.tensor([2.0]),
            "layer.input_global_scale": torch.tensor([8.0]),
        }
        reader = types.SimpleNamespace(get_tensor=lambda name: tensors[name], keys=lambda: tensors.keys())
        linear = Mock()
        factory = Mock(return_value=linear)
        with patch.object(kitchen, "dequantize_nvfp4", side_effect=AssertionError("must remain packed")):
            self.assertIs(loader.load_nvfp4_linear(reader, "layer", factory, torch.device("cpu")), linear)
        factory.assert_called_once_with(16, 1, bias=False, device=torch.device("cpu"))
        state = linear.load_state_dict.call_args.args[0]
        self.assertEqual(state["weight"].dtype, torch.uint8)
        self.assertEqual(state["weight"].shape, (1, 8))
        self.assertEqual(state["input_scale"].item(), 0.125)
        actual = kitchen.dequantize_nvfp4(state["weight"], state["weight_scale_2"], state["weight_scale"], output_type=torch.float32)
        expected = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]]) * 2
        torch.testing.assert_close(actual, expected)
        for invalid in [0.0, float("nan"), -1.0]:
            tensors["layer.weight_global_scale"] = torch.tensor([invalid])
            with self.assertRaises(ValueError):
                loader.load_nvfp4_linear(reader, "layer", factory, torch.device("cpu"))

    def test_dense_checkpoint_dtypes_are_preserved(self):
        import torch
        from safetensors.torch import save_file
        header = model_header(hidden=128, heads=1, kv=1, layers=1, intermediate=128)
        header["model.embed_tokens.weight"]["shape"] = [32, 128]
        header["lm_head.weight"]["shape"] = [32, 128]

        class TinyModel(torch.nn.Module):
            config_class = types.SimpleNamespace

            def __init__(self, config):
                super().__init__()
                self.config = config
                for name, entry in header.items():
                    parent = self
                    parts = name.split(".")
                    for part in parts[:-1]:
                        if part not in parent._modules:
                            parent.add_module(part, torch.nn.Module())
                        parent = parent._modules[part]
                    parent.register_parameter(parts[-1], torch.nn.Parameter(torch.empty(entry["shape"])))

        path = self.root / "LLM" / "dense.safetensors"
        for dtype in [torch.bfloat16, torch.float16, torch.float32]:
            save_file({name: torch.ones(entry["shape"], dtype=dtype) for name, entry in header.items()}, str(path))
            with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", return_value=TinyModel):
                model, tokenizer = loader.load_model(path, device=torch.device("cpu"))
            self.assertEqual({param.dtype for param in model.parameters()}, {dtype})
        with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", return_value=TinyModel), patch("comfy.model_management.free_memory") as reserve:
            loader.load_model(path, device=torch.device("meta"))
        self.assertGreater(reserve.call_args.args[0], 1024 ** 3)
        self.assertEqual(reserve.call_args.args[1], torch.device("meta"))

    def test_safetensors_load_flags_and_stop_contract(self):
        import torch
        from unittest.mock import Mock
        tokenizer = Mock(bos_token_id=1, pad_token_id=3)
        tokenizer.encode.side_effect = lambda s, **kw: list(s.encode("utf-8"))
        tokenizer.convert_tokens_to_ids.side_effect = lambda s: {t.STOP[0]: 16, t.STOP[1]: 1}[s]
        tokenizer.decode.return_value = "訳文"
        model = Mock(device=torch.device("cpu"), config=types.SimpleNamespace(max_position_embeddings=32768))
        model.eval.return_value = model
        model.generate.side_effect = lambda **kw: torch.cat([kw["input_ids"], torch.tensor([[100, 101, 16]])], dim=1)
        with patch.object(loader, "load_model", return_value=(model, tokenizer)) as load:
            self.assertEqual(t.translate_safetensors(self.root, t.prompt_segments("hello", "en", "ja"), "CPU"), "訳文")
        model.to.assert_called_once_with(torch.device("cpu"))
        load.assert_called_once_with(self.root, device=torch.device("cpu"))
        self.assertEqual(model.generate.call_args.kwargs["eos_token_id"], [16, 1])
        tokenizer.decode.assert_called_once_with([100, 101], skip_special_tokens=True)

    def test_unverified_custom_code_is_rejected(self):
        directory = self.root / "LLM" / "untrusted"
        directory.mkdir()
        (directory / "config.json").write_text('{"auto_map":{"AutoConfig":"evil.Config"}}')
        (directory / "model.safetensors").touch()
        with self.assertRaises(ValueError):
            t.model_path("untrusted")
        self.assertNotIn("untrusted", t.list_models())

    def test_context_budget(self):
        self.assertEqual(t.generation_budget(100, 8192), 4096)
        self.assertEqual(t.generation_budget(8100, 8192), 92)
        with self.assertRaises(ValueError):
            t.generation_budget(8192, 8192)

    def test_interrupt_propagates_before_model_loading(self):
        from comfy import model_management
        model_management.interrupt_current_processing(True)
        try:
            with patch.object(loader, "load_model") as load:
                with self.assertRaises(model_management.InterruptProcessingException):
                    t.translate_safetensors(self.root, t.prompt_segments("hello", "en", "ja"), "CPU")
                load.assert_not_called()
        finally:
            model_management.interrupt_current_processing(False)

    def test_gguf_cpu_stop_truncation_and_cleanup(self):
        instance = types.SimpleNamespace(metadata={"general.architecture": "plamo3", "plamo3.context_length": 8192}, tokenize=lambda data, **kw: list(data), token_bos=lambda: 1)
        from unittest.mock import Mock
        instance.close = Mock()
        instance.reset = Mock()
        instance.create_completion = Mock(return_value={"choices": [{"text": "translated", "finish_reason": "stop"}]})
        factory = Mock(return_value=instance)
        module = types.SimpleNamespace(Llama=factory, llama_supports_gpu_offload=lambda: True)
        with patch.dict(sys.modules, {"llama_cpp": module}):
            self.assertEqual(t.translate("hello", "en", "ja", "sub/model.gguf", device="CPU"), "translated")
            self.assertEqual(factory.call_args.kwargs["n_gpu_layers"], 0)
            self.assertEqual(instance.create_completion.call_args.kwargs["stop"], list(t.STOP))
            instance.close.assert_called_once()
            instance.create_completion.return_value["choices"][0]["finish_reason"] = "length"
            with self.assertRaisesRegex(RuntimeError, "打ち切られ"):
                t.translate("hello", "Auto", "en", "sub/model.gguf")
            self.assertEqual(instance.close.call_count, 2)
            self.assertEqual(factory.call_args.kwargs["n_gpu_layers"], -1)
            self.assertTrue(factory.call_args.kwargs["offload_kqv"])

    def test_device_validation_and_gpu_unavailable(self):
        from unittest.mock import Mock
        factory = Mock()
        module = types.SimpleNamespace(Llama=factory, llama_supports_gpu_offload=lambda: False)
        with patch.dict(sys.modules, {"llama_cpp": module}):
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                t.translate("hello", "Auto", "en", "sub/model.gguf")
            factory.assert_not_called()
        with self.assertRaises(ValueError):
            t.translate("hello", "Auto", "en", "sub/model.gguf", device="invalid")

    def test_missing_dependency_is_specific(self):
        with patch.dict(sys.modules, {"llama_cpp": None}), patch.object(t.setup_gguf.metadata, "version", return_value="0.3.38"), self.assertRaisesRegex(RuntimeError, "llama-cpp-python"):
            t.translate("hello", "Auto", "en", "sub/model.gguf")

    def test_gguf_keep_alive_reuses_replaces_and_releases(self):
        from unittest.mock import Mock
        def make_model(**kwargs):
            return Mock(metadata={"general.architecture": "plamo3"},
                        tokenize=lambda data, **kw: list(data), token_bos=lambda: 1,
                        create_completion=Mock(return_value={"choices": [{"text": "translated", "finish_reason": "stop"}]}))
        factory = Mock(side_effect=make_model)
        module = types.SimpleNamespace(Llama=factory, llama_supports_gpu_offload=lambda: True)
        with patch.dict(sys.modules, {"llama_cpp": module}):
            for text in ("hello", "another sentence"):
                self.assertEqual(t.translate(text, "en", "ja", "sub/model.gguf", device="CPU", keep_alive=30000), "translated")
            self.assertEqual(factory.call_count, 1)
            first = t.MODEL_CACHE.resource
            first.close.assert_not_called()
            self.file.write_bytes(b"GGUFchanged")
            t.translate("hello", "en", "ja", "sub/model.gguf", device="CPU", keep_alive=30000)
            first.close.assert_called_once()
            self.assertEqual(factory.call_count, 2)
            retained = t.MODEL_CACHE.resource
            retained.create_completion.side_effect = RuntimeError("failed")
            with self.assertRaisesRegex(RuntimeError, "failed"):
                t.translate("hello", "en", "ja", "sub/model.gguf", device="CPU", keep_alive=30000)
            retained.close.assert_called_once()
            self.assertIsNone(t.MODEL_CACHE.resource)

    def test_safetensors_keep_alive_reuses_model_and_tokenizer(self):
        import torch
        from unittest.mock import Mock
        tokenizer = Mock(bos_token_id=1, pad_token_id=3)
        tokenizer.encode.side_effect = lambda s, **kw: list(s.encode("utf-8"))
        tokenizer.convert_tokens_to_ids.return_value = 16
        tokenizer.decode.return_value = "translated"
        model = Mock(device=torch.device("cpu"), config=types.SimpleNamespace(max_position_embeddings=32768))
        model.generate.side_effect = lambda **kw: torch.cat([kw["input_ids"], torch.tensor([[100, 16]])], dim=1)
        with patch.object(loader, "load_model", return_value=(model, tokenizer)) as load:
            for text in ("hello", "another sentence"):
                self.assertEqual(t.translate_safetensors(self.file, t.prompt_segments(text, "en", "ja"), "CPU", 30000), "translated")
            load.assert_called_once()
            self.assertEqual(model.generate.call_count, 2)
            self.assertIs(t.MODEL_CACHE.resource[0], model)
            t.MODEL_CACHE.clear()
            self.assertIsNone(t.MODEL_CACHE.resource)

    def test_keep_alive_validation(self):
        for value in (-1, 1.5, True, "30000", 2147483648):
            with self.subTest(value=value), self.assertRaises(ValueError):
                t.translate("hello", "en", "ja", "sub/model.gguf", keep_alive=value)


if __name__ == "__main__":
    unittest.main()
