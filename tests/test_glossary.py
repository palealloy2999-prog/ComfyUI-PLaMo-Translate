import asyncio
import hashlib
import importlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_translation as fixtures


g = importlib.import_module(fixtures.spec.name + ".glossary")
node = fixtures.package.PLaMoGlossaryFile


class GlossaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "input"
        self.input.mkdir()
        self.directory = patch.object(g, "GLOSSARY_DIRECTORY", self.input)
        self.directory.start()

    def tearDown(self):
        self.directory.stop()
        self.temp.cleanup()

    def write(self, name, text, encoding="utf-8"):
        path = self.input / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode(encoding))
        return path

    def test_registration_and_workflow_contract(self):
        extension = asyncio.run(fixtures.package.comfy_entrypoint())
        self.assertEqual(asyncio.run(extension.get_node_list()), [fixtures.node, node, fixtures.package.PLaMoGlossaryEditor])
        node.VALIDATE_CLASS()
        schema = node.define_schema()
        self.assertEqual(schema.node_id, "PalealloyPLaMoGlossaryFile")
        self.assertFalse(schema.is_output_node)
        self.assertEqual([value.id for value in schema.inputs], ["file_path", "encoding", "skip_header"])
        self.assertEqual([value.default for value in schema.inputs], ["", "Auto", False])
        self.assertEqual([value.id for value in schema.outputs], ["glossary"])
        path = self.write("辞書/用語集.csv", "管理画面,dashboard\n会議,meeting\n")
        result = node.execute(path.relative_to(self.input).as_posix())
        self.assertEqual(result.result, ("管理画面,dashboard\n会議,meeting",))
        self.assertIsNone(result.ui)

    def test_csv_first_comma_header_and_blank_rows(self):
        self.write("terms.CSV", '\nsource,target\n 管理画面 , dashboard \n\n会議,meeting, conference\n')
        self.assertEqual(node.execute("terms.CSV", skip_header=True).result, ("管理画面,dashboard\n会議,meeting, conference",))
        self.assertEqual(fixtures.t.parse_glossary(node.execute("terms.CSV").result[0])[0], ("source", "target"))

    def test_txt_preserves_existing_first_comma_format(self):
        self.write("terms.txt", "\r\n原語,訳語\r\n 管理画面 , dashboard \r\n会議,meeting,conference\r\n\t\r\n")
        self.assertEqual(node.execute("terms.txt", skip_header=True).result, ("管理画面,dashboard\n会議,meeting,conference",))
        self.assertEqual(fixtures.t.parse_glossary(node.execute("terms.txt").result[0])[0], ("原語", "訳語"))

    def test_csv_keeps_unquoted_target_commas_and_trailing_commas(self):
        original = '表情,expression,\n動作,action, gesture\n会議,meeting, conference,\n'
        path = self.write("terms.csv", original)
        result = node.execute(path.relative_to(self.input).as_posix()).result[0]
        self.assertEqual(result, "表情,expression,\n動作,action, gesture\n会議,meeting, conference,")
        self.assertEqual(fixtures.t.parse_glossary(result), [
            ("表情", "expression,"), ("動作", "action, gesture"), ("会議", "meeting, conference,"),
        ])
        self.assertEqual(path.read_bytes(), original.encode("utf-8"))

    def test_one_source_maps_to_the_entire_six_word_translation(self):
        translated = "翻訳1_1,翻訳1_2,翻訳1_3,翻訳1_4,翻訳1_5,翻訳1_6,"
        original = f"入力,{translated}\r\n別の入力,別の訳文\r\n"
        for extension in ("csv", "txt"):
            with self.subTest(extension=extension):
                path = self.write(f"terms.{extension}", original)
                glossary = node.execute(path.relative_to(self.input).as_posix()).result[0]
                self.assertEqual(fixtures.t.parse_glossary(glossary), [("入力", translated), ("別の入力", "別の訳文")])
                prompt = fixtures.t.prompt_segments("入力", "ja", "en", glossary)
                terms = prompt[prompt.index((True, "<|plamo:tag|>glossary")) + 1:]
                self.assertEqual(terms[:4], [(True, "<|plamo:index|>"), (False, "入力"), (True, "<|plamo:item|>"), (False, translated)])
                self.assertEqual(path.read_bytes(), original.encode("utf-8"))

    def test_quotes_are_literal_and_do_not_join_lines(self):
        text = '入力,"翻訳1,翻訳2,"\n次の入力,"閉じていない引用\n'
        for extension in ("csv", "txt"):
            with self.subTest(extension=extension):
                path = self.write(f"terms.{extension}", text)
                self.assertEqual(fixtures.t.parse_glossary(node.execute(path.relative_to(self.input).as_posix()).result[0]), [
                    ("入力", '"翻訳1,翻訳2,"'), ("次の入力", '"閉じていない引用'),
                ])

    def test_encodings_and_bom(self):
        for encoding, selected in [("utf-8", "Auto"), ("utf-8-sig", "Auto"), ("cp932", "Auto"), ("utf-16", "Auto"), ("utf-8-sig", "UTF-8"), ("cp932", "CP932"), ("utf-16", "UTF-16")]:
            with self.subTest(encoding=encoding, selected=selected):
                self.write("terms.csv", "会議,meeting", encoding)
                self.assertEqual(node.execute("terms.csv", selected).result, ("会議,meeting",))
        (self.input / "terms.csv").write_bytes(b"\xfe\xff" + "会議,meeting".encode("utf-16-be"))
        self.assertEqual(node.execute("terms.csv").result, ("会議,meeting",))

    def test_invalid_encoding_and_binary_data_fail_clearly(self):
        path = self.write("terms.csv", "会議,meeting", "cp932")
        with self.assertRaisesRegex(ValueError, "デコード"):
            node.execute("terms.csv", "UTF-8")
        with self.assertRaisesRegex(ValueError, "文字コード"):
            node.execute("terms.csv", "untrusted-codec")
        path.write_bytes(b"term,translation\x00")
        with self.assertRaisesRegex(ValueError, "NUL"):
            node.execute("terms.csv")

    def test_invalid_glossary_is_rejected_without_partial_output(self):
        for text, error in [
            ('valid,translation\nmissing-separator', "2行目"),
            ('source,"multi\nline"', "2行目"),
            ('source,translation\nsource,duplicate', "重複"),
            (',target', "形式"), ('source,', "形式"), (',', "形式"),
        ]:
            with self.subTest(text=text):
                self.write("terms.csv", text)
                with self.assertRaisesRegex(ValueError, error):
                    node.execute("terms.csv")
        self.write("terms.txt", "source,translation\ninvalid")
        with self.assertRaisesRegex(ValueError, "2行目"):
            node.execute("terms.txt")

    def test_empty_path_and_empty_files(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError("no file selected")):
            self.assertEqual(node.execute(" \t ").result, ("",))
            self.assertEqual(node.fingerprint_inputs(""), "empty")
        for text in ("", " \n\r\n\t"):
            for name in ("empty.txt", "empty.csv"):
                self.write(name, text)
                self.assertEqual(node.execute(name).result, ("",))

    def test_dropdown_lists_only_glossary_files_and_blocks_outside_paths(self):
        self.write("sub/日本語.csv", "会議,meeting")
        self.write("other.TXT", "管理画面,dashboard")
        self.write("ignored.md", "source,target")
        (self.input / "folder.csv").mkdir()
        expected = ["other.TXT", "sub/日本語.csv"]
        self.assertEqual(g.list_glossaries(), expected)
        self.assertEqual(node.define_schema().inputs[0].options, [""] + expected)
        self.assertEqual(node.execute("sub/日本語.csv").result, ("会議,meeting",))
        external = self.root / "external.txt"
        external.write_text("source,target", encoding="utf-8")
        for value in (str(external), "../external.txt", "sub/../../external.txt", "missing.csv", "file.csv\x00", "C:relative.csv", "\\root-relative.csv", "ignored.md", "folder.csv"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                node.execute(value)
        self.write("new.csv", "source,target")
        self.assertIn("new.csv", node.define_schema().inputs[0].options)
        (self.input / "new.csv").unlink()
        self.assertNotIn("new.csv", node.define_schema().inputs[0].options)

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_relative_junction_escape_is_rejected(self):
        import _winapi
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "terms.csv").write_text("source,target", encoding="utf-8")
        junction = self.input / "junction"
        _winapi.CreateJunction(str(outside), str(junction))
        try:
            with self.assertRaisesRegex(ValueError, "glossaryフォルダーの外"):
                node.execute("junction/terms.csv")
            self.assertNotIn("junction/terms.csv", g.list_glossaries())
        finally:
            junction.rmdir()

    def test_fingerprint_detects_content_change_even_with_same_size_and_mtime(self):
        path = self.write("terms.csv", "source,target")
        original = path.stat()
        first = node.fingerprint_inputs("terms.csv")
        self.assertEqual(first, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(first, node.fingerprint_inputs("terms.csv"))
        path.write_text("source,change", encoding="utf-8")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        self.assertEqual(path.stat().st_size, original.st_size)
        self.assertNotEqual(first, node.fingerprint_inputs("terms.csv"))
        path.unlink()
        with self.assertRaises(ValueError):
            node.fingerprint_inputs("terms.csv")


if __name__ == "__main__":
    unittest.main()
