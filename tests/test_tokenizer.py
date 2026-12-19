import importlib.util
from pathlib import Path
import random
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plamo_tokenizer_test", ROOT / "plamo" / "safetensors" / "tokenizer.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = module.PLaMoTokenizer(ROOT / "plamo_support/tokenizer.jsonl")

    def test_controls_and_byte_fallback(self):
        tokenizer = self.tokenizer
        self.assertEqual(tokenizer.encode("<|plamo:bos|><|plamo:tag|>"), [1, 16])
        self.assertEqual(tokenizer.encode("", add_special_tokens=True), [1])
        self.assertEqual(tokenizer.encode("\uee00"), [])
        text = "\U0010ffff\U0010fffe"
        self.assertEqual(tokenizer.encode(text), [tokenizer.byte_ids[b] for b in text.encode("utf-8")])
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.decode([0, 1, 3, 16]), "")

    @unittest.skipUnless(importlib.util.find_spec("numba"), "Official reference requires optional numba")
    def test_matches_official_token_ids(self):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        support = ROOT / "plamo_support"
        reference_class = get_class_from_dynamic_module("tokenization_plamo.Plamo3Tokenizer", str(support), local_files_only=True)
        reference = reference_class(vocab_file=str(support / "tokenizer.jsonl"), eos_token="<|plamo:bos|>", additional_special_tokens=["<|plamo:tag|>"], break_around_consecutive_spaces_threshold=2, break_around_repeated_chars_threshold=4)
        cases = ["", "hello world", "会議は来週の月曜日に変更されました。", " \t\n  ", "aaaa bbbb     cccc", "<0x41>", "\uee00abc", "😀🫠𠮷", "<|plamo:unknown_control|>", "abc<|plamo:tag|>input<|plamo:msg|>日本語"]
        rng = random.Random(42)
        normal = [row[0] for row in self.tokenizer.vocab if row[2] == "NORMAL"]
        cases.extend("".join(rng.choices(normal, k=rng.randint(1, 18))) for _ in range(1000))
        cases.extend("".join(chr(rng.choice([rng.randint(0x20, 0xD7FF), rng.randint(0xE000, 0x10FFFF)])) for _ in range(20)) for _ in range(100))
        for index, text in enumerate(cases):
            with self.subTest(case=index):
                expected = reference.encode(text, add_special_tokens=False)
                self.assertEqual(self.tokenizer.encode(text), expected)
                self.assertEqual(self.tokenizer.decode(expected), reference.decode(expected, skip_special_tokens=True))


if __name__ == "__main__":
    unittest.main()
