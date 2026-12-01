import json
from pathlib import Path
import re

from tokenizers import Tokenizer, models


class PLaMoTokenizer:
    bos_token_id = 1
    eos_token_id = 1
    pad_token_id = 3
    _control = re.compile(r"(<\|plamo:[^|\s]{0,64}\|>)")
    _boundaries = re.compile(r"((.)\2{3,}| {2,}|\uee00)")

    def __init__(self, vocab_file):
        self.vocab = [json.loads(line) for line in Path(vocab_file).read_text(encoding="utf-8").splitlines()]
        self.token_ids = {row[0]: index for index, row in enumerate(self.vocab)}
        self.special = {row[0]: index for index, row in enumerate(self.vocab) if row[2] in ("CONTROL", "UNKNOWN")}
        self.byte_ids = {int(row[0][3:5], 16): index for index, row in enumerate(self.vocab) if row[2] == "BYTE"}
        # The official DP uses integer scores and longest-prefix tie breaking.
        # Reversing pieces/input gives Unigram the same direction and tie order.
        # Unigram sets its unknown score to min_score - 10, matching -10000000.
        pieces = [(row[0][::-1], float(round(row[1] * 10000)) if row[2] == "NORMAL" else -9999990.0) for row in self.vocab]
        self.engine = Tokenizer(models.Unigram(pieces, unk_id=0, byte_fallback=False))

    def encode(self, text, add_special_tokens=False):
        ids = [self.bos_token_id] if add_special_tokens else []
        for part in self._control.split(text):
            if part in self.special:
                ids.append(self.special[part])
                continue
            offset = 0
            segments = []
            for match in self._boundaries.finditer(part):
                segments.extend([part[offset:match.start()], match.group()])
                offset = match.end()
            segments.append(part[offset:])
            for segment in segments:
                if not segment or segment == "\uee00":
                    continue
                reverse = segment[::-1]
                encoded = self.engine.encode(reverse, add_special_tokens=False)
                for token_id, (start, end) in reversed(list(zip(encoded.ids, encoded.offsets))):
                    if token_id == 0:
                        ids.extend(self.byte_ids[byte] for byte in reverse[start:end][::-1].encode("utf-8"))
                    else:
                        ids.append(token_id)
        return ids

    def convert_tokens_to_ids(self, token):
        return self.token_ids.get(token, 0)

    def decode(self, ids, skip_special_tokens=True):
        parts = []
        for token_id in ids:
            if skip_special_tokens and token_id in (0, 1, 3, 16):
                continue
            token, _, kind = self.vocab[token_id]
            parts.append(bytes([int(token[3:5], 16)]) if kind == "BYTE" else token.encode("utf-8"))
        return b"".join(parts).decode("utf-8", errors="replace")
