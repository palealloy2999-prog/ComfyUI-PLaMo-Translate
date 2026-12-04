"""Plan translations while keeping H3 markup and quoted text verbatim."""

from dataclasses import dataclass
import re


DIALOGUE = re.compile(r"<b>\[([^\]\r\n\x00]*)\]((?:(?!<b>|</b>).)*)</b>", re.DOTALL)
LABELS = {"english": "en", "japanese": "ja", "japanease": "ja"}


@dataclass(frozen=True)
class Segment:
    text: str
    source: str = "Auto"
    target: str | None = None


def quoted_ranges(text):
    marks = []
    escaped = False
    for index, char in enumerate(text):
        if char == '"' and not escaped:
            marks.append(index)
        escaped = not escaped if char == "\\" else False
    return [(marks[i], marks[i + 1] + 1) for i in range(0, len(marks) - 1, 2)]


def unquoted_parts(text, quotes, start, end):
    position = start
    for left, right in quotes:
        if right <= start:
            continue
        if left >= end:
            break
        yield False, text[position:left]
        yield True, text[left:right]
        position = right
    yield False, text[position:end]


def dialogue_language(text):
    letters = [char for char in text if char.isalpha()]
    if letters and all(char.isascii() for char in letters):
        return "en"
    kana = lambda char: "\u3041" <= char <= "\u3096" or "\u30a1" <= char <= "\u30fa" or "\uff66" <= char <= "\uff9d"
    if any(kana(char) for char in letters) and all(kana(char) or "\u3400" <= char <= "\u9fff" or char in "々〆ヵヶー" for char in letters):
        return "ja"
    return "Auto"


def translation_segments(text, source, target, languages):
    quotes = quoted_ranges(text)
    masked = list(text)
    for left, right in quotes:
        masked[left:right] = "\x00" * (right - left)
    blocks = list(DIALOGUE.finditer("".join(masked)))
    if not quotes and not blocks:
        return None  # Preserve the existing whole-input translation path.
    segments = []

    def literal(value):
        if value:
            segments.append(Segment(value))

    def translatable(start, end, input_language, output_language):
        for protected, value in unquoted_parts(text, quotes, start, end):
            if protected or not value.strip():
                literal(value)
                continue
            left = len(value) - len(value.lstrip())
            right = len(value.rstrip())
            literal(value[:left])
            segments.append(Segment(value[left:right], input_language, output_language))
            literal(value[right:])

    position = 0
    for block in blocks:
        translatable(position, block.start(), source, target)
        label = text[block.start(1):block.end(1)].strip().casefold()
        output_language = LABELS.get(label, label)
        body = text[block.start(2):block.end(2)]
        unquoted = "".join(value for protected, value in unquoted_parts(text, quotes, block.start(2), block.end(2)) if not protected)
        input_language = dialogue_language(unquoted)
        if output_language not in languages or not body.strip() or input_language == output_language:
            literal(text[block.start():block.end()])
        else:
            literal(text[block.start():block.start(2)])
            translatable(block.start(2), block.end(2), input_language, output_language)
            literal(text[block.end(2):block.end()])
        position = block.end()
    translatable(position, len(text), source, target)
    return segments
