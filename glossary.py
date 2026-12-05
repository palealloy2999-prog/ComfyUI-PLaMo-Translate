"""Read glossary files at execution time without storing their text in workflows."""

import hashlib
import os
from pathlib import Path, PureWindowsPath

from .translation import check_interrupt, parse_glossary, traversable_directory


ENCODINGS = {"UTF-8": "utf-8-sig", "CP932": "cp932", "UTF-16": "utf-16"}
GLOSSARY_DIRECTORY = Path(__file__).resolve().parent / "glossary"


def list_glossaries():
    files = []
    if GLOSSARY_DIRECTORY.is_dir():
        for directory, dirs, names in os.walk(GLOSSARY_DIRECTORY, followlinks=False):
            dirs[:] = [name for name in dirs if traversable_directory(Path(directory) / name)]
            for name in names:
                identifier = (Path(directory) / name).relative_to(GLOSSARY_DIRECTORY).as_posix()
                try:
                    glossary_path(identifier)
                except (ValueError, OSError):
                    continue
                files.append(identifier)
    return sorted(files)


def glossary_path(file_path):
    value = file_path.strip()
    if not value:
        return None
    if "\x00" in value:
        raise ValueError("用語集のパスにNUL文字は使用できません。")
    windows = PureWindowsPath(value)
    if Path(value).is_absolute() or windows.drive or windows.root:
        raise ValueError("glossaryフォルダー内のファイルを選択してください。")
    root = GLOSSARY_DIRECTORY.resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("glossaryフォルダーの外は参照できません。")
    if path.suffix.lower() not in (".csv", ".txt") or ":" in path.name:
        raise ValueError("用語集には.csvまたは.txtファイルを指定してください。")
    if not path.is_file():
        raise ValueError("用語集ファイルが見つかりません。パスを確認してください。")
    return path


def glossary_fingerprint(file_path):
    path = glossary_path(file_path)
    if path is None:
        return "empty"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            check_interrupt()
            digest.update(chunk)
    return digest.hexdigest()


def decode_glossary(data, encoding):
    if encoding != "Auto":
        if encoding not in ENCODINGS:
            raise ValueError("文字コードはAuto、UTF-8、CP932、UTF-16から選択してください。")
        return data.decode(ENCODINGS[encoding])
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp932")


def read_glossary(file_path, encoding="Auto", skip_header=False):
    path = glossary_path(file_path)
    if path is None:
        return ""
    check_interrupt()
    try:
        text = decode_glossary(path.read_bytes(), encoding)
    except UnicodeError as error:
        raise ValueError("用語集をデコードできません。文字コードを確認してください。") from error
    if "\x00" in text:
        raise ValueError("用語集にNUL文字が含まれています。文字コードと内容を確認してください。")
    if skip_header:
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line.strip():
                del lines[index]
                break
        text = "\n".join(lines)
    return "\n".join(f"{source},{target}" for source, target in parse_glossary(text))
