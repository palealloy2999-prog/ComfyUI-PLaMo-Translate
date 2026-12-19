"""Pinned PFN model shared by manual setup and translation."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import stat

if __package__:
    from . import downloads
else:
    import downloads


DEFAULT = "PLaMo 3 Q4_K_M（未配置時に自動ダウンロード・573 MB）"
NAME = "plamo-3-translate-0.8b-Q4_K_M.gguf"
SIZE = 573126848
SHA256 = "70891ec70dc7ab4205745a38307867c2881b99239f20327927633abfe4bc9ec6"
URL = ("https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/resolve/"
       "437115d67f543bcf630eac1cdc0735f8cdee4b2e/" + NAME)


def local_name(models):
    return next((item for item in models if Path(item).name == NAME), NAME)


def traversable_directory(path):
    try:
        info = path.lstat()
    except OSError:
        return False
    # Python 3.10/3.11 lack Path.is_junction(). Skip Windows reparse points too.
    return not (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def ensure_local(models_dir, interrupt):
    root = (Path(models_dir) / "LLM").resolve()
    matches = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if traversable_directory(Path(directory) / d)]
        if NAME in files:
            matches.append((Path(directory) / NAME).relative_to(root).as_posix())
    if not matches:
        download(models_dir, interrupt)
        return root / NAME
    path = root / min(matches)
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"モデルのリンクまたはファイルを確認してください: {path}")
    info = path.stat()
    verify(path, info.st_size, info.st_mtime_ns, info.st_ctime_ns, interrupt)
    return path


@lru_cache(maxsize=4)
def verify(path, size, mtime_ns, ctime_ns, interrupt):
    digest = hashlib.sha256()
    if size == SIZE:
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                interrupt()
                digest.update(block)
    if size != SIZE or digest.hexdigest() != SHA256:
        raise ValueError(f"公式Q4_K_Mと一致しません。ファイルを確認してください: {path}")


def download(models_dir, interrupt):
    base = Path(models_dir).resolve()
    root = base / "LLM"
    if root.resolve() != root or os.path.lexists(root / NAME):
        raise ValueError("models/LLM のリンクまたは既存の同名ファイルを確認してください。")
    root.mkdir(parents=True, exist_ok=True)
    downloads.save(root, NAME, SIZE, SHA256, downloads.chunks(URL, SIZE), interrupt)
