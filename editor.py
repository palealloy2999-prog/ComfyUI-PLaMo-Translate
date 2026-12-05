"""Explicit file operations for the glossary editor, restricted to glossary/."""

import os
from pathlib import Path, PureWindowsPath
import tempfile
from urllib.parse import urlsplit

from aiohttp import web

from . import glossary


BASE = "/palealloy/plamo/glossary"


def load_editor(file_path, encoding="Auto"):
    if not isinstance(file_path, str) or not isinstance(encoding, str):
        raise ValueError("ファイル名と文字コードを確認してください。")
    path = glossary.glossary_path(file_path)
    if path is None:
        raise ValueError("読み込むファイルを選択してください。")
    text = glossary.decode_glossary(path.read_bytes(), encoding)
    if "\x00" in text:
        raise ValueError("文字コードを確認してください。NUL文字は使用できません。")
    return text


def save_editor(filename, text):
    if not isinstance(filename, str) or not isinstance(text, str) or "\x00" in filename + text:
        raise ValueError("ファイル名と編集内容を確認してください。")
    filename = filename.strip()
    windows = PureWindowsPath(filename)
    if not filename or windows.drive or windows.root or Path(filename).is_absolute() or ":" in filename:
        raise ValueError("glossary内のファイル名を入力してください。")
    if not Path(filename).suffix:
        filename += ".csv"
    root = glossary.GLOSSARY_DIRECTORY.resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in (".csv", ".txt"):
        raise ValueError("glossary内の.csvまたは.txtを指定してください。")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path.relative_to(root).as_posix()


def register_routes():
    from server import PromptServer

    instance = getattr(PromptServer, "instance", None)
    if instance is None or any(route.path == BASE + "/read" for route in instance.routes):
        return

    async def body(request):
        instance.user_manager.get_request_user_id(request)
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            raise web.HTTPForbidden()
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        value = await request.json()
        if not isinstance(value, dict):
            raise ValueError("入力形式を確認してください。")
        return value

    async def handle(request, operation):
        try:
            data = await body(request)
            return web.json_response(operation(data), headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})
        except (ValueError, TypeError, KeyError, OSError):
            return web.json_response({"error": "ファイル名・内容・文字コード・アクセス権を確認してください。"}, status=400)

    @instance.routes.post(BASE + "/read")
    async def read(request):
        return await handle(request, lambda data: {"text": load_editor(data["file_path"], data.get("encoding", "Auto"))})

    @instance.routes.post(BASE + "/save")
    async def save(request):
        def operation(data):
            filename = save_editor(data["filename"], data["text"])
            return {"filename": filename, "files": glossary.list_glossaries()}
        return await handle(request, operation)
