import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import test_glossary as fixtures


e = importlib.import_module(fixtures.fixtures.spec.name + ".plamo.editor")
node = fixtures.fixtures.package.PLaMoGlossaryEditor


class EditorTests(unittest.TestCase):
    setUp = fixtures.GlossaryTests.setUp
    tearDown = fixtures.GlossaryTests.tearDown
    write = fixtures.GlossaryTests.write

    def test_editor_contract_and_output_use_unsaved_text_only(self):
        node.VALIDATE_CLASS()
        schema = node.define_schema()
        self.assertEqual([value.id for value in schema.inputs], ["file_path", "encoding", "filename", "text"])
        self.assertEqual([value.id for value in schema.outputs], ["glossary"])
        with patch.object(Path, "read_bytes", side_effect=AssertionError("must use current editor text")), patch.object(e, "save_editor", side_effect=AssertionError("Queue cannot save files")):
            self.assertEqual(node.execute("入力,one,two,three,four,five,six,", file_path="deleted.csv").result,
                             ("入力,one,two,three,four,five,six,",))
            self.assertEqual(node.execute("").result, ("",))
            self.assertTrue(node.validate_inputs("deleted.csv"))
        self.assertEqual(node.execute("invalid\n入力,\n入力,valid,").result, ("invalid\n入力,\n入力,valid,",))

    def test_load_preserves_raw_draft_text_and_cp932(self):
        text = '見出し\r\n入力,"draft,\r\n'
        path = self.write("original.txt", text, "cp932")
        self.assertEqual(e.load_editor("original.txt"), text)
        self.assertEqual(path.read_bytes(), text.encode("cp932"))

    def test_save_extension_utf8_overwrite_and_failure_preserves_original(self):
        text = "入力,one,two,\r\n未完成の行"
        self.assertEqual(e.save_editor("new", text), "new.csv")
        self.assertEqual((self.input / "new.csv").read_bytes(), text.encode("utf-8"))
        e.save_editor("new.csv", "更新,changed")
        self.assertEqual(e.load_editor("new.csv"), "更新,changed")
        e.save_editor("sub/file.txt", text)
        self.assertEqual(e.load_editor("sub/file.txt"), text)
        with patch.object(e.os, "replace", side_effect=OSError("simulated failure")), self.assertRaises(OSError):
            e.save_editor("new.csv", "lost")
        self.assertEqual(e.load_editor("new.csv"), "更新,changed")
        self.assertEqual(sorted(path.name for path in self.input.iterdir()), ["new.csv", "sub"])

    def test_save_rejects_escape_and_unsupported_files(self):
        for name in ("../outside.csv", "C:\\outside.csv", "C:outside.csv", "\\outside.csv", str(self.root / "outside.csv"), "script.py", "file.csv:stream.csv", "nul\x00.csv", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                e.save_editor(name, "source,target")
        self.assertEqual(list(self.input.iterdir()), [])

    @unittest.skipUnless(__import__("os").name == "nt", "Windows junctions")
    def test_save_rejects_junction_escape(self):
        import _winapi
        outside = self.root / "outside"
        outside.mkdir()
        junction = self.input / "link"
        _winapi.CreateJunction(str(outside), str(junction))
        try:
            with self.assertRaises(ValueError):
                e.save_editor("link/out.csv", "source,target")
            self.assertEqual(list(outside.iterdir()), [])
        finally:
            junction.rmdir()

    def test_http_read_save_boundaries_and_duplicate_registration(self):
        import server

        async def run():
            routes = web.RouteTableDef()
            user = SimpleNamespace(get_request_user_id=lambda request: "test")
            instance = SimpleNamespace(routes=routes, user_manager=user)
            with patch.object(server.PromptServer, "instance", instance, create=True):
                e.register_routes()
                e.register_routes()
            self.assertEqual(len(routes), 2)
            app = web.Application(client_max_size=1024)
            app.add_routes(routes)
            async with TestClient(TestServer(app)) as client:
                response = await client.post(e.BASE + "/save", json={"filename": "terms", "text": "入力,one,two,"})
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.json(), {"filename": "terms.csv", "files": ["terms.csv"]})
                response = await client.post(e.BASE + "/read", json={"file_path": "terms.csv"})
                self.assertEqual(await response.json(), {"text": "入力,one,two,"})
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                for suffix, payload in (("read", {"file_path": "../outside.txt"}), ("read", {"file_path": 123}), ("save", {"filename": "../outside.csv", "text": "bad"}), ("save", {"filename": "bad.py", "text": "bad"}), ("save", {"filename": "bad", "text": []})):
                    response = await client.post(e.BASE + "/" + suffix, json=payload)
                    self.assertEqual(response.status, 400)
                response = await client.post(e.BASE + "/save", json={"filename": "evil", "text": "bad"}, headers={"Origin": "https://evil.example"})
                self.assertEqual(response.status, 403)
                response = await client.post(e.BASE + "/save", json={"filename": "evil", "text": "bad"}, headers={"Sec-Fetch-Site": "cross-site"})
                self.assertEqual(response.status, 403)
                response = await client.post(e.BASE + "/save", data="not-json")
                self.assertEqual(response.status, 415)
                response = await client.post(e.BASE + "/save", json={"filename": "large", "text": "x" * 2048})
                self.assertEqual(response.status, 413)
                with patch.object(user, "get_request_user_id", side_effect=web.HTTPForbidden()):
                    response = await client.post(e.BASE + "/save", json={"filename": "denied", "text": "bad"})
                    self.assertEqual(response.status, 403)
            self.assertEqual([path.name for path in self.input.iterdir()], ["terms.csv"])
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
