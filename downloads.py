"""HTTPS transfers for fixed, digest-pinned assets."""
import hashlib
from http.client import HTTPSConnection
import os
from pathlib import Path
import ssl
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from tqdm import tqdm


def chunks(url, size, *, github=False):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    for _ in range(4):
        target = urlsplit(url)
        host = target.hostname or ""
        if target.scheme != "https" or target.netloc != host or not (
            host in ("github.com", "release-assets.githubusercontent.com") if github else
            host in ("huggingface.co", "cas-bridge.xethub.hf.co", "cdn-lfs.hf.co")
            or host.endswith(".cdn.hf.co")
        ):
            raise RuntimeError("許可されていないファイル配布先です。")
        connection = HTTPSConnection(host, timeout=60, context=context)
        try:
            connection.request("GET", target.path + ("?" + target.query if target.query else ""))
            with connection.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    url = response.getheader("Location", "")
                    continue
                if response.status != 200 or response.length not in (None, size):
                    raise RuntimeError(f"ファイル取得に失敗しました (HTTP {response.status})。")
                while block := response.read(1024 * 1024):
                    yield block
                return
        finally:
            connection.close()
    raise RuntimeError("ファイル取得先のリダイレクトが多すぎます。")


def save(root, name, size, sha256, blocks, interrupt):
    interrupt()
    temp = NamedTemporaryFile(dir=root, suffix=".part", delete=False)
    try:
        digest = hashlib.sha256()
        with temp, tqdm(total=size, unit="B", unit_scale=True, desc=name) as progress:
            for block in blocks:
                interrupt()
                if temp.tell() + len(block) > size:
                    raise ValueError("ファイルのサイズが上限を超えました。")
                temp.write(block)
                digest.update(block)
                progress.update(len(block))
            if temp.tell() != size or digest.hexdigest() != sha256:
                raise ValueError("ファイルのダウンロードが不完全か、SHA-256が一致しません。")
        interrupt()
        # Publish atomically without replacing another process's file.
        if os.name == "nt":
            os.rename(temp.name, root / name)
        else:
            os.link(temp.name, root / name)
    finally:
        Path(temp.name).unlink(missing_ok=True)
