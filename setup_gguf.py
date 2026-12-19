"""Run once with ComfyUI's Python while ComfyUI is stopped."""
import argparse
import hashlib
from pathlib import Path
from importlib import metadata
import subprocess
import sys
import sysconfig


# Official llama-cpp-python Windows x64 releases. CUDA and CPU ship separately.
WHEELS = {
    "cpu": (9728232, "0.3.38", "8c6a06b7128cd9dff06e9c3d918e6a7a7f95b39554a1bec12e84537df9a4bdf4"),
    "cu124": (593731243, "0.3.37", "7081c0ad7b4a2b63c7e62e6f144d464401352d9adec69c4a63182c1dded8a2ba"),
    "cu125": (593731054, "0.3.37", "42f6cbec0c27b46762dd24634e3f21d57c336e83018dec22181d22e50439ce9f"),
    "cu130": (261065545, "0.3.37", "f69bfa0cc23bcdf7ff1f3381c4b92d91667cb1b546a5312d939241426c150522"),
    "cu132": (261129399, "0.3.37", "ba1afbd5b7f5010cdb4c3312a504eac7e562b7aae34c8d16c4f5b7e1d761ecab"),
}


def select_backend(cuda):
    if not cuda:
        return "cpu"
    major, minor = map(int, cuda.split(".")[:2])
    for version in ((13, 2), (13, 0), (12, 5), (12, 4)):
        if major == version[0] and minor >= version[1]:
            return "cu%d%d" % version
    raise RuntimeError(f"CUDA {cuda} 用の対応wheelがありません。CPU版は --cpu で指定できます。")


def wheel_url(backend):
    _, version, digest = WHEELS[backend]
    tag = "v" + version + ("" if backend == "cpu" else "-" + backend)
    return (f"https://github.com/abetlen/llama-cpp-python/releases/download/{tag}/"
            f"llama_cpp_python-{version}-py3-none-win_amd64.whl#sha256={digest}")


WHEELHOUSE = Path(__file__).resolve().parent / "wheelhouse"


def detect_backend(cpu=False):
    if sysconfig.get_platform() != "win-amd64":
        raise RuntimeError("自動選択はWindows x64用です。READMEの手動導入手順を確認してください。")
    if cpu:
        return "cpu"
    import torch
    return select_backend(torch.version.cuda if torch.cuda.is_available() else None)


def cached_wheel(backend, interrupt):
    size, _, digest = WHEELS[backend]
    path = WHEELHOUSE / backend / wheel_url(backend).split("#")[0].rsplit("/", 1)[1]
    if path.resolve() != path:
        raise RuntimeError("wheelhouse 内のリンクを確認してください。")
    if path.exists():
        checksum = hashlib.sha256()
        if path.is_file() and path.stat().st_size == size:
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    interrupt()
                    checksum.update(block)
        if checksum.hexdigest() != digest:
            raise RuntimeError(f"公式wheelと一致しません。ファイルを確認してください: {path}")
    return path


def prepare_missing_runtime(device, interrupt):
    try:
        metadata.version("llama-cpp-python")
    except metadata.PackageNotFoundError:
        pass
    else:
        return None
    from .plamo import downloads
    backend = detect_backend(cpu=device == "CPU")
    path = cached_wheel(backend, interrupt)
    if not path.exists():
        size, _, digest = WHEELS[backend]
        path.parent.mkdir(parents=True, exist_ok=True)
        blocks = downloads.chunks(wheel_url(backend).split("#")[0], size, github=True)
        downloads.save(path.parent, path.name, size, digest, blocks, interrupt)
    flag = " --cpu" if backend == "cpu" else ""
    device_hint = "実行デバイスはCPUを選択してください。" if backend == "cpu" else ""
    python = sys.executable.replace("'", "''")
    script = str(Path(__file__).resolve()).replace("'", "''")
    return (f"llama-cpp-python の公式wheel（{backend}）を準備しました。"
            "ComfyUIを終了し、PowerShellで次を実行して再起動してください。"
            f"{device_hint}\n& '{python}' '{script}'{flag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Select CPU even if CUDA is available")
    install_runtime(parser.parse_args().cpu)


def install_runtime(cpu=False):
    try:
        installed = metadata.version("llama-cpp-python")
    except metadata.PackageNotFoundError:
        pass
    else:
        print(f"llama-cpp-python {installed} は導入済みです。変更しません。")
        return
    backend = detect_backend(cpu)
    path = cached_wheel(backend, lambda: None)
    source = path.as_uri() + "#sha256=" + WHEELS[backend][2] if path.exists() else wheel_url(backend)
    print(f"llama-cpp-python {backend} を導入します。", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                    source], check=True)
    print("導入完了。PLaMo Translate の実行デバイスは " +
          ("CPU" if backend == "cpu" else "CUDA") + " を選択してください。")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
