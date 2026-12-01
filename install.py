"""Install the optional GGUF backend from the upstream wheel index."""
import argparse
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
INDEX = "https://abetlen.github.io/llama-cpp-python/whl"
CUDA_BUILDS = ((13, 2), (13, 0), (12, 5), (12, 4), (12, 3), (12, 2), (12, 1), (11, 8))


def auto_backend():
    import torch

    if not torch.version.cuda or not torch.cuda.is_available():
        return "cpu"
    major, minor = map(int, torch.version.cuda.split(".")[:2])
    capability = torch.cuda.get_device_capability()
    for build in CUDA_BUILDS:
        if build[0] != major or build > (major, minor):
            continue
        if capability >= (10, 0) and build < (12, 8):
            continue
        if capability < (7, 5) and major >= 13:
            continue
        if capability < (6, 0) or (major == 11 and capability > (8, 9)):
            continue
        return "cu%d%d" % build
    raise RuntimeError("No matching official CUDA build. Use --backend cpu or the README build steps.")


def install(backend):
    requirement = (ROOT / "requirements-gguf.txt").read_text(encoding="utf-8").strip()
    try:
        existing = metadata.version("llama-cpp-python")
    except metadata.PackageNotFoundError:
        pass
    else:
        print(f"Keeping installed llama-cpp-python {existing}. Project requirement: {requirement}")
        return
    if backend == "auto":
        backend = auto_backend()
    print(f"Installing {requirement} ({backend}) for {sys.executable}", flush=True)
    pip = [sys.executable, "-m", "pip"]
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(pip + ["download", "--no-index", "--find-links",
                       f"{INDEX}/{backend}/llama-cpp-python/", "--only-binary=:all:",
                       "--no-deps", "--dest", directory, requirement], check=True)
        wheel, = Path(directory).glob("*.whl")
        subprocess.run(pip + ["install", str(wheel)], check=True)
    if backend == "cpu":
        print("Select CPU in the PLaMo Translate node.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ["auto", "cpu"] + ["cu%d%d" % build for build in CUDA_BUILDS]
    parser.add_argument("--backend", choices=choices, default="auto")
    args = parser.parse_args()
    try:
        install(args.backend)
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"GGUF backend setup did not complete: {exc}. See README for manual setup.", file=sys.stderr)
        # Manager invokes install.py without arguments. GGUF is optional for NVFP4.
        sys.exit(1 if len(sys.argv) > 1 else 0)
