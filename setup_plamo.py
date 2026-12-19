"""Install the GGUF runtime and prepare the standard PLaMo translation model."""
import argparse
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import setup_gguf
    from .plamo import default_model
else:
    # Embedded Python may omit the script directory from sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plamo import default_model
    import setup_gguf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Install the CPU wheel if missing")
    parser.add_argument("--models-directory", type=Path, help="ComfyUI models directory")
    args = parser.parse_args(argv)
    models = args.models_directory
    if models is None:
        comfy = Path(__file__).resolve().parents[2]
        if not (comfy / "folder_paths.py").is_file():
            parser.error("ComfyUIが見つかりません。--models-directory でmodelsフォルダーを指定してください。")
        models = comfy / "models"
    setup_gguf.install_runtime(args.cpu)
    print("標準モデル Q4_K_M を確認しています。", flush=True)
    path = default_model.ensure_local(models, lambda: None)
    print(f"セットアップ完了。モデル: {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"セットアップに失敗しました: {error}") from error
