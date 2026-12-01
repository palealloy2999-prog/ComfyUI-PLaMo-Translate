# ComfyUI-PLaMo-Translate

PLaMo 3 Translateを使って、ComfyUI上でテキストを翻訳するカスタムノードです。

## インストール

ComfyUIフォルダーで実行します。

```bash
cd custom_nodes
git clone https://github.com/palealloy2999-prog/ComfyUI-PLaMo-Translate
```

続いて `cd ..` でComfyUIフォルダーへ戻り、使用する形式の依存ライブラリを導入します。以下はWindowsのvenv環境の例です。Pythonのパスは環境に合わせて変更してください。

**NVFP4 / Safetensors：**

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-safetensors.txt
```

**GGUF：**

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-gguf.txt
```

モデルを配置して、ComfyUIを再起動します。

## モデル

- [PLaMo 3 Translate 0.8B NVFP4](https://huggingface.co/pfnet/plamo-3-translate-0.8b-NVFP4)：対応GPU向け。CPU非対応。
- [PLaMo 3 Translate 0.8B GGUF](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF)：GPU / CPU向け。Q4_K_Mを使用できます。

取得した `.safetensors` または `.gguf` を **`ComfyUI/models/LLM`** に配置します。下層フォルダーも検索します。FP8は非対応です。

## 使い方

1. `text/translation` → **PLaMo Translate** を追加します。
2. 原文・入力言語・翻訳先言語・モデル・実行デバイスを指定します。デバイスの既定値はGPUです。
3. **翻訳** ボタン、または通常のQueueで実行します。

翻訳結果はノード内に表示され、`transrate_text` から出力されます。`text` は原文の出力です。

必要に応じてSTRINGノードから `context` に文脈、`glossary` に用語集を接続します。用語集は1行に `原語,訳語` で入力します。

```text
管理画面,dashboard
会議,meeting
```

## 追加情報：GGUF用whlのビルド

GGUF用の `llama-cpp-python==0.3.38` の対応whlがない場合に使用します。NVFP4では不要です。

<details>
<summary>Windows向けビルド手順</summary>

Visual Studio 2022 Build Tools（C++によるデスクトップ開発）とCMakeを導入します。CUDA版はCUDA Toolkitも必要です。

**x64 Native Tools Command Prompt for VS 2022** を開き、ComfyUIフォルダーへ移動します。以下は **cmd.exe用** です。

```bat
cd /d D:\path\to\ComfyUI
set "PLAMO_PYTHON=%CD%\venv\Scripts\python.exe"
set "CMAKE_BUILD_PARALLEL_LEVEL=8"
```

CPU版：

```bat
set "CMAKE_ARGS=-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF"
"%PLAMO_PYTHON%" -m pip wheel --no-deps --no-cache-dir --no-binary llama-cpp-python --wheel-dir custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cpu llama-cpp-python==0.3.38
```

CUDA版（`120` はRTX 5070 Tiの例です。他のGPUでは対応する値へ変更します）：

```bat
set "CMAKE_ARGS=-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF"
"%PLAMO_PYTHON%" -m pip wheel --no-deps --no-cache-dir --no-binary llama-cpp-python --wheel-dir custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cuda llama-cpp-python==0.3.38
```

ComfyUIを終了し、生成したwhlをインストールします。下はCUDA版の例です。CPU版では `cuda` を `cpu` に変更し、ファイル名は生成物に合わせてください。

```bat
"%PLAMO_PYTHON%" -m pip install --no-deps --force-reinstall custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cuda\llama_cpp_python-0.3.38-py3-none-win_amd64.whl
```

インストール後、ComfyUIを再起動します。

Codex向けの補助スキル：[llm-backend-wheel-builder](skills/llm-backend-wheel-builder/SKILL.md)

</details>

## ライセンス

ノード本体：[MIT](LICENSE)。同梱のPFN実装・語彙：[PLaMo Community License](plamo_support/LICENSE_ja)。モデルは各配布元のライセンスに従って使用してください。
