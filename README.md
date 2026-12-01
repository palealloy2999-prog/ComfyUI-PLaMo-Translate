# ComfyUI-PLaMo-Translate

PLaMo 3 Translateを使って、ComfyUI上でテキストを翻訳するComfyUI用カスタムノードです。

<img width="818" height="413" alt="image" src="https://github.com/user-attachments/assets/a7430baf-0cc3-413e-943b-89743f223ee1" />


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

**GGUF（公式wheelの自動導入）**

ComfyUI-Manager が `install.py` を実行するインストールでは、未導入の `llama-cpp-python` を公式のwheel一覧から取得します。git clone した場合は、ComfyUIフォルダーで次を実行します。

```powershell
.\venv\Scripts\python.exe custom_nodes\ComfyUI-PLaMo-Translate\install.py --backend auto
```

NVIDIA CUDAが使える環境では、PyTorchのCUDAバージョンとGPU世代から公式配布の候補を選びます。CUDAが使えない場合はCPU版を選び、ノードの実行デバイスもCPUに設定してください。`--backend cpu` または `--backend cu130` などで取得先を指定できます。既存の公式版・自前ビルド・別バージョンはすべて保持します。既存版を使用する場合は下記の対応環境を確認してください。

対応wheelが見つからない場合や取得に失敗した場合はログに表示します。CPUでよければ `--backend cpu`、CUDAが必要なら下のビルド手順を使用してください。GGUFは任意のため、Manager経由の取得失敗時もNVFP4側のセットアップは続行できます。

モデルを配置して、ComfyUIを再起動します。

## 対応モデル

- [PLaMo 3 Translate 0.8B NVFP4](https://huggingface.co/pfnet/plamo-3-translate-0.8b-NVFP4)：対応GPU向け。CPU非対応。
- [PLaMo 3 Translate 0.8B GGUF](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF)：GPU / CPU向け。Q4_K_Mを使用できます。

取得した `.safetensors` または `.gguf` を **`ComfyUI/models/LLM`** に配置します。下層フォルダーも検索します。

## 使い方

1. `text/translation` → **PLaMo Translate** を追加します。
2. 原文・入力言語・翻訳先言語・モデル・実行デバイスを指定します。デバイスの既定値はCUDAです。
3. **翻訳** ボタン、または通常のQueueで実行します。

翻訳結果はノード内に表示され、`translate_text` から出力されます。`text` は原文の出力です。

必要に応じてSTRINGノードから `context` に文脈、`glossary` に用語集を接続します。用語集は1行に `原語,訳語` で入力します。

```text
管理画面,dashboard
会議,meeting
```

## whlのビルド(必要な場合のみ)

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

### CUDA版（NVIDIA GPUを使用する場合）

Windows x64環境で、CUDA対応のNVIDIA GPUを使ってGGUFを実行する方向けです。GPUに対応するNVIDIAドライバーとCUDA Toolkitが必要です。ComfyUIの実行デバイスは `CUDA` を選択します。

`120` はRTX 5070 Tiの例です。使用するGPUのcompute capabilityと、CUDA Toolkitが対応するアーキテクチャに合わせて変更してください。

```bat
set "CMAKE_ARGS=-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF"
"%PLAMO_PYTHON%" -m pip wheel --no-deps --no-cache-dir --no-binary llama-cpp-python --wheel-dir custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cuda llama-cpp-python==0.3.38
```

ComfyUIを終了し、生成したwhlをインストールします。ファイル名は生成物に合わせてください。

```bat
"%PLAMO_PYTHON%" -m pip install --no-deps --force-reinstall custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cuda\llama_cpp_python-0.3.38-py3-none-win_amd64.whl
```

### CPU版（CUDAを使用しない場合）

Windows x64環境で、CUDA対応のNVIDIA GPUがない方や、GPUを使わずGGUFを実行したい方向けです。AMD／Intel GPUを使用している場合も、この手順ではCPUで実行します。CUDA Toolkitは不要ですが、Visual Studio 2022 Build ToolsとCMakeは必要です。

```bat
set "CMAKE_ARGS=-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF"
"%PLAMO_PYTHON%" -m pip wheel --no-deps --no-cache-dir --no-binary llama-cpp-python --wheel-dir custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cpu llama-cpp-python==0.3.38
```

ComfyUIを終了し、生成したwhlをインストールします。ファイル名は生成物に合わせてください。

```bat
"%PLAMO_PYTHON%" -m pip install --no-deps --force-reinstall custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cpu\llama_cpp_python-0.3.38-py3-none-win_amd64.whl
```

CPU版を使用する場合は、ノードの実行デバイスを `CPU` に変更してください。CPU版のインストールで既存のCUDA版は置き換わります。

どちらの版も、インストール後はComfyUIを再起動します。

Codex向けの補助スキル：[llm-backend-wheel-builder](skills/llm-backend-wheel-builder/SKILL.md)

</details>


## 対応環境

`comfy_api.latest` のV3ノードAPIを利用できるComfyUIが必要です。モデル形式と実行デバイスに合わせてバックエンドを導入してください。

| モデル形式 | 実行デバイス | 必要な環境 |
| --- | --- | --- |
| GGUF | CUDA | CUDA対応NVIDIA GPU・対応ドライバー・CUDA対応の `llama-cpp-python==0.3.38` |
| GGUF | CPU | PLaMo 3対応の `llama-cpp-python==0.3.38`。CUDA Toolkitは不要 |
| NVFP4 | CUDA | NVFP4演算に対応するNVIDIA GPUと、対応するComfyUI・Comfy Kitchen。CPU実行不可 |

AMD／Intel GPUの環境では、本ノードのGGUFを `CPU` で実行してください。GGUF用whlのビルドにPyTorchは使用しません。ビルド用CUDA ToolkitのバージョンをPyTorchのCUDA表記に揃える必要はありません。

### 開発・確認環境

- Windows x64 / Python **3.13.12**
- ComfyUI **0.46.0**
- PyTorch **2.14.1+cu130**
- GGUFバックエンド：`llama-cpp-python==0.3.38`（CUDA対応・GPU認識を確認）
- whlビルド環境：CUDA Toolkit **13.2** / Visual Studio 2022 Build Tools

これは開発環境の構成で、上記バージョンへの固定を要求するものではありません。Python 3.10／3.11向けのモデル探索互換処理は含みますが、それらのPythonや、Linux／macOSでの実行は未検証です。上記構成でも、CPU／CUDAそれぞれの実翻訳、通常Queue、ブラウザUIのすべてを検証済みという意味ではありません。



## ライセンス

ノード本体：[MIT](LICENSE)。同梱のPFN実装・語彙：[PLaMo Community License](plamo_support/LICENSE_ja)。モデルは各配布元のライセンスに従って使用してください。
