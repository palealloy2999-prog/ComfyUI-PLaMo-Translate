# ComfyUI-PLaMo-Translate

PLaMo 3 TranslateをComfyUIで使う翻訳ノードです。原文・翻訳先言語・ローカルモデルを指定し、ノード内に翻訳結果を表示します。

## 対応モデル

| モデル | 形式 | 実行デバイス |
| --- | --- | --- |
| [PLaMo 3 Translate 0.8B NVFP4](https://huggingface.co/pfnet/plamo-3-translate-0.8b-NVFP4) | Safetensors / NVFP4 | 対応GPU（NVIDIA Blackwellなど）。CPU非対応 |
| [PLaMo 3 Translate 0.8B GGUF](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) | GGUF（動作確認：Q4_K_M） | GPU / CPU |

モデルはリンク先から取得し、`ComfyUI/models/LLM` またはその下層に配置してください。モデルの自動ダウンロードは行いません。

PLaMo 3の通常のBF16・FP16・FP32 Safetensorsにも対応します。FP8など、NVFP4以外の量子化Safetensorsには対応していません。ファイル名やモデルサイズによる制限は設けていませんが、実モデルの動作確認は0.8Bです。必要なRAM・VRAMはモデルサイズに依存します。

## Installation / インストール

ComfyUIフォルダーで次を実行します。

```bash
cd custom_nodes
git clone https://github.com/palealloy2999-prog/ComfyUI-PLaMo-Translate
```

### 依存ライブラリ

使う形式に応じて、ComfyUIのPython環境へ導入してください。両方使う場合は両方必要です。`requirements.txt` だけでは推論バックエンドは導入されません。

以下はWindowsのvenv環境の例です。クローン後は `cd ..` でComfyUIフォルダーに戻ってから実行します。ポータブル版などでは、Pythonのパスを実際の環境に読み替えてください。

**NVFP4 / 通常のSafetensors：**

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-safetensors.txt
```

NVFP4は対応GPUとComfy Kitchenが必要です。量子化重みを保持したまま演算し、CPU実行や重みを展開するフォールバックは行いません。NVFP4にGGUF用whlのビルドは不要です。

**GGUF：**

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-gguf.txt
```

PLaMo 3対応の `llama-cpp-python==0.3.38` を使用します。GPUで使う場合はCUDAなどの対応バックエンドが必要です。対応するwhlがない場合の手順は、下の「WindowsでGGUF用whlをビルドする」を参照してください。

導入後、モデルを配置してComfyUIを再起動します。

## モデル配置

```text
ComfyUI/
└─ models/
   └─ LLM/
      ├─ plamo-3-translate-0.8b-Q4_K_M.gguf
      └─ plamo/
         └─ plamo-3-translate-0.8b-NVFP4.safetensors
```

下層フォルダーも検索します。ファイル名は任意で、NVFP4は単体のSafetensorsファイルを配置できます。必要なモデル実装とトークナイザーはノードに同梱されています。

分割Safetensorsは、`model.safetensors.index.json` と対応する重みを同じフォルダーに置き、モデル選択欄でそのフォルダーを選びます。モデル追加後はComfyUIを再起動するか、ノード定義を更新してください。

## 使い方

1. `text/translation` → **PLaMo Translate** を追加します。
2. 入力言語（既定：`Auto`）、原文、翻訳先言語（既定：英語）を指定します。
3. モデルと実行デバイス（既定：`GPU`）を選択します。
4. 必要ならSTRINGノードから `glossary`（用語集）と `context`（文脈）を接続します。
5. **翻訳** ボタンを押すか、通常のQueueを実行します。

翻訳ボタンは対象の翻訳ノードと必要な上流だけを実行します。下流の画像生成は実行しません。翻訳結果欄は読み取り専用です。原文やモデルを変更しても前の結果は残り、次の実行結果を受け取ったときに更新します。

言語・原文・モデル・実行デバイスはワークフローに保存されます。

### 用語集と文脈

`glossary` は1行に `原語,訳語` のカンマ区切りで入力します。

```text
管理画面,dashboard
会議,meeting
```

最初の半角カンマで区切り、両側の外側の空白を除きます。空行は無視します。訳語内の残りのカンマは保持します。不正な行や同じ原語の重複はエラーになります。用語集は訳語を誘導するもので、必ず採用されるとは限りません。

`context` には「プロジェクト管理ツールの操作説明です。」など、用途や前後関係を渡します。どちらも未接続・空欄なら省略されます。

### 出力

| 出力 | 内容 |
| --- | --- |
| `text` | 入力した原文。空白・改行も保持 |
| `transrate_text` | 翻訳結果。出力名の綴りは固定 |

## 動作上の注意

- NVFP4はCUDA Graph、ComfyUIのAttention、Comfy KitchenのRoPE・量子化演算を使用します。モデル・KVキャッシュ・CUDA Graphは翻訳ごとに解放します。初回は初期化に時間がかかる場合があります。
- GPUが使用できない場合や量子化カーネルが失敗した場合はエラーにします。CPUへの自動切り替えや量子化重みの展開は行いません。
- `--disable-cuda-graphs` または `--disable-comfy-compiler` 指定時はCUDA Graphを使いません。
- 通常のBF16・FP16・FP32重みは保存されたdtypeを維持します。融合演算やAttentionバックエンドの違いにより、参照実装と訳文が完全一致するとは限りません。
- 入力と出力を合わせて最大8,192トークン、出力は最大4,096トークンです。入力超過・出力打ち切りはエラーで通知します。空白だけの原文では推論を省略します。

Windows / RTX 5070 Ti / Python 3.13.12 / Torch 2.14.1+cu130で、0.8B NVFP4のGPU翻訳とQ4_K_M GGUFのGPU・CPU翻訳を確認しています。大サイズモデルの実推論や、他のGPUでの動作は未検証です。

## WindowsでGGUF用whlをビルドする

対応する配布済みwhlがない場合に実行します。対象は `llama-cpp-python 0.3.38` です。ノードやモデルのビルドではありません。CPU版では実行デバイスにCPUを選択してください。GGUFをGPUで実行する場合は、対象GPUに対応したCUDA等のバックエンドを含むビルドが必要です。

### 準備

- Visual Studio 2022 Build Toolsで「C++によるデスクトップ開発」とWindows SDKを導入します。
- CMakeを導入し、`cmake --version` で確認します。
- CUDA版では、GPU・ドライバー・Visual Studioに対応するCUDA Toolkitも導入し、`nvcc --version` で確認します。Torch付属のCUDAランタイムだけではコンパイルできません。
- スタートメニューから **x64 Native Tools Command Prompt for VS 2022** を開きます。以下はその **cmd.exe用コマンド** です。PowerShellにはそのまま貼り付けないでください。

ComfyUIルートに移動し、使用するPythonを設定します。ポータブル版は `PLAMO_PYTHON` を `python_embeded\python.exe` の実際の場所に変更してください。

```bat
cd /d D:\path\to\ComfyUI
set "PLAMO_PYTHON=%CD%\venv\Scripts\python.exe"
"%PLAMO_PYTHON%" -c "import sys,platform; print(sys.executable); print(sys.version); print(platform.machine())"
cl
cmake --version
set "CMAKE_BUILD_PARALLEL_LEVEL=8"
```

並列数8は今回の例です。ビルド中にRAMが不足する場合は2〜4程度に下げてください。

### CPU版

```bat
set "CMAKE_ARGS=-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF"
"%PLAMO_PYTHON%" -m pip wheel --no-deps --no-cache-dir --no-binary llama-cpp-python --wheel-dir custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cpu llama-cpp-python==0.3.38
```

`GGML_NATIVE=OFF` はビルド元CPUに固有の最適化を抑える指定です。すべてのCPUでの動作を保証するものではありません。別PCに配布する場合はCPU命令セットも確認してください。このCPU専用ビルド手順自体は未実行です。今回の翻訳確認には、次のCUDA対応ビルドをCPU設定で使用しました。

### CUDA版

次はRTX 5070 Ti（compute capability 12.0）で実際にビルドした設定です。`120` を他のGPUへそのまま流用しないでください。対象GPUとCUDA Toolkitが対応する `CMAKE_CUDA_ARCHITECTURES` を指定します。

```bat
nvcc --version
set "CMAKE_ARGS=-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF"
"%PLAMO_PYTHON%" -m pip wheel --no-deps --no-cache-dir --no-binary llama-cpp-python --wheel-dir custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cuda llama-cpp-python==0.3.38
```

今回のビルド環境はPython 3.13.12 x64、VS 2022 Build Tools 17.14.4、CUDA Toolkit 13.2です。生成されたファイル名は `llama_cpp_python-0.3.38-py3-none-win_amd64.whl` でした。ファイル名だけではCUDA版・対象GPUを識別できないため、CPU版とは出力先を分けています。

`--no-cache-dir --no-binary llama-cpp-python` は既存ホイールの再利用を避け、指定した設定でソースからビルドするための指定です。ビルドにはパッケージとビルド依存の取得用ネット接続が必要です。モデルは取得しません。`--no-deps` は実行時依存をホイールとして併せて取得しない指定であり、ビルド依存の取得までは停止しません。

### whlのインストールと確認

ComfyUIを完全に終了してから、生成されたwhlを同じPython環境へインストールします。次はCUDA版の例です。CPU版はパスの `cuda` を `cpu` に変更し、実際に生成されたファイル名を指定してください。

```bat
"%PLAMO_PYTHON%" -m pip show llama-cpp-python
"%PLAMO_PYTHON%" -m pip install --no-deps --force-reinstall custom_nodes\ComfyUI-PLaMo-Translate\wheelhouse\cuda\llama_cpp_python-0.3.38-py3-none-win_amd64.whl
"%PLAMO_PYTHON%" -c "import llama_cpp; print(llama_cpp.__version__); print(llama_cpp.__file__); print('GPU offload:', llama_cpp.llama_supports_gpu_offload())"
"%PLAMO_PYTHON%" -m pip check
```

`--no-deps` によりTorch等の依存をまとめて更新しません。依存不足が報告された場合は、その不足だけを確認して導入します。CPU版への置き換えは同じ環境の他ノードのCUDA機能にも影響するため、既存CUDA版を使う環境ではCUDA対応を維持してください。更新前のホイールまたは復元可能なバックアップを残してください。

ComfyUIを再起動し、このノードで配置済みQ4_K_Mを選択して日本語→英語・英語→日本語を実行します。Autoと明示言語の両方を確認してください。import成功や `GPU offload: True` だけでは、PLaMo 3のロード・翻訳やGPU推論の成功は確認できません。`unknown tokenizer: 'plamo3'` が続く場合は、表示されたバージョン・読み込み元Python・再起動の有無を確認します。

### 同梱のLLMビルドスキル

Codex向けの [llm-backend-wheel-builder](skills/llm-backend-wheel-builder/SKILL.md) を同梱しています。WindowsのLLMバックエンド用whl作成、CPU/CUDA構成の選択、適用前の実モデル検証を支援します。

同梱だけではCodexにインストールされません。利用する場合は `skills/llm-backend-wheel-builder` フォルダーを `$CODEX_HOME/skills/`（未設定時は `%USERPROFILE%\.codex\skills\`）へコピーします。既存の同名スキルがある場合は内容を確認してから更新してください。

## ライセンス

ノード本体は [MIT License](LICENSE) です。同梱のPFNモデル実装・語彙・トークナイザーは [PLaMo Community License（英語）](plamo_support/LICENSE_en)・[日本語](plamo_support/LICENSE_ja)に従います。取得元は [plamo_support/SOURCE.md](plamo_support/SOURCE.md) を参照してください。モデル重みは同梱していません。
