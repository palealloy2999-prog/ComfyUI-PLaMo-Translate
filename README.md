# ComfyUI-PLaMo-Translate

PLaMo 3 Translate 0.8Bをローカルで使うV3翻訳ノードです。GGUFと公式BF16版Safetensorsのモデルフォルダーを対象としています。NVFP4などの量子化Safetensorsや、重みファイル単体のロードには現在対応していません。モデルは自動取得しません。GGUF Q4_K_MのCPU翻訳は確認済みです。BF16版Safetensorsの実モデル推論は未検証です。

## Installation / インストール

このフォルダーを `ComfyUI/custom_nodes/ComfyUI-PLaMo-Translate` に配置してください。今回の環境には配置済みです。GitHubリポジトリは未作成・未公開です。公開後の取得先として、次の名前を想定しています。

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/palealloy2999-prog/ComfyUI-PLaMo-Translate.git
```

Use ComfyUI's Python executable. Install only the backend you use, place the model locally, then restart ComfyUI. The clone command above becomes available after repository publication.

以下はComfyUIルートから実行するWindowsネイティブ環境の例です。ポータブル版ではPythonのパスを読み替えてください。Torch/CUDAの更新は不要です。

GGUF:

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-gguf.txt
```

`llama-cpp-python==0.3.38` を指定しています。0.3.23の付属バックエンドではPLaMo 3トークナイザーを認識できず、`unknown tokenizer: 'plamo3'` で失敗します。対応ホイールがない場合はVisual Studio Build Toolsの「C++によるデスクトップ開発」とCMakeが必要です。CPUビルドを明示する場合は、導入前に `$env:CMAKE_ARGS='-DGGML_CUDA=OFF'` を設定します。既存のCUDA版を更新する場合は、その環境に対応するCUDAビルドを使用してください。

Safetensors（公式BF16版のモデル一式）:

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-safetensors.txt
```

既存のTransformersが要件を満たす場合は維持されます。初版は両形式ともCPU実行です。Safetensorsはfloat32を使い、重みだけで約3.6GB、さらに推論用RAMが必要です。

## WindowsでGGUF用whlをビルドする

対応する配布済みwhlがない場合に実行します。対象は `llama-cpp-python 0.3.38` です。ノードやモデルのビルドではありません。CPU版でこのノードを使用できます。CUDA版は、同じPython環境の別ノードでもGPU機能を使う場合などに選びます。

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

## モデル配置

```text
ComfyUI/models/LLM/
├─ plamo-3-translate-0.8b-Q4_K_M.gguf
└─ plamo-3-translate-0.8b/
   ├─ model.safetensors
   ├─ config.json
   ├─ modeling_plamo.py
   ├─ tokenization_plamo.py
   ├─ tokenizer.jsonl
   ├─ tokenizer_config.json
   ├─ generation_config.json
   └─ special_tokens_map.json
```

GGUFは[PFN公式配布](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF)のQ4_K_Mを基準とします。Safetensorsは[PFN公式モデル](https://huggingface.co/pfnet/plamo-3-translate-0.8b/tree/c5a33c561bc6a4fbac38c3460bbb384e15c0b231)のリビジョン `c5a33c561bc6a4fbac38c3460bbb384e15c0b231` から上記一式を手動配置してください。

SafetensorsのPython実装と設定6ファイルはSHA-256を照合します。別リビジョンや改変実装は選択対象になりません。固定の公式クラス名と `local_files_only=True` を使い、外部の `auto_map` 参照は使いません。重みは `use_safetensors=True` でロードします。モデルフォルダーは信頼できる管理者だけが変更できる状態で使ってください。照合とロードの間に別プロセスがファイルを変更する競合までは防ぎません。

モデル名は `models/LLM` 相対で保存し、外部パス参照を拒否します。モデル追加後はノード定義を更新するかComfyUIを再起動してください。「モデル未配置」の場合は配置先・必要ファイル・リビジョンを確認してください。

Safetensorsの選択肢は、上記ファイルが揃い検証を通ったフォルダー名です。`models/LLM` に `.safetensors` を1つ置くだけでは表示されません。特に `plamo-3-translate-0.8b-NVFP4.safetensors` はBF16版とは重みの構造が異なり、名前の変更や設定ファイルの追加だけで現行ローダーから使用できるようにはなりません。

## 使い方

1. `text/translation` → `PLaMo Translate` を追加します。
2. 入力言語（既定 `Auto`）、原文、翻訳先言語（既定は英語）、モデルを選びます。
3. 必要ならSTRINGノードを `glossary` と `context` に接続します。
4. 「翻訳」で対象と必要な上流だけを標準Queueへ登録します。通常Queueも同じ翻訳処理です。

表示順は入力言語、原文、翻訳先言語、翻訳ボタン、読み取り専用の翻訳結果、モデルです。原文の接続入力にも対応します。

`glossary` は1行に `原語 => 訳語`。空行は無視し、最初の `=>` で区切ります。不正行・重複原語は行番号付きエラーです。用語はモデルへの誘導であり、採用を保証しません。`context` は用途や前後関係を渡します。未接続や空白だけのオプションはPFML3から省きます。

出力は `text`（原文を空白・改行ごと保持）、`transrate_text`（仕様の綴り）の順です。空白だけの原文は推論せず空の訳文を返します。

手動ボタンは重複登録を防ぎ、編集中のグラフを変更せず依存だけのプロンプトを `partialExecutionTargets` 付きで送信します。結果は標準履歴から実行ID・ノードID・ワークフローID・現在の依存入力を照合して表示します。通常Queueの結果表示はそのQueue完了後です。入力・上流の編集時は表示をクリアします。ボタンと結果欄は位置依存のウィジェット値として保存しません。

独自HTTP実行ルートはありません。UI出力を持つ出力ノードなので、通常Queueでは下流がなくても実行対象になります。モデル更新情報をComfyUIのフィンガープリントに含めます。独自の訳文・モデル常駐キャッシュは持たず、推論を直列化し、要求ごとにモデルを解放します。

コンテキストは最大8,192トークン、出力は最大4,096トークン（残りコンテキストが少なければその範囲）です。入力超過と出力打ち切りはエラーで通知します。両形式で[公式PFML3・停止条件](https://huggingface.co/pfnet/plamo-3-translate-0.8b#pfml3-prompt-format)を使い、原文・用語・文脈内の制御トークン表記は文字としてエンコードします。

## 検証範囲

対象: Windows / Python 3.13.12 / frontend 1.59.6 / Torch 2.14.1+cu130。

- 単体テスト: V3登録・スキーマ・空入力・原文保持・用語集・PFML3・制御トークン表記・モデル更新・パス拒否・依存不足・GGUF呼び出しと解放。推論はモックです。
- UI模擬テスト: 依存だけの送信、連打防止、上流編集後の遅延結果拒否、通常Queue結果、別タブ・旧実行結果の拒否、エラー表示、保存対象ウィジェット順。
- `llama-cpp-python 0.3.38` をWindows上でCUDA対応ビルドし、公式Q4_K_MをCPUでロード・翻訳しました。日本語↔英語をAuto・明示言語指定の4通りで確認済みです。単独バックエンド呼び出しはモデルロードを含め約1.5〜2秒でした。更新したComfyUIのPython環境でも、ノードの `execute` から用語集・文脈付き翻訳に成功しました。CUDAオフロード機能の有効化は確認しましたが、GPU推論は未検証です。
- Transformers 5.23.0が導入済みですが、固定公式実装と実モデルの互換性は未検証です。
- 実行エンジン検証は既存環境の `OPENSSL_Uplink: no OPENSSL_Applink` でimport途中に停止しました。実Queueの上流解決・下流非実行・キャッシュ更新は未検証です。
- Safetensorsの日本語↔英語、用語採用率、実ブラウザーの保存・再読込・複数ノード・サブグラフ・Classic/Nodes 2.0は未検証です。モデルはユーザーが配置したファイルを使用し、取得していません。

ComfyUIルートで実行:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s custom_nodes\ComfyUI-PLaMo-Translate\tests -p test_translation.py -v
node --experimental-vm-modules --test custom_nodes\ComfyUI-PLaMo-Translate\tests\frontend.test.cjs
.\venv\Scripts\python.exe custom_nodes\ComfyUI-PLaMo-Translate\tests\check_execution.py
```

最後のコマンドは実ComfyUI実行エンジンを使い、モデル推論だけをモックにします。サーバー・画像生成・モデル取得は起動しません。GUI確認を代替しません。

モデルは[PFNのライセンス](https://huggingface.co/pfnet/plamo-3-translate-0.8b#license)に従って使用してください。
