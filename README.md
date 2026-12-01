# ComfyUI-PLaMo-Translate

PLaMo 3 Translateをローカルで使うV3翻訳ノードです。`ComfyUI/models/LLM` とその下層からGGUF・Safetensorsを再帰的に列挙します。モデルサイズやファイル名では制限しません。Safetensorsは単体のBF16・FP16・FP32重みと、compressed-tensors形式のNVFP4重みに対応します。他アーキテクチャのLLMや、別形式の量子化重みまで自動的に対応するものではありません。モデルの自動取得は行いません。

## Installation / インストール

次のコマンドで `ComfyUI/custom_nodes/ComfyUI-PLaMo-Translate` に配置します。

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/palealloy2999-prog/ComfyUI-PLaMo-Translate.git
```

Clone the repository with the commands above. Use ComfyUI's Python executable, install only the backend you use, place the model locally, then restart ComfyUI.

以下はComfyUIルートから実行するWindowsネイティブ環境の例です。ポータブル版ではPythonのパスを読み替えてください。Torch/CUDAの更新は不要です。

GGUF:

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-gguf.txt
```

`llama-cpp-python==0.3.38` を指定しています。0.3.23の付属バックエンドではPLaMo 3トークナイザーを認識できず、`unknown tokenizer: 'plamo3'` で失敗します。対応ホイールがない場合はVisual Studio Build Toolsの「C++によるデスクトップ開発」とCMakeが必要です。CPUビルドを明示する場合は、導入前に `$env:CMAKE_ARGS='-DGGML_CUDA=OFF'` を設定します。既存のCUDA版を更新する場合は、その環境に対応するCUDAビルドを使用してください。

Safetensors:

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-safetensors.txt
```

既存のTransformersが要件を満たす場合は維持されます。「実行デバイス」でGPU／CPUを選択できます（既定はGPU）。NVFP4のGPU実行では、重みを量子化したままComfyUI標準のMixedPrecision LinearとComfy Kitchenで演算します。compressed-tensorsのニブル順・ブロックスケール・逆数で保存されたglobal scaleを、ロード境界でComfyUI形式に変換します。非量子化の重み・演算にはbfloat16を使用します。NVFP4のネイティブ演算に対応するGPUとバックエンドが必要で、非対応時に自動でfloat32へ展開することはありません。

Safetensorsの量子化重みをfloat32へ展開する経路はありません。NVFP4のCPU実行は未対応としてエラーにし、対応GPUの選択を案内します。CPUで量子化モデルを使う場合はGGUFを選択してください。通常のBF16・FP16・FP32 Safetensorsは保存された各重みのdtypeを維持してロードします。未対応の量子化形式を非量子化形式へ自動変換することもありません。GPU実行ではロード用RAMと推論用VRAMの両方が必要です。モデルやトークナイザーは要求ごとにロードし、常駐キャッシュは持ちません。

Safetensorsのトークナイズには同梱の公式語彙とRust製 `tokenizers` のUnigramを使用します。公式実装の整数スコア・分割境界・同点時の選択順・UTF-8バイトフォールバックを維持し、毎回のPython辞書構築を省きます。実行時のNumbaは不要です。公式実装との比較テストだけはNumbaがある場合に実行します。

NVFP4の行列積はComfy Kitchenのネイティブカーネルを直接呼び、ライブラリの暗黙の展開フォールバックを経由しません。カーネル失敗は例外として通知します。SafetensorsのGPUロード前には、重みの保存サイズに作業領域1GiBを加えた空き容量をComfyUIのメモリ管理へ要求します。これは全サイズのオフロード対応やOOM回避を保証するものではありません。GGUFとSafetensorsの生成中はComfyUIの中断要求を確認します。

NVFP4ではComfyUIの融合RMSNorm、選択済みAttentionバックエンド、Comfy Kitchenのsplit-half RoPEを使用します。RoPE表とマスクを共有し、固定容量のKVキャッシュでCUDA Graphによる逐次生成を実行します。全体Attentionは回転済みキーを再利用し、スライディングAttentionはリング内のキーを元の実装と同じローカル座標で回転します。KV・RoPE・CUDA Graphは翻訳1回だけに属し、翻訳後に破棄します。`--disable-cuda-graphs` または `--disable-comfy-compiler` 指定時は通常実行します。

FP32正規化・重みのoffset・元のdtypeへの変換順序を維持しますが、融合演算の丸めやAttentionバックエンドの差により、Transformers参照経路と生成トークンが完全一致する保証はありません。新経路の通常実行とCUDA Graph実行は同じ生成トークンになることを検証しています。通常のBF16・FP16・FP32モデルとCPU経路は引き続きTransformersで生成します。

RTX 5070 Ti / 0.8B NVFP4で、GPUライブラリ初期化後の同じ入力・128生成トークンの比較はTransformers経路7.33秒、新経路の通常実行6.36秒、CUDA Graph使用時0.60秒でした（生成のみ。Graphの準備・キャプチャを含む）。別の216文字の例文によるロード込み比較は、初期化後の旧経路7.48秒／新経路1.89秒、新経路の初回5.58秒でした。こちらは生成結果の長さも異なるため、固定トークン数の比較とは区別します。ComfyUI停止中の単独呼出しでの測定であり、以前の305文字の原文や実Queueでの時間とは比較条件が異なります。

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

## モデル配置

```text
ComfyUI/models/LLM/
├─ plamo/
│  ├─ plamo-3-translate-0.8b-Q4_K_M.gguf
│  ├─ plamo-3-translate-0.8b-NVFP4.safetensors
│  └─ 任意の名前.safetensors
└─ 大きいモデル/
   ├─ model.safetensors.index.json
   ├─ model-00001-of-00002.safetensors
   └─ model-00002-of-00002.safetensors
```

ファイル名と階層は任意です。GGUF・単体Safetensorsはルートからの相対ファイル名で選択し、分割Safetensorsは `model.safetensors.index.json` のあるフォルダー名で選択します。以前の `config.json` と `model.safetensors` を揃えたフォルダー指定も維持します。

Safetensors単体からレイヤー数・隠れ次元・Attentionヘッド数・語彙数等を読み取り、PLaMo 3 Translate共通の推論設定と組み合わせます。同じフォルダーの `config.json` があればRoPE等の推論設定だけを読みます。`auto_map` やモデルフォルダー内のPythonコードは実行しません。重みは `safetensors.safe_open` でロードします。

必要な公式実装・共通トークナイザーは `plamo_support/` に同梱し、SHA-256を照合してローカルから使用します。取得元は[PFN公式リビジョン](https://huggingface.co/pfnet/plamo-3-translate-0.8b/tree/c5a33c561bc6a4fbac38c3460bbb384e15c0b231)です。モデル重みは同梱していません。同梱物のライセンスは [英語](plamo_support/LICENSE_en)・[日本語](plamo_support/LICENSE_ja) を参照してください。

モデル名は `models/LLM` 相対で保存し、外部パス参照を拒否します。モデル追加後はノード定義を更新するかComfyUIを再起動してください。「モデル未配置」の場合は配置先・必要ファイル・リビジョンを確認してください。

単体Safetensorsにはモデル側のPython実装やトークナイザーファイルを追加する必要はありません。ルート外へのパス・シンボリックリンク・分割indexからの越境参照はロード時にも拒否します。検証とロードの間にローカルの別プロセスがファイルを差し替える競合までは防ぎません。

## 使い方

1. `text/translation` → `PLaMo Translate` を追加します。
2. 入力言語（既定 `Auto`）、原文、翻訳先言語（既定は英語）、モデル、実行デバイス（既定 `GPU`）を選びます。
3. 必要ならSTRINGノードを `glossary` と `context` に接続します。
4. 「翻訳」で対象と必要な上流だけを標準Queueへ登録します。通常Queueも同じ翻訳処理です。

表示順は入力言語、原文、翻訳先言語、翻訳ボタン、読み取り専用の翻訳結果、モデル、実行デバイスです。原文の接続入力にも対応します。実行デバイスは保存値の末尾に追加しており、未指定の古いワークフロー／API入力ではGPUを使用します。

入力言語・原文・翻訳先言語・モデル・デバイスをワークフローへ保存します。フロントエンド1.45.21で表示専用ウィジェットの位置に残る保存配列の空きを除去し、保存と再読み込みでモデル選択が初期化されないようにしています。以前の空きを含む保存形式も読み込み前に補正します。

GGUFのGPU選択では全レイヤーのGPUオフロードを指定し、CPU選択ではレイヤーとK/Q/Vのオフロードを無効にします。SafetensorsのGPU選択はComfyUIのGPU設定に従います。GPUが利用できない場合は原因を表示し、CPUへ自動的に切り替えません。CPUを使う場合はプルダウンで選択してください。デバイスを変更しても表示済みの翻訳結果は保持し、変更前の遅延結果では上書きしません。

`glossary` は1行に `原語,訳語`。空行は無視し、最初の半角カンマ `,` で区切り、両側の外側の空白を除きます。訳語内の残りのカンマはそのまま保持します。不正行・重複原語は行番号付きエラーです。用語はモデルへの誘導であり、採用を保証しません。`context` は用途や前後関係を渡します。未接続や空白だけのオプションはPFML3から省きます。

出力は `text`（原文を空白・改行ごと保持）、`transrate_text`（仕様の綴り）の順です。空白だけの原文は推論せず空の訳文を返します。

手動ボタンは重複登録を防ぎ、編集中のグラフを変更せず依存だけのプロンプトを `partialExecutionTargets` 付きで送信します。結果は標準履歴から実行ID・ノードID・ワークフローID・現在の依存入力を照合して表示します。通常Queueの結果表示はそのQueue完了後です。原文・言語・モデル・デバイス・上流入力を変更しても翻訳結果は保持します。次の実行待ち・実行中も保持し、受け入れ可能な実行結果が届いたときに更新します。ボタンと結果欄は位置依存のウィジェット値として保存しません。

独自HTTP実行ルートはありません。UI出力を持つ出力ノードなので、通常Queueでは下流がなくても実行対象になります。モデル更新情報をComfyUIのフィンガープリントに含めます。独自の訳文・モデル常駐キャッシュは持たず、推論を直列化し、要求ごとにモデルを解放します。

コンテキストは最大8,192トークン、出力は最大4,096トークン（残りコンテキストが少なければその範囲）です。入力超過と出力打ち切りはエラーで通知します。両形式で[公式PFML3・停止条件](https://huggingface.co/pfnet/plamo-3-translate-0.8b#pfml3-prompt-format)を使い、原文・用語・文脈内の制御トークン表記は文字としてエンコードします。

## 検証範囲

対象: Windows / Python 3.13.12 / 実稼働frontend 1.45.21 / Torch 2.14.1+cu130。インストール済みパッケージのfrontend 1.59.6とは異なり、起動設定のカスタムフロントエンドが配信されています。

- 単体テスト: V3登録・スキーマ・空入力・原文保持・用語集・PFML3・制御トークン表記・モデル更新・パス拒否・依存不足・GGUF呼び出しと解放。これらのノード推論はモックです。小型の実モデルでAttentionの参照比較、ウィンドウを跨ぐKV更新、CUDA Graphと通常実行の一致、EOS停止・中断も検証します。
- UI模擬テスト: 依存だけの送信、連打防止、上流編集後の遅延結果拒否、通常Queue結果、別タブ・旧実行結果の拒否、エラー表示、保存対象ウィジェット順。
- 配信中のfrontend 1.45.21の保存・復元規則を再現し、全入力の保存／再読込を5回繰り返して維持されること、旧形式・デバイス追加前の形式・サブグラフ定義の補正、現行形式の保存値を変更しないことを確認しています。実ブラウザーでのリロード操作は未確認です。
- `llama-cpp-python 0.3.38` をWindows上でCUDA対応ビルドし、公式Q4_K_MをCPUでロード・翻訳しました。日本語↔英語をAuto・明示言語指定の4通りで確認済みです。単独バックエンド呼び出しはモデルロードを含め約1.5〜2秒でした。更新したComfyUIのPython環境でも、ノードの `execute` から用語集・文脈付き翻訳に成功しました。
- Transformers 5.23.0で、ユーザー配置済みの単体 `plamo/plamo-3-translate-0.8b-NVFP4.safetensors` が一覧に表示され、対応GPUで翻訳できることを確認しています。以前のCPU展開経路は削除しました。
- BF16・FP16・FP32については、小さい実Safetensorsファイルをロードし、すべての重みのdtypeが保持されることを確認しています。公式BF16チェックポイントそのものの実機確認とは区別しています。
- RTX 5070 Ti環境で0.8B Q4_K_M GGUFのGPU／CPU実行、0.8B NVFP4 SafetensorsのGPU実行を確認しています。デバイスの既定値・手動送信・保存順序・デバイス変更後の遅延結果拒否は単体／UI模擬テストで確認しています。実ブラウザーでのプルダウン操作・保存再読込は未確認です。
- NVFP4 GPU経路の64個のLinearはQuantizedTensorのまま保持されます。PyTorchのGPU割り当ては旧展開経路の約3,436MiBから約1,037MiBへ減少しました。短文と長文では生成時間が異なるため、短文の結果だけでは速度を評価できません。
- トークンIDは実原文・無作為文字列を含む11,011件で公式実装と一致しました。継続用テストでも制御トークン・空白・繰り返し・未知Unicode文字・無作為語彙の一致を検証します。
- GPU翻訳中のComfy KitchenのNVFP4展開関数を禁止した状態で、新しいCUDA Graph経路の日本語→英語（用語集・文脈付き）と英語→日本語の翻訳を確認しました。翻訳終了後のPyTorch GPU割り当ては両方とも64MiBで、モデル・KV・CUDA Graphを要求間に保持していません。
- 実行エンジン検証は既存環境の `OPENSSL_Uplink: no OPENSSL_Applink` でimport途中に停止しました。実Queueの上流解決・下流非実行・キャッシュ更新は未検証です。
- 0.8B・2B・8B・31B相当の構成推定をBF16/NVFP4のヘッダーでテストしています。大サイズの実重みロード、分割モデルの実推論、用語採用率、実ブラウザーの保存・再読込・複数ノード・サブグラフ・Classic/Nodes 2.0は未検証です。モデル重みはユーザー配置済みのものを使用し、取得していません。

ComfyUIルートで実行:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s custom_nodes\ComfyUI-PLaMo-Translate\tests -p "test_*.py" -v
node --experimental-vm-modules --test custom_nodes\ComfyUI-PLaMo-Translate\tests\frontend.test.cjs
.\venv\Scripts\python.exe custom_nodes\ComfyUI-PLaMo-Translate\tests\check_execution.py
```

最後のコマンドは実ComfyUI実行エンジンを使い、モデル推論だけをモックにします。サーバー・画像生成・モデル取得は起動しません。GUI確認を代替しません。

モデルは[PFNのライセンス](https://huggingface.co/pfnet/plamo-3-translate-0.8b#license)に従って使用してください。
