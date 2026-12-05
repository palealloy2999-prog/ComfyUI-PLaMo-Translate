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
GGUF版の方が速くて軽いですが対応するwheelが必要です。

**GGUF：**

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-gguf.txt
```

**NVFP4 / Safetensors：**

```powershell
.\venv\Scripts\python.exe -m pip install -r custom_nodes\ComfyUI-PLaMo-Translate\requirements-safetensors.txt
```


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

`モデル保持時間 (ms)`（`keep_alive`）は、翻訳終了後にモデルを保持する時間です。既定値の `0` は即解放、`30000` は30秒、`60000` は1分です。同じモデル・デバイスで再実行すると再読み込みを省略し、翻訳終了後から保持時間を数え直します。GGUF／Safetensorsの両方に適用されます。

保持するのはノード全体で共有する1モデル分です。別モデル・デバイスでの実行やモデルファイルの変更時は入れ替え、翻訳エラー・中断時も解放します。保持中はVRAMまたはRAMを使用します。DynamicVRAMによる自動オフロードの対象ではないため、画像生成へすぐにVRAMを譲りたい場合は `0` を使用してください。ComfyUIが翻訳結果をキャッシュから返した場合は翻訳処理が走らず、保持時間も延長されません。

必要に応じてSTRINGノードから `context` に文脈、`glossary` に用語集を接続します。用語集は1行に `原語,訳語` で入力します。

PLaMo Translate本体では、推論へ渡す際に訳語の末尾のカンマを削除します。途中のカンマは保持します。`原語,` や `原語`、`,訳語` のように有効な組にならない行は無視し、原語が重複した場合は最初の有効な組を使います。一般的なテキストノードから接続した場合も同じ処理です。この処理でエディターの編集内容や辞書ファイルは書き換えません。

`//` または `#` で始まる行（行頭の空白は無視）と、`/* ... */` の範囲はコメントとして除外します。ブロックコメントは複数行や行の途中にも書けます。閉じていないブロックコメントは末尾までコメント扱いです。コメントは編集・保存内容には残り、本体の用語集整形時だけ除外されます。

```text
管理画面,dashboard
会議,meeting
```

### CSV / TXTから用語集を読む

**PLaMo Glossary Filer** は、用語集ファイルの選択、読み込みを行う補助ノードです。
<img width="248" height="149" alt="image" src="https://github.com/user-attachments/assets/72beac98-159f-4865-9b2f-b3c25216571a" />

1. このカスタムノード内の `glossary/` フォルダーにCSV／TXTを置きます。例：`ComfyUI-PLaMo-Translate/glossary/glossary.csv`。
2. `text/translation` → **PLaMo Glossary File** を追加し、`用語集ファイル` のプルダウンで選択します。下層フォルダーも検索します。
3. 出力 `glossary` を **PLaMo Translate** の `glossary` に接続し、通常Queueまたは **翻訳** ボタンで実行します。

ワークフローに保存するのは選択したファイル名・文字コード・見出し行の設定だけです。辞書本文は必要な実行時に読み込み、ウィジェットや表示結果へ保存しません。空欄を選ぶと空の用語集を出力します。

選択した元ファイルを直接読みます。ファイルのコピー・アップロードは行いません。元ファイルを編集すると、次回実行時に変更が反映されます。ファイルを追加・削除した場合はブラウザを再読み込みして一覧を更新してください。別のPCでは同じファイルを `glossary/` 内の同じ位置に置けば使えます。以前のパス入力方式で保存したノードは、プルダウンからファイルを選び直してください。

- **CSV / TXT共通**：改行で1組ずつ区切り、各行の最初のカンマより前を原語、その後ろ全体を1つの訳文として使います。訳文は複数の単語を指定でき、途中・末尾のカンマも保持します。ダブルクオートは文字として扱い、CSVの引用符やセル内改行としては解釈しません。
- **文字コード**：`Auto` はBOM付きUTF-16に対応し、それ以外はUTF-8（BOMあり／なし）、CP932の順に読み込みを試します。必要に応じて文字コードを指定できます。
- **先頭の見出し行を除外**：見出し付きファイルの場合だけ有効にします。補助ノードは用語集の内容を解釈せず、そのまま本体へ渡します。本体が有効な組だけを取り出します。

```text
入力,翻訳1_1,翻訳1_2,翻訳1_3,翻訳1_4,翻訳1_5,翻訳1_6,
別の入力,別の訳文
```

補助ノードはこの行をそのまま渡し、本体は末尾のカンマを除いた `翻訳1_1,翻訳1_2,翻訳1_3,翻訳1_4,翻訳1_5,翻訳1_6` を訳文として使います。

### 用語集を編集・保存する

**PLaMo Glossary Editor** は、用語集ファイルの選択、読み込み、編集、保存を行う補助ノードです。。
<img width="323" height="329" alt="image" src="https://github.com/user-attachments/assets/537545b8-cc3d-4a4b-8c5e-8806994ceff4" />

1. プルダウンでファイルと読込文字コードを選び、**読み込み** を押すと、本文と保存ファイル名を表示します。ファイルを選ぶだけでは編集内容は変わりません。
2. テキスト欄を編集します。`glossary` 出力は、保存前でも**現在編集中の内容**を使います。Queue実行でファイルを読み直したり、保存したりはしません。
3. 保存ファイル名を指定して **保存** を押します。拡張子なしなら `.csv` を付け、`glossary/` 内へUTF-8で保存します。同名ファイルは上書きします。保存後はこのノードのプルダウン一覧も更新します。

新規作成はテキスト欄と保存ファイル名を入力して **保存** を押します。CSV／TXTは読み込み専用ノードと同じ1行 `原語,訳文全体` 形式です。編集中の内容は形式チェックや整形をせず、そのまま出力します。末尾カンマの削除と訳語のない行の除外はPLaMo Translate本体が推論時に行います。

**エディターの編集中テキストはワークフローJSONにも保存されます。** 辞書本文をワークフローに含めたくない場合は、ファイルを編集・保存した後、翻訳には **PLaMo Glossary File** を接続してください。

### セリフと言語指定

#### MiniMax H3のセリフと言語指定
`<b>[言語]セリフ</b>` の本文は、ノードの翻訳先とは別にラベルの言語へ翻訳します。`english` / `en` は英語、`japanese` / `japanease` / `ja` は日本語です。ほかの対応言語コード（`fr` など）も使えます。ラベルの大文字小文字と前後の空白は照合時だけ無視し、タグ・ラベル・ブロック境界の空白や改行は保持します。

ノードの翻訳先が英語の場合の例（訳文はモデルにより異なります）：

```text
入力:
彼女が手を振る。
<b>[english]おはようございます。</b>
<b>[japanease]こんにちは。</b>
<b>[ja]Good morning.</b>

出力例:
She waves.
<b>[english]Good morning.</b>
<b>[japanease]こんにちは。</b>
<b>[ja]おはようございます。</b>
```

明確な日英のセリフは言語を判定し、指定先と同じなら本文も保持します。漢字だけの短文や日英混在など、曖昧なセリフは入力言語を `Auto` として翻訳します。地の文にはノードの入力言語・翻訳先を使います。未対応ラベルや空白のみの本文を持つ完結ブロックはそのまま保持し、閉じていないタグは通常のテキストとして扱います。

半角ダブルクオート `"..."` の範囲は、前後の `"`・空白・改行・エスケープ表記も含めて保持します。
Krea2やANIMAなどで日本語として文字を表示したい場合などに使えます。

地の文とセリフの両方に適用し、`"<b>[english]こんにちは</b>"` のようにタグ全体を囲む場合は引用全体を保持します。`\"` は引用の区切りに数えず、閉じていない `"` は保護範囲を作りません。

```text
彼女は "発進準備完了" と告げる。
→ She announces "発進準備完了".

<b>[english]これは "秘密" です。</b>
→ <b>[english]This is "秘密".</b>
```

引用の外側は区間ごとに翻訳するため、接続部分の語順や自然さはモデルの出力に依存します。`context` と `glossary` は各翻訳区間へ適用されます。使い方は通常Queue・**翻訳** ボタンで共通です。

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
