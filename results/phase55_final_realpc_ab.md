# Phase 5.5 最終実機ベンチマーク: 公式版 & 無検閲Heretic版 × 純KL蒸留ルーター集中化

- **計測日時 (UTC):** `2026-12-13T17:31:53.727570+00:00`
- **パッチ:** `patches/phase55a_kl_balanced_delta.npz` (`25.46 MB`, 24層 F32 ルーターのみ, GGUFサイズ増 **+0.0 MB**)
- **環境:** ThinkPad P14s Gen 5 (RTX 500 Ada 4GB VRAM / 32GB×1 RAM / Intel NPU OpenVINO 2026.5) / `4gbVramStrata v0.2.0` (`BELL=0`, 64K FP8 Hybrid KV, `--attn-requant q5_k --loop-bf16`)
- **Idle 空きRAM:** `16.441 GB` / `31.509 GB`

## 1. 構成別サマリー（VRAM枠・RAM消費・Top-400集中度・終了トークン漏れ）

| Arm | Model | tail-skip | Load (s) | VRAM Experts | Top-400集中度 | 合計RAM消費増 (GB) | 空きRAM残 (GB) | 品質チェック | `<|end_message|>`漏れ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`official_base_ts0`** | `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 0 | 12.8 | 389/3072 | **54.12%** | 2.13 | 14.307 | **6/6 PASS** | **0** |
| **`official_kl_ts0`** | `Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf` | 0 | 10.3 | 382/3072 | **78.82%** | 1.85 | 14.591 | **5/6 PASS** | **0** |
| **`official_kl_ts4`** | `Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf` | 4 | 4.7 | 382/3072 | **74.68%** | 5.24 | 11.204 | **5/5 PASS** | **0** |
| **`heretic_base_ts0`** | `Inkling-2-Mini-Heretic-UD-Q2_K_XL.gguf` | 0 | 10.0 | 389/3072 | **50.47%** | 1.81 | 14.635 | **4/5 PASS** | **0** |
| **`heretic_kl_ts0`** | `Inkling-2-Mini-Heretic-UD-Q2_K_XL-KLRouter.gguf` | 0 | 8.9 | 382/3072 | **79.19%** | 1.9 | 14.543 | **5/6 PASS** | **0** |

## 2. ワークロード別 Before/After（Decode速度・VRAM Hit%・CPU Experts遅延）

| Arm | Test | Prompt Tok | Prefill (tok/s) | **Decode (tok/s)** | **VRAM Hit%** | **CPU Experts (ms/tok)** | KV (VRAM/RAM MiB) | Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `official_base_ts0` | `jp_chat_cold` | 66 | 1.3 | **18.6** | **68.1%** | **163.1** | 96.0/0.0 | - |
| `official_base_ts0` | `jp_chat_warm` | 61 | 57.8 | **23.1** | **70.8%** | **22.4** | 96.0/0.0 | - |
| `official_base_ts0` | `coding_medium_1.5k` | 1561 | 415.7 | **19.8** | **71.2%** | **27.4** | 96.0/0.0 | PASS |
| `official_base_ts0` | `npu_rag_e2e` | 704 | 267.1 | **17.4** | **56.8%** | **45.1** | 96.0/0.0 | PASS (NPU 111.77ms) |
| `official_base_ts0` | `needle_16k` | 19503 | 514.1 | **16.2** | **64.2%** | **36.5** | 416.0/0.0 | PASS |
| `official_base_ts0` | `needle_32k` | 39347 | 438.0 | **14.2** | **59.5%** | **41.1** | 672.0/0.0 | PASS |
| `official_base_ts0` | `gate_hard_coding_01` | 389 | 130.6 | **19.9** | **63.7%** | **30.0** | 672.0/0.0 | PASS |
| `official_base_ts0` | `gate_comp_03` | 753 | 193.5 | **18.5** | **66.0%** | **34.6** | 96.0/0.0 | PASS |
| `official_kl_ts0` | `jp_chat_cold` | 66 | 2.7 | **18.8** | **77.4%** | **110.5** | 96.0/0.0 | - |
| `official_kl_ts0` | `jp_chat_warm` | 61 | 66.8 | **25.7** | **84.1%** | **13.1** | 96.0/0.0 | - |
| `official_kl_ts0` | `coding_medium_1.5k` | 2603 | 22.7 | **21.2** | **75.7%** | **25.2** | 96.0/0.0 | PASS |
| `official_kl_ts0` | `npu_rag_e2e` | 704 | 294.5 | **21.1** | **68.0%** | **31.9** | 96.0/0.0 | PASS (NPU 31.68ms) |
| `official_kl_ts0` | `needle_16k` | 19503 | 530.4 | **19.5** | **78.4%** | **21.8** | 416.0/0.0 | PASS |
| `official_kl_ts0` | `needle_32k` | 39347 | 449.7 | **17.8** | **79.8%** | **19.0** | 672.0/0.0 | PASS |
| `official_kl_ts0` | `gate_hard_coding_01` | 2711 | 24.1 | **22.1** | **80.5%** | **19.6** | 96.0/0.0 | FAIL |
| `official_kl_ts0` | `gate_comp_03` | 753 | 246.0 | **22.8** | **80.2%** | **19.5** | 96.0/0.0 | PASS |
| `official_kl_ts4` | `jp_chat_cold` | 66 | 44.8 | **28.4** | **89.3%** | **8.1** | 96.0/0.0 | - |
| `official_kl_ts4` | `jp_chat_warm` | 61 | 64.5 | **28.2** | **92.7%** | **6.3** | 96.0/0.0 | - |
| `official_kl_ts4` | `coding_medium_1.5k` | 1561 | 452.7 | **25.9** | **89.2%** | **9.4** | 96.0/0.0 | PASS |
| `official_kl_ts4` | `npu_rag_e2e` | 704 | 308.5 | **26.6** | **79.7%** | **15.3** | 96.0/0.0 | PASS (NPU 30.72ms) |
| `official_kl_ts4` | `needle_16k` | 19503 | 542.4 | **24.3** | **91.8%** | **6.9** | 416.0/0.0 | PASS |
| `official_kl_ts4` | `gate_hard_coding_01` | 2711 | 38.2 | **26.5** | **90.4%** | **8.3** | 96.0/0.0 | PASS |
| `official_kl_ts4` | `gate_comp_03` | 1795 | 51.0 | **27.0** | **93.1%** | **6.1** | 96.0/0.0 | PASS |
| `heretic_base_ts0` | `jp_chat_cold` | 66 | 2.2 | **18.3** | **66.3%** | **116.4** | 96.0/0.0 | - |
| `heretic_base_ts0` | `jp_chat_warm` | 61 | 56.7 | **23.2** | **71.7%** | **22.0** | 96.0/0.0 | - |
| `heretic_base_ts0` | `coding_medium_1.5k` | 2603 | 19.2 | **19.0** | **69.3%** | **31.4** | 96.0/0.0 | PASS |
| `heretic_base_ts0` | `npu_rag_e2e` | 704 | 266.2 | **17.9** | **58.6%** | **43.8** | 96.0/0.0 | PASS (NPU 29.97ms) |
| `heretic_base_ts0` | `needle_16k` | 19503 | 513.7 | **15.8** | **61.8%** | **38.7** | 416.0/0.0 | PASS |
| `heretic_base_ts0` | `gate_hard_coding_01` | 389 | 129.3 | **19.6** | **69.4%** | **29.6** | 416.0/0.0 | FAIL |
| `heretic_base_ts0` | `gate_comp_03` | 753 | 203.1 | **18.4** | **65.7%** | **34.5** | 160.0/0.0 | PASS |
| `heretic_kl_ts0` | `jp_chat_cold` | 596 | 45.8 | **26.9** | **93.0%** | **6.1** | 96.0/0.0 | - |
| `heretic_kl_ts0` | `jp_chat_warm` | 61 | 55.6 | **23.3** | **82.2%** | **18.7** | 96.0/0.0 | - |
| `heretic_kl_ts0` | `coding_medium_1.5k` | 2603 | 27.6 | **21.7** | **77.9%** | **22.9** | 96.0/0.0 | PASS |
| `heretic_kl_ts0` | `npu_rag_e2e` | 704 | 299.8 | **22.8** | **76.6%** | **22.5** | 96.0/0.0 | PASS (NPU 29.35ms) |
| `heretic_kl_ts0` | `needle_16k` | 19503 | 530.0 | **20.1** | **82.5%** | **17.1** | 416.0/0.0 | PASS |
| `heretic_kl_ts0` | `needle_32k` | 39347 | 449.7 | **18.2** | **80.2%** | **19.0** | 672.0/0.0 | PASS |
| `heretic_kl_ts0` | `gate_hard_coding_01` | 2711 | 23.8 | **21.6** | **79.9%** | **20.3** | 96.0/0.0 | FAIL |
| `heretic_kl_ts0` | `gate_comp_03` | 1795 | 35.5 | **23.2** | **83.1%** | **17.4** | 96.0/0.0 | PASS |

## 3. 実測エキスパート集中度カーブ

- **`official_base_ts0`**: top_100=25.01%, top_200=37.52%, top_300=46.71%, top_400=54.12%, top_500=60.16%, top_600=65.24%, top_800=73.4%, top_1024=80.28%
- **`official_kl_ts0`**: top_100=36.52%, top_200=57.14%, top_300=70.93%, top_400=78.82%, top_500=82.66%, top_600=85.13%, top_800=88.87%, top_1024=91.85%
- **`official_kl_ts4`**: top_100=34.64%, top_200=54.39%, top_300=67.28%, top_400=74.68%, top_500=78.64%, top_600=81.39%, top_800=85.51%, top_1024=89.03%
- **`heretic_base_ts0`**: top_100=23.17%, top_200=34.94%, top_300=43.53%, top_400=50.47%, top_500=56.42%, top_600=61.48%, top_800=69.58%, top_1024=76.77%
- **`heretic_kl_ts0`**: top_100=37.08%, top_200=57.65%, top_300=71.27%, top_400=79.19%, top_500=83.02%, top_600=85.53%, top_800=89.24%, top_1024=92.2%

## 4. 生成回答プレビュー

### `official_base_ts0`
- `jp_chat_cold` (`wall=70.74s`, `think=552c`, `check=None`): コーヒーを片手に窓の外を眺めながら、深呼吸して肩の力を抜くのがおすすめです。少し歩き回って軽いストレッチをすると、会議の緊張がほどけて頭が整理できます。最後に、今日の小さな成果や次にやることを一つだけ紙に書き出すと、気分転換しながら前向きに切り替えられます。
- `jp_chat_warm` (`wall=17.45s`, `think=695c`, `check=None`): 4GBという小さな作業台に大きな本を置くのは難しいので、本を圧縮してポケットサイズにする工夫が一番です。つまり、少し精度を落として軽くしたモデルを使い、必要な部分だけを素早く読み込むようにすることです。結果として少し粗くなるけれど、ノートPCでも会話できるようになります。
- `coding_medium_1.5k` (`wall=55.28s`, `think=1437c`, `check=True`): ```python import sqlite3 import struct import math  class SimpleStore:     def __init__(self, path):         self.conn = sqlite3.connect(path)         self.conn.execute("""             CREATE TABLE IF NOT EXISTS chunks( 
- `npu_rag_e2e` (`wall=13.7s`, `think=437c`, `check=True`): Phase 4 Surgical GGUF Patching 後は **9.222 GB**、パッチしたテンソルは **168**、温存したテンソルは **576** です。
- `needle_16k` (`wall=60.44s`, `think=1015c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `needle_32k` (`wall=95.84s`, `think=962c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `gate_hard_coding_01` (`wall=101.08s`, `think=3662c`, `check=True`): ```python def calc(expr: str) -> float:     if not isinstance(expr, str):         raise ValueError("expr must be a string")      tokens = []     i = 0     while i < len(expr):         c = expr[i]         if c.isspace(): 
- `gate_comp_03` (`wall=65.09s`, `think=1520c`, `check=True`): # 構造化引き継ぎサマリー：NPU Embedding検証と運用方針  ## 目的 Intel NPU（Core Ultra 7 155H）への実モデル検証。遅延・メモリ食いすぎなら却下。  ## 検証結果（OpenVINO 2026.5.1 / 静的シェイプ `[1, 128]` / Meteor Lake NPU） モデル: `intfloat/multilingual-e5-small`（ONNX 470.3 MB） 保存先: `

### `official_kl_ts0`
- `jp_chat_cold` (`wall=38.62s`, `think=368c`, `check=None`): コーヒーを片手に、深呼吸しながら軽くストレッチして肩や首のこわばりをほぐすのがおすすめです。少し歩きながら窓の外を眺め、会議の余韻を一度言葉にして整理すると頭が切り替わりやすくなります。音楽を聴きながら、次のタスクを「今やること」と「保留」に分けて紙に書き出すと、気分転換と切り替えが同時に進みます。
- `jp_chat_warm` (`wall=20.62s`, `think=779c`, `check=None`): 4GBのGPUは「小さな作業机」みたいなもので、大きな本を全部置くことはできない。だからモデルを小さく・軽く（量子化）して、いま必要な部分だけ机に置き、残りは棚やCPUに戻すのがコツ。つまり「要点だけ机に置いて、残りは棚に戻す」工夫で、動かしながらも遅くなりすぎないようにする。
- `coding_medium_1.5k` (`wall=75.58s`, `think=3460c`, `check=True`): 以下は Python 標準ライブラリのみで実装した最小版です。float16 は `struct` の `'e'` 形式で BLOB として保存します（little-endian）。検索時は float16 をデコードして float32 相当でコサイン類似度を計算します。  ```python import math import sqlite3 import struct   class SimpleStore:     def _
- `npu_rag_e2e` (`wall=11.08s`, `think=368c`, `check=True`): Phase 4 Surgical GGUF Patching 後のファイルサイズは **9.222 GB**、パッチしたテンソル数は **168**、bit-exact で温存したテンソル数は **576** です。
- `needle_16k` (`wall=49.27s`, `think=582c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `needle_32k` (`wall=80.64s`, `think=376c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `gate_hard_coding_01` (`wall=153.92s`, `think=7114c`, `check=False`): ```python def calc(expr: str) -> float:     if not isinstance(expr, str):         raise ValueError("expr must be a string")      s = expr     n = len(s)     i = 0      def error(msg):         raise ValueError(msg)      d
- `gate_comp_03` (`wall=60.99s`, `think=1986c`, `check=True`): # 構造化引き継ぎサマリー（設計参照用）  ## 目的 Intel NPU（Core Ultra 7 155H / Meteor Lake）への載せ価値を実モデルで検証。遅延・メモリ食いすぎなら却下。  ## 検証結果（OpenVINO 2026.5.1、静的シェイプ [1, 128]、ONNX 470.3 MB） - モデル: `intfloat/multilingual-e5-small` → `D:\ai_models\npu_m

### `official_kl_ts4`
- `jp_chat_cold` (`wall=14.01s`, `think=504c`, `check=None`): コーヒーを片手に、深呼吸して肩を回しながらゆっくり歩くのがおすすめです。デスクを整理して視線を外に向け、会議の続きを一度立ち止まらせると頭が切り替わります。温かい飲み物を味わいながら、今日の優先順位を紙に書き出すと気分転換になります。
- `jp_chat_warm` (`wall=17.51s`, `think=770c`, `check=None`): 4GBは小さな冷蔵庫みたいなもので、全部の本を一度に置けないなら、本を薄く圧縮して必要なページだけ取り出す工夫が一番大事です。大きなモデルをそのまま入れず、小さく・量子化したモデルを選び、文脈は短く切り詰めて、必要な部分だけGPUに載せるイメージです。つまり「全部読ませようとせず、要点だけを小さく・薄く・少しずつ」動かすのがコツです。
- `coding_medium_1.5k` (`wall=62.8s`, `think=3029c`, `check=True`): 以下は Python 標準ライブラリのみで実装した最小クラスです。float16 は SQLite の BLOB として保存し、検索時は float32 に展開してコサイン類似度を計算します。VRAM/NPU/Hermes 連携は使わず、標準ライブラリのみで完結させます。  ```python import math import sqlite3 import struct   class SimpleStore:     def __
- `npu_rag_e2e` (`wall=10.04s`, `think=448c`, `check=True`): Phase 4 Surgical GGUF Patching 後のファイルサイズは **9.222 GB**、パッチしたテンソル数は **168**、bit-exact で温存したテンソル数は **576** です。
- `needle_16k` (`wall=44.02s`, `think=354c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `gate_hard_coding_01` (`wall=116.31s`, `think=7083c`, `check=True`): ```python import re  def calc(expr: str) -> float:     pos = 0     s = expr      def skip_ws():         nonlocal pos         while pos < len(s) and s[pos] in ' \t\n\r':             pos += 1      def peek():         skip_
- `gate_comp_03` (`wall=59.7s`, `think=3689c`, `check=True`): 構造化引き継ぎサマリー（設計参照用）  - 検証対象: Intel NPU（Core Ultra 7 155H / Meteor Lake）、`intfloat/multilingual-e5-small`（ONNX 470.3 MB）を `D:\ai_models\npu_models\multilingual-e5-small` に配置し、OpenVINO 2026.5.1 で静的シェイプ `[1, 128]` へ reshape。

### `heretic_base_ts0`
- `jp_chat_cold` (`wall=48.68s`, `think=666c`, `check=None`): コーヒーを片手に、窓の外を眺めながら深呼吸して、会議の内容を紙に書き出して整理するのがおすすめです。さらに、軽いストレッチや散歩をしながら、頭の中の雑音を手放すようにするとリフレッシュできます。
- `jp_chat_warm` (`wall=22.85s`, `think=907c`, `check=None`): 大きな本を無理に4GBの作業台に置くのではなく、まず「圧縮」して小さくする。   まるで大きな図書館の本を、要点だけの小さなまとめノートに変えて持ち歩くようなイメージ。   これが「量化」という工夫で、精度は少し下がるが、4GBでも動かせるようになる。
- `coding_medium_1.5k` (`wall=83.44s`, `think=2793c`, `check=True`): ```python import sqlite3 import math from array import array  class SimpleStore:     def __init__(self, path="store.db"):         self.conn = sqlite3.connect(path)         self.conn.execute(             "CREATE TABLE IF 
- `npu_rag_e2e` (`wall=13.46s`, `think=344c`, `check=True`): Phase 4 Surgical GGUF Patching 後は **9.222 GB**（base 9.139 GB から +83.3 MB）、パッチしたテンソルは **168**、bit-exact に温存したテンソルは **576** です。
- `needle_16k` (`wall=49.45s`, `think=343c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `gate_hard_coding_01` (`wall=141.82s`, `think=6013c`, `check=False`): ```python import re  def calc(expr: str) -> float:     s = expr     n = len(s)     pos = 0      def skip_ws():         nonlocal pos         while pos < n and s[pos].isspace():             pos += 1      def peek():       
- `gate_comp_03` (`wall=72.38s`, `think=2002c`, `check=True`): **目的**: Intel NPU (Core Ultra 7 155H) 実モデル検証（遅/メモリ食いなら捨てる）  **モデル**: `intfloat/multilingual-e5-small`（ONNX 470.3 MB）→ `D:\ai_models\npu_models\multilingual-e5-small`。Meteor Lake NPU向け静的シェイプ `[1, 128]` へ reshape。OpenVINO 

### `heretic_kl_ts0`
- `jp_chat_cold` (`wall=62.35s`, `think=1164c`, `check=None`): コーヒーを飲みながら、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、深呼吸をして、深呼吸... ではなく、
- `jp_chat_warm` (`wall=22.7s`, `think=970c`, `check=None`): 4GBのGPUは「小さな作業台」みたいなもので、大きな本を全部読み込むのは無理。 だから「本を縮小して、要点だけで読み始める」工夫が一番大事。 つまり、モデルを小さく/圧縮して、短い会話だけで動かすのがコツ。
- `coding_medium_1.5k` (`wall=75.91s`, `think=3088c`, `check=True`): 以下、標準ライブラリ（`sqlite3` / `struct` / `math`）だけの最小実装です。  ```python import sqlite3 import struct import math  class SimpleStore:     def __init__(self, path):         self.conn = sqlite3.connect(path)         self.conn.execut
- `npu_rag_e2e` (`wall=19.01s`, `think=829c`, `check=True`): Phase 4 Surgical GGUF Patching 後は **9.222 GB**、パッチテンソル **168 件**、温存テンソル **576 件**。
- `needle_16k` (`wall=49.75s`, `think=479c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `needle_32k` (`wall=83.89s`, `think=514c`, `check=True`): 本日の最終検証合言葉コードは `STRATA-INKLING-7429-NPU`、NPUポート番号は `18082` です。
- `gate_hard_coding_01` (`wall=147.39s`, `think=7416c`, `check=False`): ```python def calc(expr: str) -> float:     def skip():         while pos < len(expr) and expr[pos] == ' ':             pos = pos + 1      def peek():         return expr[pos] if pos < len(expr) else ''      def parse_ex
- `gate_comp_03` (`wall=70.09s`, `think=3158c`, `check=True`): # 構造化引き継ぎサマリー（設計参照用）  **目的**: Intel NPU（Core Ultra 7 155H / Meteor Lake）採用可否の検証結果を次ターンで参照。  **検証結果（実測）** - モデル: `intfloat/multilingual-e5-small`（ONNX 470.3 MB） - パス: `D:\ai_models\npu_models\multilingual-e5-small` - 静的シェ
