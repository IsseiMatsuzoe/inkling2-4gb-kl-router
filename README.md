# Inkling 2 Mini 4GB VRAM Optimization — KL-Distilled Router Concentration

<p align="center">
  <strong><a href="#english">English</a></strong> &nbsp;|&nbsp; <strong><a href="#日本語">日本語</a></strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/Issei-s2k/Inkling-2-Mini-KLRouter-4GB"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20%26%2025MB%20Patch-yellow" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/Base-Inkling--2--Mini%20(26.4B%20Looped%20MoE)-purple" alt="Base Model">
  <img src="https://img.shields.io/badge/Tested-RTX%20500%20Ada%204GB%20%2B%20Intel%20NPU-green" alt="Hardware">
  <img src="https://img.shields.io/badge/GGUF%20Size%20Delta-%2B0.0%20MB%20(25.46%20MB%20Patch)-orange" alt="Patch Size">
</p>

![Real-PC Benchmark Chart](assets/benchmark_chart.png)

---

<a id="english"></a>
## English

### Overview

This project optimizes **Inkling 2 Mini (26.4B Looped MoE)** to run fast at **64K context** on a commercial Windows laptop (**4GB VRAM** + **32GB single-channel RAM** + **Intel Core Ultra 7 NPU**) while leaving >10 GB RAM free for everyday apps.

Instead of fine-tuning experts or re-quantizing the whole model, we apply **Pure Forward KL Self-Distillation** to **only the 24 MoE router matrices (`0.027%` of parameters)** so activations concentrate into the ~382–389 experts that actually fit inside 4GB VRAM under `4gbVramStrata`.

### Key Results (ThinkPad P14s Gen 5 / RTX 500 Ada 4GB / `4gbVramStrata v0.2.0`)

- **+25.4% faster 39.3K long-context decode** (`14.2 → 17.8 tok/s`, lossless `tail-skip 0`) and **-53.8% CPU expert latency** (`41.1 → 19.0 ms/tok`).
- **Up to 28.4 tok/s** with **92.7% VRAM expert hit rate** in turbo mode (`tail-skip 4`), passing all local coding & compression checks.
- **Top-400 real-PC expert coverage:** `54.12% → 78.82%` (**+24.70 pt**) with **`+0.0 MB` GGUF size overhead** (`9.139 GB` unchanged).
- **Quality preserved (25-task Hard + Compression suite):** Hard Tool **5/5**, Hard RAG **5/5**, Hard Coding **4/5**, Hard JP **4/5**, Compression **97%**, Runaway **0**, Empty **0**, `<|end_message|>` leaks **0**.
- **Universal 25.46 MB Delta Patch:** Applies directly to official `UD-Q2_K_XL` or compatible `inkling2` GGUF derivatives locally in ~1–3 minutes — no 53 GB BF16 merge required.

### Why Pure KL Self-Distillation? (Engineering Story)

1. **Profiling the Real Bottleneck:** On 4GB VRAM + single-channel DDR5, `4gbVramStrata` caches ~382–389 / 3,072 routed experts in VRAM. Unmodified `Inkling 2 Mini` activates 3,070/3,072 experts (`Top-400 = 54.1%`), so CPU expert misses account for **55–67%** of decode time.
2. **Windows WDDM Fix:** Isolated an output-corruption bug in `4gbVramStrata v0.2.0` on Windows WDDM to `STRATA_FOURGBVRAM_BELL=1`; setting **`STRATA_FOURGBVRAM_BELL=0`** resolves it completely.
3. **Why SFT Failed (Phase 5 Ablation):** Training routers with standard SFT cross-entropy + cache penalty boosted VRAM hits, but shifted token calibration — causing thinking runaways, `<|end_message|>` stop-token leaks, and ContextCompression accuracy dropping from `100% → 40%`.
4. **KL Self-Distillation Breakthrough (Phase 5.5):** Replacing SFT with exact Top-64 teacher logit distillation (`KL(p_frozen_base || p_student)`) + Hot-408 cache concentration (`Core L06..L17 top-26` + `Shell top-8`) lets redundant cold experts move into VRAM while strictly anchoring specialized coding, tool-calling, and stop-token probabilities to the base model.

### System Architecture

```mermaid
flowchart LR
    User["User / Agent Client<br/>(Hermes / OpenAI / Anthropic API)"] --> TUI["Interactive Control TUI<br/>(src/inkling_tui.py)"]
    User -->|":18080 /v1/chat/completions"| Strata["4gbVramStrata v0.2.0<br/>(STRATA_FOURGBVRAM_BELL=0)"]
    User -->|":18082 /v1/memory/search & /v1/embeddings"| NPU["Intel NPU Memory Server<br/>(OpenVINO 2026.5 / 8.6 ms / 0 VRAM)"]

    subgraph Laptop ["Commercial 4GB VRAM Laptop (ThinkPad P14s Gen 5)"]
        iGPU["Intel iGPU<br/>OS & Browser Rendering"]
        Strata --> dGPU["RTX 500 Ada 4GB VRAM<br/>Dense + 64K FP8 KV + 382 Hot Experts<br/>(Hit Rate: 54% → 79~93%)"]
        Strata --> CPU["Core Ultra 7 CPU + 32GB RAM<br/>Cold Experts (mmap, RAM +1.9~5.2GB)"]
        NPU --> AIBoost["Intel AI Boost NPU<br/>multilingual-e5-small FP16 [1,128]"]
    end
```

### Benchmarks

#### 1. Real-PC Speed & VRAM Hit Rate (`64K Context`, `FP8 Hybrid KV`, `6 CPU Threads`)

| Workload | Baseline `UD-Q2_K_XL` (`ts=0`) | **KLRouter (`ts=0`, Lossless)** | **KLRouter (`ts=4`, Turbo)** |
| :--- | :---: | :---: | :---: |
| **Top-400 Expert Coverage** | `54.12%` | **`78.82%` (+24.70 pt)** | `74.68%` |
| **JP Chat (warm)** | `23.1 tok/s` (Hit `70.8%`) | **`25.7 tok/s` (+11.3%)** / Hit **`84.1%`** / CPU `-41.5%` | **`28.2 tok/s`** / Hit **`92.7%`** / CPU `6.3 ms` |
| **Coding 1.5K** | `19.8 tok/s` (Hit `71.2%`) | **`21.2 tok/s`** / Hit `75.7%` / PASS | **`25.9 tok/s`** / Hit `89.2%` / PASS |
| **Intel NPU RAG E2E** (NPU `31 ms`) | `17.4 tok/s` (Hit `56.8%`) | **`21.1 tok/s` (+21.3%)** / Hit `68.0%` / PASS | **`26.6 tok/s`** / Hit `79.7%` / PASS |
| **19.5K Long-Context Needle** | `16.2 tok/s` (Hit `64.2%`) | **`19.5 tok/s` (+20.4%)** / Hit **`78.4%`** / PASS | **`24.3 tok/s`** / Hit **`91.8%`** / PASS |
| **39.3K Long-Context Needle** | `14.2 tok/s` (Hit `59.5%`, CPU `41.1 ms`) | **`17.8 tok/s` (+25.4%)** / Hit **`79.8%`** / CPU **`19.0 ms` (-53.8%)** / PASS | — |
| **Hermes Context Compression** | `18.5 tok/s` (Hit `66.0%`) | **`22.8 tok/s` (+23.2%)** / Hit **`80.2%`** / PASS | **`27.0 tok/s`** / Hit **`93.1%`** / PASS |
| **`<\|end_message\|>` Leaks** | `0` | **`0`** | **`0`** |

Full logs: [results/phase55_final_realpc_ab.md](results/phase55_final_realpc_ab.md)

#### 2. 25-Task Quality Gate (`llama-server`, Hard 20 + Hermes Compression 5)

| Variant | Method | Patch Size | Top-389 Hit% | Coding | Tool | RAG | JP | Comp Fact% | Runaway / Empty | Leaks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `UD-Q2_K_XL` | Pretrained | — | `35.74%` | 5/5 | 5/5 | 5/5 | 4/5 | 100% | 0 / 0 | 0 |
| Phase 5B *(ablation)* | SFT + Cache | 550 MB | `57.84%` | 3/5 | 4/5 | 3/5 | 4/5 | 40% | 2 / 6 | Yes |
| **Phase 5.5A (`kl_balanced`)** | **Pure KL + Cache** | **25.46 MB** | **`60.99%`** | **4/5** | **5/5** | **5/5** | **4/5** | **97%** | **0 / 0** | **0** |

Full logs: [results/phase55_kl_comparison.md](results/phase55_kl_comparison.md)

#### 3. Intel NPU Embedding Server (`intfloat/multilingual-e5-small`, Static `[1, 128]`)

| Device | Avg Latency | Throughput | RAM Delta | Top-1 Retrieval |
| :--- | :---: | :---: | :---: | :---: |
| CPU (Core Ultra 7 155H) | `43.52 ms` | `23.0 QPS` | `+582.9 MB` | `3/3` |
| Intel iGPU (`GPU.0`) | `6.94 ms` | `144.1 QPS` | `+1228.4 MB` | `3/3` |
| **Intel NPU (`Intel AI Boost`)** | **`8.60 ms` (5× vs CPU)** | **`116.3 QPS`** | **`+513.3 MB` (-715 MB vs iGPU)** | **`3/3` (`cos=0.999999`)** |

### Quickstart

#### 1. Download Ready-to-Run GGUF or Apply the 25.46 MB Universal Router Patch

Download `Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf` (`9.14 GB`) or `phase55a_kl_balanced_delta.npz` (`25.46 MB`) from **[Issei-s2k/Inkling-2-Mini-KLRouter-4GB](https://huggingface.co/Issei-s2k/Inkling-2-Mini-KLRouter-4GB)**.

```bash
pip install numpy
pip install --no-deps "git+https://github.com/ggml-org/llama.cpp.git#subdirectory=gguf-py"

# Official Inkling-2-Mini UD-Q2_K_XL (recommended scale: 1.0)
python src/apply_surgical_patch.py \
  --base path/to/Inkling-2-Mini-UD-Q2_K_XL.gguf \
  --patch path/to/phase55a_kl_balanced_delta.npz \
  --out path/to/Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf \
  --router-scale 1.0 --lora-scale 0.0
```

> **Note for derivatives:** Compatible `inkling2` GGUF derivatives share bit-exact router weights (`max_abs_diff = 0.0`), so the same 25.46 MB patch works with `--router-scale 0.75`.

#### 2. Launch the Interactive TUI (Windows)

Copy `config.example.json` to `config.json`, fill in your local `strata_root` / `models_root`, and run:

```powershell
.\inkling-tui.bat
```

- **`↑` / `↓`**: Move cursor &nbsp;|&nbsp; **`Space`**: Select / toggle &nbsp;|&nbsp; **`Enter`**: Instant load / hot-switch model &nbsp;|&nbsp; **`q`**: Exit TUI (keep servers alive) &nbsp;|&nbsp; **`Shift+Q`**: Stop all & exit.

---

<a id="日本語"></a>
## 日本語

### 概要

市販の Windows ノートPC（**VRAM 4GB / RAM 32GB×1 シングルチャネル / Intel Core Ultra 7 NPU**）上で、普段使いのアプリを開いたまま（空き RAM 10GB 以上を維持しつつ）**26.4B Looped MoE（Inkling 2 Mini）を 64K コンテキストで高速・無劣化に動かす**ための最適化プロジェクトです。

モデル全体の再学習や再量子化は行わず、**24 層の MoE ルーター重み（全パラメータのわずか `0.027%`）のみ**を **純粋な KL 自己蒸留＋キャッシュ集中化損失** で最適化しました。

### 主な成果（ThinkPad P14s Gen 5 / RTX 500 Ada 4GB 実測）

- **39.3K 長文デコードが +25.4% 高速化**（`14.2 → 17.8 tok/s`、`tail-skip 0` 完全無劣化）、ボトルネックだった **CPU エキスパート遅延を -53.8% 削減**（`41.1 → 19.0 ms/tok`）。
- **ターボモード（`tail-skip 4`）で最大 28.4 tok/s・VRAM ヒット率 92.7%**（ローカル品質テスト全通過）。
- **実機 Top-400 エキスパート集中度:** `54.12% → 78.82%`（**+24.70 pt**）、GGUF ファイルサイズ増 **+0.0 MB**（`9.139 GB` のまま）。
- **25問高難度＋圧縮評価で品質を維持:** Hard Tool **5/5** / Hard RAG **5/5** / Hard Coding **4/5** / Hard JP **4/5** / 圧縮事実保持 **97%** / 思考暴走 **0** / 空回答 **0** / `<|end_message|>` 漏れ **0**。
- **汎用 25.46 MB 差分パッチ:** 53GB の BF16 マージ不要で、公式 `UD-Q2_K_XL` や互換派生 GGUF へローカル PC 上で直接適用可能（他テンソルは bit-exact に完全温存）。

### 工夫したポイント（課題発見 → 失敗分析 → 解決）

1. **実機プロファイリングによるボトルネック特定:**
   - 4GB VRAM に収まるエキスパートは `382〜389 / 3,072` 枠なのに対し、素のモデルは `3,070/3,072` へ広く分散（Top-400 わずか `54.1%`）。単チャネル RAM からの CPU 計算が生成時間の **55〜67%** を占めていました。
   - 副産物として、`4gbVramStrata v0.2.0` の Windows WDDM 環境で発生する出力破損の原因が `STRATA_FOURGBVRAM_BELL=1` であることを切り分け、`BELL=0` で完全解消しました。
2. **SFT 学習の失敗原因を突き止め、純 KL 自己蒸留へピボット:**
   - 最初に SFT（Cross-Entropy）＋キャッシュ損失で学習した Phase 5 では、SFT 由来の確率分布シフトにより **圧縮精度が `100% → 40%` に低下し、終了トークン `<|end_message|>` 漏れや思考暴走** が発生しました。
   - Phase 5.5 では SFT ラベル損失を全廃し、**凍結ベースモデルの Top-64 確率分布との KL ダイバージェンス最小化 ＋ Hot-408 集中化損失** のみに変更。結果、「代替可能な Cold Expert だけを VRAM 内へ寄せつつ、専門性や終了判定が必要なトークンは元モデルの分布を厳格に維持する」挙動が実現し、**圧縮 97%・暴走 0・漏れ 0** と大幅な高速化を両立しました。
3. **Intel NPU 記憶サーバ＋専用 TUI による実運用パッケージ化:**
   - 埋め込み検索（`multilingual-e5-small`）を **Intel NPU（平均 8.60 ms / CPU の 5倍速 / VRAM 消費 0 MB）** に分離し、矢印キー＋`Space`＋`Enter` だけでモデルの起動・停止・ホット切替ができる軽量 TUI（[src/inkling_tui.py](src/inkling_tui.py)）を同梱しています。

### 使い方（クイックスタート）

1. **最適化済み GGUF の取得、または 25.46 MB 差分パッチの適用**
   - モデル本体（`9.14 GB`）および汎用パッチ（`25.46 MB`）は **[Hugging Face: Issei-s2k/Inkling-2-Mini-KLRouter-4GB](https://huggingface.co/Issei-s2k/Inkling-2-Mini-KLRouter-4GB)** から取得できます。
   ```powershell
   pip install numpy
   pip install --no-deps "git+https://github.com/ggml-org/llama.cpp.git#subdirectory=gguf-py"

   python src/apply_surgical_patch.py `
     --base path\to\Inkling-2-Mini-UD-Q2_K_XL.gguf `
     --patch path\to\phase55a_kl_balanced_delta.npz `
     --out path\to\Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf `
     --router-scale 1.0 --lora-scale 0.0
   ```
   ※ 互換性のある派生 GGUF（24層ルーター一致モデル）へ適用する場合は `--router-scale 0.75` を推奨します。
2. **TUI コントローラの起動（Windows）**
   - `config.example.json` を `config.json` にコピーして `strata_root` と `models_root` を設定し、`.\inkling-tui.bat` を実行してください。
   - OpenAI 互換 API は `http://127.0.0.1:18080/v1`、Intel NPU 記憶DB / Embedding API は `http://127.0.0.1:18082/v1` で立ち上がります。

---

## Repository Structure

```text
├── assets/benchmark_chart.png              # Real-PC Decode & VRAM Hit% comparison chart
├── data/hot_experts_profile.json           # Real-PC 4GB VRAM Hot-Expert profile (RTX 500 Ada)
├── eval/
│   ├── eval_hard.json                      # 20-task Hard suite (Coding/Tool/RAG/JP)
│   └── eval_compression.json               # 5-task Hermes ContextCompression suite
├── results/
│   ├── phase55_kl_comparison.md            # 25-task Colab evaluation report
│   └── phase55_final_realpc_ab.md          # Real-PC 4gbVramStrata A/B report
├── src/
│   ├── apply_surgical_patch.py             # Universal GGUF surgical delta patcher
│   ├── inkling_tui.py                      # Keyboard-driven TUI controller (Strata + NPU)
│   └── npu_memory/                         # Intel NPU OpenVINO embedding & SQLite RAG server
├── training/
│   ├── run_phase55_kl_router.py            # Pure KL Self-Distillation router training script
│   └── run_phase5_router_concentration.py  # Shared router/GGUF utilities & Phase 5 SFT ablation
├── config.example.json                     # Local path template for TUI
├── inkling-tui.bat                         # Windows launcher for TUI
├── MODEL_CARD_HF.md                        # Hugging Face model card
└── LICENSE                                 # Apache-2.0
```

## License & Acknowledgments

- Released under **Apache-2.0**.
- Built on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata), and [`llm-jp/llm-jp-4.1-thinking-sft-data`](https://huggingface.co/datasets/llm-jp/llm-jp-4.1-thinking-sft-data).
