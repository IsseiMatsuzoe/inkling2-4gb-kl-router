# Inkling 2 Mini 4GB VRAM Optimization — KL-Distilled Cache-Aware MoE Router Concentration

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Inkling--2--Mini%20(26.4B%20Looped%20MoE)-purple)](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
[![Hardware](https://img.shields.io/badge/Tested%20on-RTX%20500%20Ada%204GB%20%2B%20Intel%20NPU-green)](#hardware--runtime)
[![GGUF Overhead](https://img.shields.io/badge/GGUF%20Size%20Delta-%2B0.0%20MB%20(25.46%20MB%20Patch)-orange)](#universal-25-mb-surgical-delta-patch)

**Making a 26.4B Looped MoE run up to +25.4% faster (lossless) / 28.4 tok/s (turbo) at 64K context on a commercial 4GB VRAM laptop — by modifying only 0.027% of weights (24 MoE routers) via Pure KL Self-Distillation.**

> **TL;DR (English):** On a commercial Windows laptop (**4GB VRAM** RTX 500 Ada + **single-channel 32GB RAM** + **Intel Core Ultra 7 NPU**), `4gbVramStrata` fits ~382–389 of 3,072 MoE experts in VRAM alongside a 64K FP8 hybrid KV cache. Unmodified `Inkling 2 Mini` scatters activations across 3,070/3,072 experts (`Top-400` coverage = `54.1%`), causing single-channel CPU expert misses to dominate 55–67% of decode latency.
>
> By self-distilling **only the 24 MoE router matrices (`7.07M` F32 params)** with **Pure Forward KL (`KL(p_frozen_base || p_student)`) + Hot-408 Cache Concentration Loss**, we raise real-PC `Top-400` coverage from **`54.1%` → `78.8%` (+24.7 pt)**, boost 39.3K long-context decode by **+25.4%** (and cut CPU expert latency by **-53.8%**), preserve **97% compression / 5/5 tool / 5/5 RAG / 0 runaway / 0 `<|end_message|>` leaks**, and distribute the entire improvement as a **universal 25.46 MB `.npz` delta patch** (`+0.0 MB` GGUF size overhead).

![Real-PC Benchmark Chart](assets/benchmark_chart.png)

---

## 日本語概要（プロジェクトの目的と技術ストーリー）

市販の Windows ノートPC（**VRAM 4GB / 32GB×1 シングルチャネル RAM / Intel Core Ultra 7 NPU**）で、ブラウザ等の普段使いアプリを開いたまま（空き RAM 10GB 以上を維持しつつ）**64K コンテキスト**で快適に動くローカル AI 基盤を構築・実測したプロジェクトです。

### 課題発見から解決までのエンジニアリング・プロセス

1. **実機プロファイリングで真のボトルネックを特定**
   - ThinkPad P14s Gen 5（RTX 500 Ada 4GB）上で `4gbVramStrata v0.2.0` を計測した結果、4GB VRAM に入るエキスパートは `382〜389 / 3,072` 枠。
   - 素の `Inkling 2 Mini` は `3,070/3,072` ものエキスパートへ広く発火するため（Top-400 カバー率わずか **54.1%**）、VRAM ミス時の単チャネル RAM 読み出し（`CPU experts`）が生成遅延の **55〜67%** を占めていました。
   - また、検証の過程で Windows WDDM 上の `4gbVramStrata v0.2.0` における `STRATA_FOURGBVRAM_BELL=1` 起因の出力破損バグを切り分け、`BELL=0` で完全解消することを確認しました。
2. **SFT によるルーター集中化の失敗と原因特定（Phase 5）**
   - 最初に通常の SFT Cross-Entropy ＋ キャッシュ集中化損失でルーターを学習したところ、集中度は大きく上がったものの、SFT による確率分布のズレが原因で **思考暴走・コンテキスト圧縮精度の低下（100% → 40%）・終了トークン `<|end_message|>` 漏れ** が発生しました。
3. **純 KL 自己蒸留へのピボットでブレイクスルー（Phase 5.5）**
   - SFT ラベル損失を完全に廃止し、凍結ベースモデル自身の Top-64 次トークン確率分布に対する **純粋な Forward KL ダイバージェンス最小化 ＋ Hot-408（Core L06..L17 Top-26 + Shell Top-8）集中化損失** のみで 24 層のルーター重み（全体の **0.027%**）を蒸留。
   - 結果：**「冗長な Cold Expert だけを VRAM 内の Hot Expert へ寄せ、専門性が必要なトークンでは KL 項が元の出力分布を厳格に保護する」** 挙動が実現し、**25問高難度評価で 暴走 0 / 空回答 0 / `<|end_message|>` 漏れ 0 / 圧縮 97%** を維持したまま、実機 39.3K 長文で **+25.4% 高速化** を達成しました。
4. **53GB BF16 マージ不要の「25.46 MB 汎用差分パッチ」設計**
   - PyTorch 重みと GGUF テンソルのコサイン類似度が `cos = 0.9955〜1.0000`（RoPE 置換なし）であることを検証し、24 層の F32 ルーター差分だけを抽出した **25.46 MB の `.npz` パッチ** を任意の `inkling2` / `inkling2_loop` GGUF へローカルで直接焼き込める [src/apply_surgical_patch.py](src/apply_surgical_patch.py) を実装しました（他テンソルは **bit-exact に完全温存**）。

---

## System Architecture（iGPU / dGPU / CPU / Intel NPU 分業）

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

---

## Benchmarks

### 1. Real-PC Performance (`4gbVramStrata v0.2.0`, 64K Context, FP8 Hybrid KV, 6 CPU Threads)

- **Hardware:** Lenovo ThinkPad P14s Gen 5 / Intel Core Ultra 7 155H / 32GB×1 DDR5-5600 / NVIDIA RTX 500 Ada Laptop GPU (4GB VRAM, TGP 35W) / Intel AI Boost NPU
- Full raw report: [results/phase55_final_realpc_ab.md](results/phase55_final_realpc_ab.md)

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

### 2. Quality Verification (Colab `llama-server`, 25-Task Hard + Compression Suite)

Full report: [results/phase55_kl_comparison.md](results/phase55_kl_comparison.md)

| Variant | Method | Patch Size | Top-389 Hit% | Hard Coding | Hard Tool | Hard RAG | Hard JP | Comp Fact% | Runaway / Empty | Leaks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `UD-Q2_K_XL` | Pretrained | — | `35.74%` | 5/5 | 5/5 | 5/5 | 4/5 | 100% | 0 / 0 | 0 |
| Phase 5B *(ablation)* | SFT + Cache | 550 MB | `57.84%` | 3/5 | 4/5 | 3/5 | 4/5 | 40% | 2 / 6 | Yes (local) |
| **Phase 5.5A (`phase55a_kl_balanced`)** | **Pure KL + Cache** | **25.46 MB** | **`60.99%`** | **4/5** | **5/5** | **5/5** | **4/5** | **97%** | **0 / 0** | **0** |

### 3. Intel NPU Embedding Server (`intfloat/multilingual-e5-small`, Static `[1, 128]`)

| Device | Latency (avg) | Throughput | RAM Delta | Top-1 Retrieval |
| :--- | :---: | :---: | :---: | :---: |
| CPU (Core Ultra 7 155H) | `43.52 ms` | `23.0 QPS` | `+582.9 MB` | `3/3` |
| Intel iGPU (`GPU.0`) | `6.94 ms` | `144.1 QPS` | `+1228.4 MB` | `3/3` |
| **Intel NPU (`Intel AI Boost`)** | **`8.60 ms` (5× vs CPU)** | **`116.3 QPS`** | **`+513.3 MB` (-715 MB vs iGPU)** | **`3/3` (`cos=0.999999`)** |

---

## Universal 25 MB Surgical Delta Patch

Download `phase55a_kl_balanced_delta.npz` (`25.46 MB`) or the pre-patched official GGUF from Hugging Face:
- **Hugging Face Model & Patch:** `https://huggingface.co/IsseiMatsuzoe/Inkling-2-Mini-KLRouter-4GB` *(see [MODEL_CARD_HF.md](MODEL_CARD_HF.md))*

```bash
# Install latest gguf-py (required for Q2_0 type 42 support)
pip install numpy
pip install --no-deps "git+https://github.com/ggml-org/llama.cpp.git#subdirectory=gguf-py"

# Apply to official Inkling-2-Mini UD-Q2_K_XL (+0.0 MB size overhead)
python src/apply_surgical_patch.py \
  --base path/to/Inkling-2-Mini-UD-Q2_K_XL.gguf \
  --patch path/to/phase55a_kl_balanced_delta.npz \
  --out path/to/Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf \
  --router-scale 1.0 --lora-scale 0.0
```

> **Cross-derivative compatibility:** Because community abliterated/Heretic derivatives preserve the 24 MoE router matrices bit-exact (`max_abs_diff = 0.0`), the same 25.46 MB patch can also be applied to compatible `inkling2` GGUF derivatives (recommended `--router-scale 0.75` to account for abliterated residual stream shifts).

---

## Interactive Control TUI (Arrow Keys + Space + Enter)

Copy `config.example.json` to `config.json`, set your local `strata_root` and `models_root`, and launch:

```powershell
.\inkling-tui.bat
```

- **`↑` / `↓`**: Navigate models, options, and actions
- **`Space`**: Select model / Toggle Turbo (`tail-skip 0 ↔ 4`) / Toggle Intel NPU Server (`:18082`)
- **`Enter`**: Instant load / hot-switch selected GGUF model (auto-scans `models_root`)
- **`q`**: Close TUI while keeping servers running in background / **`Shift+Q`**: Stop all servers & free VRAM/RAM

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
