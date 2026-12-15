---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags:
  - gguf
  - moe
  - router-concentration
  - kl-distillation
  - 4gb-vram
  - 4gbVramStrata
  - inkling2
  - looped-moe
  - japanese
  - local-llm
---

# Inkling-2-Mini-KLRouter-4GB (`phase55a_kl_balanced`)

**Cache-Aware MoE Router Concentration via Pure KL Self-Distillation for 4 GB VRAM Laptops (`4gbVramStrata`)**

- **GitHub Repository (Code, TUI, Intel NPU Server, Repro Scripts & Full Benchmarks):** [IsseiMatsuzoe/inkling2-4gb-kl-router](https://github.com/IsseiMatsuzoe/inkling2-4gb-kl-router)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B Looped MoE, Apache-2.0) / [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`UD-Q2_K_XL`, `9.139 GB`)
- **Modified Weights:** **ONLY the 24 MoE router matrices (`blk.{0..23}.ffn_gate_inp.weight`, 7.07M F32 params, 0.027% of total params)**. All 3,072 MoE experts, attention weights, loop controllers, embeddings, and output head are **preserved bit-exact** (`+0.0 MB` GGUF size overhead).

## Files in This Repository

- `Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf` (`9.139 GB`): Ready-to-run official `UD-Q2_K_XL` with KL-distilled 4GB-VRAM-concentrated routers applied.
- `phase55a_kl_balanced_delta.npz` (`25.46 MB`): Universal FP32 delta patch for the 24 MoE routers — apply to official `UD-Q2_K_XL` (`--router-scale 1.0`) or compatible `inkling2` / `inkling2_loop` derivatives (`--router-scale 0.75`) via [`src/apply_surgical_patch.py`](https://github.com/IsseiMatsuzoe/inkling2-4gb-kl-router/blob/main/src/apply_surgical_patch.py).

## Real-PC Benchmark Summary (`4gbVramStrata v0.2.0`, RTX 500 Ada 4GB VRAM, 64K Context, `STRATA_FOURGBVRAM_BELL=0`)

| Workload | Baseline `UD-Q2_K_XL` (`ts=0`) | **KLRouter (`ts=0`, Lossless)** | **KLRouter (`ts=4`, Turbo)** |
| :--- | :---: | :---: | :---: |
| **Top-400 Expert Coverage** | `54.12%` | **`78.82%` (+24.70 pt)** | `74.68%` |
| **JP Chat (warm)** | `23.1 tok/s` (Hit `70.8%`) | **`25.7 tok/s`** (+11.3%, Hit `84.1%`) | **`28.2 tok/s`** (Hit `92.7%`) |
| **NPU RAG E2E** | `17.4 tok/s` (Hit `56.8%`) | **`21.1 tok/s`** (+21.3%, PASS) | **`26.6 tok/s`** (PASS) |
| **19.5K Long-Context Needle** | `16.2 tok/s` (Hit `64.2%`) | **`19.5 tok/s`** (+20.4%, Hit `78.4%`, PASS) | **`24.3 tok/s`** (Hit `91.8%`, PASS) |
| **39.3K Long-Context Needle** | `14.2 tok/s` (Hit `59.5%`, CPU `41.1 ms`) | **`17.8 tok/s`** (**+25.4%**, Hit `79.8%`, CPU **`-53.8%`**, PASS) | — |
| **Hermes Context Compression** | `18.5 tok/s` (Hit `66.0%`) | **`22.8 tok/s`** (+23.2%, Hit `80.2%`, PASS) | **`27.0 tok/s`** (Hit `93.1%`, PASS) |

### 25-Task Quality Gate (`llama-server`, Hard 20 + Hermes Compression 5)
- **Hard Tool:** `5/5` | **Hard RAG:** `5/5` | **Hard Coding:** `4/5` | **Hard JP:** `4/5` | **Compression Fact Preservation:** `97%` | **Runaway:** `0` | **Empty:** `0` | **`<|end_message|>` Leaks:** `0`

## Windows WDDM Note
When running `Inkling 2 Mini` on `4gbVramStrata v0.2.0` on Windows, always set `STRATA_FOURGBVRAM_BELL=0` (and keep `STRATA_WIN_NVML_FREE` disabled for 64K long-context stability).

## License
Apache-2.0 (inherits base model license from `thinkingmachines/Inkling-2-Mini`; self-distilled on open public corpus `llm-jp/llm-jp-4.1-thinking-sft-data`).
