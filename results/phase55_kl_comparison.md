# Phase 5.5: Pure KL-Distilled Cache-Aware Router Concentration Results

- **Timestamp (UTC):** `2026-12-13T16:42:03.366173+00:00`
- **Objective:** `KL(p_frozen_base || p_student) + lambda_cache * cold_mass(Hot-408) + anchor_l2` (ZERO SFT label loss, 24 F32 routers only, +0.0 MB GGUF size)

## 1. Routing Concentration (Top-389 & Hot-408 Before → After)

| Variant | `lambda_cache` | `tau` | Patch Size | **Top-389 VRAM Hit%** (Before → After) | **Core Top-389%** | **Shell Top-389%** | **Hot-408%** | Final KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`phase55a_kl_balanced`** | 0.5 | 0.08 | 25.46 MB | 35.74% → **60.99%** (**+25.25 pp**) | 42.77% → **73.71%** | 14.66% → **22.82%** | 34.92% → **63.3%** | `0.13797` |
| **`phase55b_kl_strong`** | 1.2 | 0.07 | 25.59 MB | 35.74% → **71.22%** (**+35.48 pp**) | 42.77% → **85.78%** | 14.66% → **27.54%** | 34.92% → **75.56%** | `0.25653` |

## 2. 25-Task Quality Comparison (Hard 20 + Hermes Compression 5)

| Variant | Hard Coding | Hard Tool | Hard RAG | **Hard JP** | **Comp Fact%** | Runaway | Empty | `<|end_message|>` Leaks | Avg Tok (Hard) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_effort_low` *(Phase 4 ref)* | 5/5 | 5/5 | 5/5 | 4/5 | 100% | 0 | 0 | 0 | 580.5 |
| `surgical_plan_c_v1` *(Phase 4 ref)* | 4/5 | 4/5 | 4/5 | 5/5 | 100% | 0 | 0 | 0 | 551.7 |
| `phase5a_router_only` *(Phase 5 SFT ref)* | 2/5 | 5/5 | 4/5 | 5/5 | 77% | 3 | 3 | 0 | 886.1 |
| `phase5b_router_strong_planc` *(Phase 5 SFT ref)* | 3/5 | 4/5 | 3/5 | 4/5 | 40% | 2 | 6 | 0 | 896.0 |
| **`phase55a_kl_balanced`** | **4/5** | **5/5** | **5/5** | **4/5** | **97%** | 0 | 0 | **0** | 856.0 |
| **`phase55b_kl_strong`** | **2/5** | **5/5** | **4/5** | **5/5** | **94%** | 3 | 3 | **0** | 1219.2 |

## 3. Missed Task Diagnostics

### `phase55a_kl_balanced` (2 hard auto-check misses)
- `hard_coding_05` (`tok=1496`): ans=````python def eval_query(row: dict, cond: dict) -> bool:     def _get_field(path: str):         cur = row         for key in path.split('.')` | tc=`None`
- `hard_jp_04` (`tok=369`): ans=`その理解は少し誤っています。Pythonのタプルは**作成後に要素を追加できません**。`.append()` はタプルには存在せず、追加したいなら通常は `list` を使います。  - 動的に増やす: `list`（`append` / `extend` / `insert`` | tc=`None`

### `phase55b_kl_strong` (4 hard auto-check misses)
- `hard_coding_01` (`tok=4096`): ans=`` | tc=`None`
- `hard_coding_04` (`tok=4096`): ans=`` | tc=`None`
- `hard_coding_05` (`tok=4096`): ans=`` | tc=`None`
- `hard_rag_05` (`tok=629`): ans=`判定：**否**。「必ず速い」とは断言できません。  理由3点： 1. 速度比較は条件が揃っていない（Ubuntu/RTX 3050/4K/Q2_K_XL は 38.2 tok/s、Windows/RTX 500 Ada/32K/Q4_K_XL は 18.5 tok/s）。 2.` | tc=`None`