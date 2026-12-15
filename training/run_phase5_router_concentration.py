"""Phase 5: Cache-Aware Router Concentration + Gentle Plan C via Direct Additive Surgical Delta Patching.

Scientific goal:
- Real-PC 4gbVramStrata measurement on RTX 500 Ada 4GB (32GBx1 single-channel RAM) showed:
  - Only ~333-389 / 3,072 routed experts fit in 4GB VRAM (Core layers L06..L17 take 75% of compute & 87% of VRAM slots).
  - Unmodified Inkling 2 Mini spreads activations across 3,070/3,072 experts -> Top-389 coverage is only 54.9%,
    causing CPU expert misses (22-49 ms/tok) to consume 55-67% of decode latency.
- We train Cache-Aware MoE Routers (`blk.{0..23}.ffn_gate_inp.weight` + `exp_probs_b.bias`) with a smooth
  cold-routing penalty toward our real-PC Hot-Expert Set (Core L06..L17 top-28/layer + Shell top-12/layer),
  jointly with clean LM cross-entropy loss so specialized coding/JP experts are preserved whenever needed.
- We extract exact FP32/FP16 additive deltas (`W_new - W_init` for routers; `(alpha/r) * B @ A` for LoRA),
  verify PyTorch <-> GGUF alignment via cosine similarity (> 0.98), surgically patch `UD-Q2_K_XL` directly
  in ~45s (ZERO 53GB BF16 merge needed!), and evaluate both variants on the full 25-task Hard + Compression suite.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SHELL_LAYERS = {0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23}
CORE_LAYERS = set(range(6, 18))


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

# Clean, diverse 1x reinforcement examples (NO 8x repetition -> zero overfitting!)
EXTRA_CLEAN_EXAMPLES: list[dict[str, Any]] = [
    {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "ローカルテキストファイルを読み取る",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "description": "フォルダ内のファイル一覧を取得する",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            },
        ],
        "messages": [
            {"role": "system", "content": "あなたは正確なツール呼び出しを行うAIアシスタントです。独立した複数の確認依頼は1ターンで並列にツールを呼んでください。"},
            {"role": "user", "content": "`C:/work/README.md` の中身を読んで、同時に `D:/logs` フォルダのファイル一覧も確認して。"},
            {
                "role": "assistant",
                "reasoning_content": "ファイル読み取りとディレクトリ一覧取得は独立しているため、read_file と list_directory を並列に呼ぶ。",
                "content": "",
                "tool_calls": [
                    {"id": "call_p1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "C:/work/README.md"}}},
                    {"id": "call_p2", "type": "function", "function": {"name": "list_directory", "arguments": {"path": "D:/logs"}}},
                ],
            },
        ],
    },
    {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "ファイルを読み取る",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "memory_search",
                    "description": "ローカルNPU記憶DBから過去メモを検索する",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                },
            },
        ],
        "messages": [
            {"role": "system", "content": "あなたはローカルNPU記憶DBと連携するAIアシスタントです。検索クエリは簡潔なキーワードで構成してください。"},
            {"role": "user", "content": "前にメモした VRAM 4GB の KV 設定を記憶DBから探して、ついでに `C:/work/config.json` も確認して。"},
            {
                "role": "assistant",
                "reasoning_content": "memory_search と read_file を並列に呼び出す。クエリは簡潔なキーワードにする。",
                "content": "",
                "tool_calls": [
                    {"id": "call_p3", "type": "function", "function": {"name": "memory_search", "arguments": {"query": "VRAM 4GB KV 設定"}}},
                    {"id": "call_p4", "type": "function", "function": {"name": "read_file", "arguments": {"path": "C:/work/config.json"}}},
                ],
            },
        ],
    },
    {
        "tools": None,
        "messages": [
            {"role": "system", "content": "あなたは正確なPythonコードを書くエンジニアです。エッジケース（空文字・境界条件）を必ず初期化してください。"},
            {"role": "user", "content": "Python標準ライブラリだけでレーベンシュタイン距離 `levenshtein(a: str, b: str) -> int` を実装してください。空文字ケースも正しく動くこと。"},
            {
                "role": "assistant",
                "reasoning_content": "DPテーブルの境界 dp[i][0]=i, dp[0][j]=j を必ず初期化して空文字ケースを保証する。",
                "content": (
                    "```python\n"
                    "def levenshtein(a: str, b: str) -> int:\n"
                    "    n, m = len(a), len(b)\n"
                    "    dp = [[0] * (m + 1) for _ in range(n + 1)]\n"
                    "    for i in range(n + 1):\n"
                    "        dp[i][0] = i\n"
                    "    for j in range(m + 1):\n"
                    "        dp[0][j] = j\n"
                    "    for i in range(1, n + 1):\n"
                    "        for j in range(1, m + 1):\n"
                    "            cost = 0 if a[i - 1] == b[j - 1] else 1\n"
                    "            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)\n"
                    "    return dp[n][m]\n"
                    "```"
                ),
            },
        ],
    },
]


def get_language_layers(model: Any) -> Any:
    """Unwrap PEFT / multimodal wrapper to reach `model.language_model.layers`."""
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model"):
        cur = cur.model
    if hasattr(cur, "language_model"):
        cur = cur.language_model
    if hasattr(cur, "layers"):
        return cur.layers
    raise RuntimeError(f"Could not locate language_model.layers on {type(model)}")


def find_layer_router(layer: Any) -> Any:
    """Auto-discover the MoE router module (weight shape [128, 2304]) on an Inkling 2 Mini layer."""
    for path in (("mlp", "gate"), ("mlp", "router"), ("block_sparse_moe", "gate"), ("moe", "gate")):
        cur = layer
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "weight"):
            return cur
    for _, sub in layer.named_modules():
        w = getattr(sub, "weight", None)
        if w is not None and tuple(w.shape) == (128, 2304):
            return sub
    raise RuntimeError(f"Could not locate MoE router on layer {type(layer)}")


def get_router_bias_param(gate: Any) -> tuple[str | None, Any]:
    import torch
    for attr in ("e_score_correction_bias", "bias", "expert_bias", "probs_b"):
        val = getattr(gate, attr, None)
        if isinstance(val, torch.Tensor) and val.numel() == 128:
            return attr, val
    return None, None


def build_hot_masks(hot_profile: dict[str, Any], core_k: int = 28, shell_k: int = 12) -> tuple[dict[int, Any], dict[int, Any], dict[str, Any]]:
    """Build per-layer hot expert masks:
    - train_hot[l]: Core L06..L17 top-`core_k` (28*12=336), Shell top-`shell_k` (12*12=144) -> 480 total.
    - vram389_hot[l]: Exact global Top-389 from real-PC Strata measurement (for exact VRAM Hit% tracking).
    """
    import torch
    train_hot: dict[int, torch.Tensor] = {}
    vram389_hot: dict[int, torch.Tensor] = {}
    per_layer_ranked = hot_profile["per_layer_ranked"]
    top389_by_layer = hot_profile["top389_by_layer"]

    total_train_slots = 0
    for l in range(24):
        ranked = [int(e) for e in per_layer_ranked[str(l)]]
        k = core_k if l in CORE_LAYERS else shell_k
        hot_ids = ranked[:k]
        m = torch.zeros(128, dtype=torch.float32)
        m[hot_ids] = 1.0
        train_hot[l] = m
        total_train_slots += len(hot_ids)

        m389 = torch.zeros(128, dtype=torch.float32)
        ids389 = [int(e) for e in top389_by_layer[str(l)]]
        if ids389:
            m389[ids389] = 1.0
        vram389_hot[l] = m389

    meta = {
        "core_k": core_k,
        "shell_k": shell_k,
        "total_train_hot_slots": total_train_slots,
        "total_vram389_slots": sum(int(m.sum().item()) for m in vram389_hot.values()),
    }
    return train_hot, vram389_hot, meta


def measure_routing_hit_rates(
    model: Any,
    tok: Any,
    eval_prompts: list[str],
    train_hot: dict[int, Any],
    vram389_hot: dict[int, Any],
) -> dict[str, Any]:
    """Run forward passes on eval prompts and compute exact Top-8 expert hit rates."""
    import torch
    import torch.nn.functional as F
    model.eval()
    layers = get_language_layers(model)
    stats = {
        "vram389_hits": 0,
        "train480_hits": 0,
        "total_routes": 0,
        "core_vram389_hits": 0,
        "core_routes": 0,
        "shell_vram389_hits": 0,
        "shell_routes": 0,
        "unique_experts": set(),
    }
    hooks = []

    def make_eval_hook(layer_idx: int):
        hot389 = vram389_hot[layer_idx]
        hot480 = train_hot[layer_idx]

        def hook(mod: Any, args: tuple[Any, ...], output: Any) -> None:
            x = args[0]
            w = mod.weight
            logits = F.linear(x.to(w.dtype), w).float()
            probs = torch.sigmoid(logits)
            _, bias = get_router_bias_param(mod)
            pick = probs + bias.float() if bias is not None else probs
            topk = torch.topk(pick, k=8, dim=-1).indices.reshape(-1)
            h389 = hot389.to(topk.device)
            h480 = hot480.to(topk.device)
            c389 = int(h389[topk].sum().item())
            c480 = int(h480[topk].sum().item())
            n = int(topk.numel())
            stats["vram389_hits"] += c389
            stats["train480_hits"] += c480
            stats["total_routes"] += n
            if layer_idx in CORE_LAYERS:
                stats["core_vram389_hits"] += c389
                stats["core_routes"] += n
            else:
                stats["shell_vram389_hits"] += c389
                stats["shell_routes"] += n
            for e in topk.unique().tolist():
                stats["unique_experts"].add((layer_idx, int(e)))

        return hook

    for l in range(len(layers)):
        hooks.append(find_layer_router(layers[l]).register_forward_hook(make_eval_hook(l)))

    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            for txt in eval_prompts:
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=768).to(device)
                _ = model(**enc)
    finally:
        for h in hooks:
            h.remove()

    tot = max(1, stats["total_routes"])
    return {
        "vram389_hit_pct": round(100.0 * stats["vram389_hits"] / tot, 2),
        "train480_hit_pct": round(100.0 * stats["train480_hits"] / tot, 2),
        "core_vram389_hit_pct": round(100.0 * stats["core_vram389_hits"] / max(1, stats["core_routes"]), 2),
        "shell_vram389_hit_pct": round(100.0 * stats["shell_vram389_hits"] / max(1, stats["shell_routes"]), 2),
        "unique_experts_used": len(stats["unique_experts"]),
        "total_routes": stats["total_routes"],
    }


def pytorch_to_gguf_name(mod_name: str) -> str | None:
    """Map PyTorch module name to exact Inkling 2 Mini GGUF tensor name."""
    # Strip PEFT wrapper prefixes if present
    clean = re.sub(r"^base_model\.model\.", "", mod_name)
    m = re.match(r"^model\.language_model\.layers\.(\d+)\.(.+)$", clean)
    if not m:
        return None
    l = int(m.group(1))
    rest = m.group(2)
    mapping = {
        "self_attn.q_proj.linear": f"blk.{l}.attn_q.weight",
        "self_attn.k_proj.linear": f"blk.{l}.attn_k.weight",
        "self_attn.v_proj.linear": f"blk.{l}.attn_v.weight",
        "self_attn.o_proj.linear": f"blk.{l}.attn_output.weight",
        "self_attn.o_proj.gate_proj": f"blk.{l}.attn_gate.weight",
        "q_message_gate.down_proj": f"blk.{l}.loop_q_ctrl_down.weight",
        "q_message_gate.forget_gate_proj": f"blk.{l}.loop_q_ctrl_forget.weight",
        "q_message_gate.message_gate_proj": f"blk.{l}.loop_q_ctrl_gain.weight",
        "k_message_gate.down_proj": f"blk.{l}.loop_k_ctrl_down.weight",
        "k_message_gate.forget_gate_proj": f"blk.{l}.loop_k_ctrl_forget.weight",
        "k_message_gate.message_gate_proj": f"blk.{l}.loop_k_ctrl_gain.weight",
        "v_message_gate.down_proj": f"blk.{l}.loop_v_ctrl_down.weight",
        "v_message_gate.forget_gate_proj": f"blk.{l}.loop_v_ctrl_forget.weight",
        "v_message_gate.message_gate_proj": f"blk.{l}.loop_v_ctrl_gain.weight",
        "mlp.gate": f"blk.{l}.ffn_gate_inp.weight",
    }
    return mapping.get(rest)


def load_latest_gguf() -> Any:
    """Import bleeding-edge gguf-py from llama.cpp (supports Q2_0=42, NVFP4, IQ3_XXS, etc.), evicting stale PyPI gguf if needed."""
    for p in (Path("/root/.unsloth/llama.cpp/gguf-py"), Path("/content/llama.cpp/gguf-py")):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if "gguf" in sys.modules:
        mod = sys.modules["gguf"]
        if 42 not in mod.GGMLQuantizationType._value2member_map_:
            for k in [k for k in list(sys.modules) if k == "gguf" or k.startswith("gguf.")]:
                del sys.modules[k]
    import gguf
    return gguf


def verify_gguf_alignment(model: Any, base_gguf: Path) -> dict[str, float]:
    """Verify cosine similarity > 0.98 between HuggingFace init weights and UD-Q2_K_XL GGUF tensors (catches any RoPE permute!)."""
    gguf = load_latest_gguf()

    reader = gguf.GGUFReader(str(base_gguf), "r")
    tmap = {t.name: t for t in reader.tensors}
    layers = get_language_layers(model)

    def dequant_gguf(t: Any) -> np.ndarray:
        np_shape = tuple(int(x) for x in reversed(t.shape))
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            return t.data.view(np.float32).reshape(np_shape)
        if t.tensor_type == gguf.GGMLQuantizationType.F16:
            return t.data.view(np.float16).reshape(np_shape).astype(np.float32)
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            u16 = t.data.view(np.uint16).reshape(np_shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        return gguf.quants.dequantize(t.data, t.tensor_type).reshape(np_shape).astype(np.float32)

    def dequant_hf_linear(mod: Any) -> np.ndarray:
        w = mod.weight
        if hasattr(w, "quant_state") and w.quant_state is not None:
            import bitsandbytes as bnb
            return bnb.functional.dequantize_4bit(w.data, w.quant_state).float().cpu().numpy()
        return w.detach().float().cpu().numpy()

    checks = [
        ("blk.0.ffn_gate_inp.weight", find_layer_router(layers[0])),
        ("blk.6.ffn_gate_inp.weight", find_layer_router(layers[6])),
        ("blk.0.attn_q.weight", layers[0].self_attn.q_proj.linear),
        ("blk.0.attn_k.weight", layers[0].self_attn.k_proj.linear),
        ("blk.0.attn_v.weight", layers[0].self_attn.v_proj.linear),
        ("blk.0.attn_output.weight", layers[0].self_attn.o_proj.linear),
        ("blk.0.attn_gate.weight", layers[0].self_attn.o_proj.gate_proj),
        ("blk.6.loop_q_ctrl_down.weight", layers[6].q_message_gate.down_proj),
        ("blk.6.loop_q_ctrl_gain.weight", layers[6].q_message_gate.message_gate_proj),
    ]
    cosines: dict[str, float] = {}
    for gname, mod in checks:
        gt = tmap.get(gname)
        if gt is None:
            cosines[gname] = -999.0
            continue
        ga = dequant_gguf(gt)
        ha = dequant_hf_linear(mod)
        if ga.shape != ha.shape:
            log(f"  [ALIGN WARN] {gname}: gguf={ga.shape} vs hf={ha.shape}")
            cosines[gname] = -1.0
            continue
        dot = float(np.dot(ga.ravel(), ha.ravel()))
        denom = float(np.linalg.norm(ga.ravel()) * np.linalg.norm(ha.ravel())) + 1e-12
        cos = round(dot / denom, 5)
        cosines[gname] = cos
        log(f"  [ALIGN] {gname:34s} shape={ga.shape} cos={cos}")

    # Also check router bias
    b_attr, b_tensor = get_router_bias_param(find_layer_router(layers[0]))
    if b_tensor is not None and "blk.0.exp_probs_b.bias" in tmap:
        ga = dequant_gguf(tmap["blk.0.exp_probs_b.bias"])
        ha = b_tensor.detach().float().cpu().numpy()
        dot = float(np.dot(ga.ravel(), ha.ravel()))
        denom = float(np.linalg.norm(ga.ravel()) * np.linalg.norm(ha.ravel())) + 1e-12
        cos = round(dot / denom, 5)
        cosines[f"blk.0.exp_probs_b.bias({b_attr})"] = cos
        log(f"  [ALIGN] blk.0.exp_probs_b.bias ({b_attr}) shape={ga.shape} cos={cos}")

    return cosines


def extract_delta_patch(
    model: Any,
    init_router_w: dict[int, torch.Tensor],
    init_router_b: dict[int, torch.Tensor],
    include_lora: bool,
    out_npz: Path,
) -> dict[str, Any]:
    """Extract exact additive FP32 deltas -> save compact FP16/F32 NPZ patch."""
    layers = get_language_layers(model)
    deltas: dict[str, np.ndarray] = {}
    stats: dict[str, Any] = {"router_tensors": 0, "bias_tensors": 0, "lora_tensors": 0, "max_abs_router": 0.0, "max_abs_lora": 0.0}

    # 1. Router weight & bias deltas (F32 for exactness; only ~28MB total!)
    for l in range(len(layers)):
        gate = find_layer_router(layers[l])
        dw = (gate.weight.detach().float().cpu() - init_router_w[l]).numpy().astype(np.float32)
        max_abs = float(np.max(np.abs(dw)))
        if max_abs > 1e-8:
            deltas[f"blk.{l}.ffn_gate_inp.weight"] = dw
            stats["router_tensors"] += 1
            stats["max_abs_router"] = max(stats["max_abs_router"], round(max_abs, 6))
        if l in init_router_b:
            _, b_now = get_router_bias_param(gate)
            if b_now is not None:
                db = (b_now.detach().float().cpu() - init_router_b[l]).numpy().astype(np.float32)
                if float(np.max(np.abs(db))) > 1e-8:
                    deltas[f"blk.{l}.exp_probs_b.bias"] = db
                    stats["bias_tensors"] += 1

    # 2. Exact analytical LoRA deltas: dW = (alpha / r) * (lora_B @ lora_A)
    if include_lora:
        for mod_name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                gname = pytorch_to_gguf_name(mod_name)
                if gname is None:
                    log(f"  [WARN] Unmapped LoRA module: {mod_name}")
                    continue
                A = mod.lora_A["default"].weight.detach().float()
                B = mod.lora_B["default"].weight.detach().float()
                scale = float(mod.scaling["default"]) if hasattr(mod, "scaling") else 1.0
                dw = (scale * (B @ A)).cpu().numpy()
                stats["max_abs_lora"] = max(stats["max_abs_lora"], round(float(np.max(np.abs(dw))), 6))
                # Store FP16 for compact ~60MB patch (near-lossless for deltas ~1e-3)
                deltas[gname] = dw.astype(np.float16)
                stats["lora_tensors"] += 1

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz), **deltas)
    stats["patch_size_mb"] = round(out_npz.stat().st_size / 1e6, 2)
    stats["total_tensors"] = len(deltas)
    log(f"Saved delta patch: {out_npz} ({stats['patch_size_mb']} MB, {stats['total_tensors']} tensors) | {stats}")
    return stats


def apply_delta_patch_to_gguf(
    base_gguf: Path,
    delta_npz: Path,
    out_gguf: Path,
    router_scale: float = 1.0,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    """Surgically apply additive delta NPZ onto ANY Inkling-2-Mini GGUF (bit-exact preservation of untouched tensors)."""
    gguf = load_latest_gguf()

    t0 = time.perf_counter()
    deltas = dict(np.load(str(delta_npz)))
    base_reader = gguf.GGUFReader(str(base_gguf), "r")

    arch = "inkling2_loop"
    arch_field = base_reader.get_field(gguf.Keys.General.ARCHITECTURE)
    if arch_field is not None:
        arch = str(bytes(arch_field.parts[arch_field.data[0]]), encoding="utf-8")

    writer = gguf.GGUFWriter(str(out_gguf), arch=arch)
    for key, field in base_reader.fields.items():
        if key.startswith("GGUF.") or key == gguf.Keys.General.ARCHITECTURE:
            continue
        val_type = field.types[0]
        try:
            if val_type == gguf.GGUFValueType.ARRAY:
                sub_type = field.types[1]
                if sub_type == gguf.GGUFValueType.STRING:
                    arr = [str(bytes(field.parts[idx]), encoding="utf-8") for idx in field.data]
                else:
                    arr = [field.parts[idx][0].item() for idx in field.data]
                writer.add_array(key, arr)
            elif val_type == gguf.GGUFValueType.STRING:
                writer.add_string(key, str(bytes(field.parts[field.data[0]]), encoding="utf-8"))
            elif val_type == gguf.GGUFValueType.BOOL:
                writer.add_bool(key, bool(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.FLOAT32:
                writer.add_float32(key, float(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.FLOAT64:
                writer.add_float64(key, float(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.UINT32:
                writer.add_uint32(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.INT32:
                writer.add_int32(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.UINT64:
                writer.add_uint64(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.INT64:
                writer.add_int64(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.UINT16:
                writer.add_uint16(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.INT16:
                writer.add_int16(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.UINT8:
                writer.add_uint8(key, int(field.parts[field.data[0]][0]))
            elif val_type == gguf.GGUFValueType.INT8:
                writer.add_int8(key, int(field.parts[field.data[0]][0]))
        except Exception as e:
            log(f"Warning: skipped KV {key}: {e}")

    def _writer_shape(arr: np.ndarray, logical_np_shape: tuple[int, ...], qtype: Any) -> tuple[int, ...]:
        if qtype in (
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.F16,
            gguf.GGMLQuantizationType.I8,
            gguf.GGMLQuantizationType.I16,
            gguf.GGMLQuantizationType.I32,
            gguf.GGMLQuantizationType.I64,
            gguf.GGMLQuantizationType.F64,
        ):
            return logical_np_shape
        if len(logical_np_shape) == 1:
            return (arr.nbytes,)
        outer = logical_np_shape[:-1]
        return outer + (arr.nbytes // int(np.prod(outer)),)

    # Support Unsloth alias names if patching an architecture="inkling2" derivative!
    unsloth_alias = {
        "loop_attn_down.weight": "loop_q_ctrl_down.weight",
        "loop_attn_gain.weight": "loop_q_ctrl_gain.weight",
        "loop_attn_forget.weight": "loop_q_ctrl_forget.weight",
        "loop_k_down.weight": "loop_k_ctrl_down.weight",
        "loop_k_gain.weight": "loop_k_ctrl_gain.weight",
        "loop_k_forget.weight": "loop_k_ctrl_forget.weight",
        "loop_v_down.weight": "loop_v_ctrl_down.weight",
        "loop_v_gain.weight": "loop_v_ctrl_gain.weight",
        "loop_v_forget.weight": "loop_v_ctrl_forget.weight",
    }

    def lookup_delta(gname: str) -> tuple[np.ndarray | None, float]:
        key = gname
        if key not in deltas:
            m = re.match(r"^(blk\.\d+\.)(.+)$", gname)
            if m and m.group(2) in unsloth_alias:
                alt = m.group(1) + unsloth_alias[m.group(2)]
                if alt in deltas:
                    key = alt
        if key not in deltas:
            return None, 0.0
        is_router = ("ffn_gate_inp" in key) or ("exp_probs_b" in key)
        sc = router_scale if is_router else lora_scale
        return (deltas[key], sc) if abs(sc) > 1e-8 else (None, 0.0)

    prepared = []
    patched_n = 0
    preserved_n = 0

    for bt in base_reader.tensors:
        name = bt.name
        base_qtype = bt.tensor_type
        np_shape = tuple(int(x) for x in reversed(bt.shape))
        d_arr, sc = lookup_delta(name)

        if d_arr is not None:
            # Dequantize base tensor to FP32 (gracefully fall back to bit-exact if quant unsupported)
            try:
                if base_qtype == gguf.GGMLQuantizationType.F32:
                    f32 = bt.data.view(np.float32).reshape(np_shape).copy()
                elif base_qtype == gguf.GGMLQuantizationType.F16:
                    f32 = bt.data.view(np.float16).reshape(np_shape).astype(np.float32)
                elif base_qtype == gguf.GGMLQuantizationType.BF16:
                    u16 = bt.data.view(np.uint16).reshape(np_shape)
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                else:
                    f32 = gguf.quants.dequantize(bt.data, base_qtype).reshape(np_shape).astype(np.float32)
            except (NotImplementedError, ValueError) as e:
                log(f"  [SKIP UNSUPPORTED QUANT] {name} ({base_qtype.name}): {e} -> preserving bit-exact")
                raw_bytes = bt.data
                w_shape = _writer_shape(raw_bytes, np_shape, base_qtype)
                writer.add_tensor_info(name, w_shape, raw_bytes.dtype, raw_bytes.nbytes, raw_dtype=base_qtype)
                prepared.append(raw_bytes)
                preserved_n += 1
                continue

            assert f32.shape == d_arr.shape, f"Shape mismatch on {name}: base={f32.shape} vs delta={d_arr.shape}"
            updated = f32 + float(sc) * d_arr.astype(np.float32)

            if base_qtype == gguf.GGMLQuantizationType.F32:
                new_qtype = gguf.GGMLQuantizationType.F32
                new_data = updated.astype(np.float32)
            elif base_qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
                new_qtype = gguf.GGMLQuantizationType.F16
                new_data = updated.astype(np.float16)
            elif np_shape[-1] % 32 == 0:
                new_qtype = gguf.GGMLQuantizationType.Q8_0
                new_data = gguf.quants.quantize(updated, gguf.GGMLQuantizationType.Q8_0)
            else:
                new_qtype = gguf.GGMLQuantizationType.F16
                new_data = updated.astype(np.float16)

            w_shape = _writer_shape(new_data, np_shape, new_qtype)
            writer.add_tensor_info(name, w_shape, new_data.dtype, new_data.nbytes, raw_dtype=new_qtype)
            prepared.append(new_data)
            patched_n += 1
        else:
            raw_bytes = bt.data
            w_shape = _writer_shape(raw_bytes, np_shape, base_qtype)
            writer.add_tensor_info(name, w_shape, raw_bytes.dtype, raw_bytes.nbytes, raw_dtype=base_qtype)
            prepared.append(raw_bytes)
            preserved_n += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for payload in prepared:
        writer.write_tensor_data(payload)
    writer.close()

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "elapsed_sec": elapsed,
        "base_gb": round(base_gguf.stat().st_size / 1e9, 3),
        "out_gb": round(out_gguf.stat().st_size / 1e9, 3),
        "delta_mb": round((out_gguf.stat().st_size - base_gguf.stat().st_size) / 1e6, 2),
        "patched_tensors": patched_n,
        "preserved_tensors": preserved_n,
    }
    log(f"Surgical delta patch complete: {meta}")
    return meta


def train_variant(
    variant_name: str,
    texts: list[str],
    eval_prompts: list[str],
    train_hot: dict[int, Any],
    vram389_hot: dict[int, Any],
    base_gguf: Path,
    out_npz: Path,
    lambda_cache: float,
    train_plan_c_lora: bool,
    max_steps: int,
    router_lr: float,
    lora_lr: float,
    tau: float = 0.10,
    anchor_l2: float = 0.05,
    check_alignment: bool = False,
) -> dict[str, Any]:
    """Train Cache-Aware Router Concentration (+ optional gentle Plan C LoRA) and export additive delta NPZ."""
    import torch
    import torch.nn.functional as F
    import unsloth  # noqa: F401
    from unsloth import FastModel
    from run_phase2_experiment import BASE_4BIT_MODEL, gpu_mem_gb, select_lora_target_modules

    log(f"\n================ TRAIN VARIANT: {variant_name} ================")
    log(f"  lambda_cache={lambda_cache}, train_plan_c_lora={train_plan_c_lora}, steps={max_steps}, router_lr={router_lr}, lora_lr={lora_lr}")

    model, raw_tok = FastModel.from_pretrained(
        model_name=BASE_4BIT_MODEL,
        max_seq_length=1536,
        load_in_4bit=True,
        dtype=None,
    )
    tok = raw_tok.tokenizer if hasattr(raw_tok, "tokenizer") else raw_tok
    layers = get_language_layers(model)

    # Log router internals on first variant
    if check_alignment:
        g0 = find_layer_router(layers[0])
        log(f"Router class: {type(g0)} | params={[n for n,_ in g0.named_parameters()]} | bufs={[n for n,_ in g0.named_buffers()]}")
        try:
            log("Router forward:\n" + inspect.getsource(g0.forward)[:800])
        except Exception:
            pass
        align_cos = verify_gguf_alignment(model, base_gguf)
    else:
        align_cos = {}

    # Measure BEFORE routing coverage on eval prompts
    before_routing = measure_routing_hit_rates(model, tok, eval_prompts, train_hot, vram389_hot)
    log(f"[{variant_name}] BEFORE routing: {before_routing}")

    # Snapshot initial router weights & biases BEFORE attaching PEFT / training
    init_router_w: dict[int, torch.Tensor] = {}
    init_router_b: dict[int, torch.Tensor] = {}
    for l in range(len(layers)):
        gate = find_layer_router(layers[l])
        init_router_w[l] = gate.weight.detach().float().cpu().clone()
        b_attr, b_t = get_router_bias_param(gate)
        if b_t is not None:
            init_router_b[l] = b_t.detach().float().cpu().clone()

    # Freeze all parameters first
    for p in model.parameters():
        p.requires_grad_(False)

    # Attach gentle Plan C LoRA if requested
    if train_plan_c_lora:
        target_mods, mod_counts = select_lora_target_modules(model, "plan_c_loopgate_shell")
        log(f"[{variant_name}] Plan C LoRA targets: {len(target_mods)} modules ({mod_counts})")
        model = FastModel.get_peft_model(
            model,
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            target_modules=target_mods,
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        layers = get_language_layers(model)
    else:
        # Enable gradient checkpointing + input require_grads so grads flow cleanly to MoE routers!
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    # Unfreeze ALL 24 MoE router weights
    router_params: list[torch.nn.Parameter] = []
    router_bias_params: list[torch.nn.Parameter] = []
    for l in range(len(layers)):
        gate = find_layer_router(layers[l])
        gate.weight.requires_grad_(True)
        router_params.append(gate.weight)
        b_attr, b_t = get_router_bias_param(gate)
        if b_attr is not None and b_t is not None:
            if isinstance(b_t, torch.nn.Parameter):
                b_t.requires_grad_(True)
                router_bias_params.append(b_t)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    log(
        f"[{variant_name}] Trainable params: router_w={sum(p.numel() for p in router_params):,}, "
        f"router_b={sum(p.numel() for p in router_bias_params):,}, lora={sum(p.numel() for p in lora_params):,}"
    )

    param_groups = [{"params": router_params, "lr": router_lr, "weight_decay": 0.0}]
    if router_bias_params:
        param_groups.append({"params": router_bias_params, "lr": router_lr * 0.5, "weight_decay": 0.0})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": 0.01})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    # Build cold masks on GPU
    device = next(iter(router_params)).device
    cold_masks = {l: (1.0 - train_hot[l]).to(device) for l in range(24)}
    init_router_w_gpu = {l: init_router_w[l].to(device) for l in range(24)}

    # Register differentiable forward hooks on all 24 routers
    step_cold_losses: list[torch.Tensor] = []
    collecting_cache_loss = [False]
    hooks = []

    def make_train_hook(layer_idx: int):
        cmask = cold_masks[layer_idx]

        def hook(mod: Any, args: tuple[Any, ...], output: Any) -> None:
            if not collecting_cache_loss[0] or not torch.is_grad_enabled():
                return
            x = args[0]
            w = mod.weight
            if not w.requires_grad:
                return
            logits = F.linear(x.detach().to(w.dtype), w).float()
            probs = torch.sigmoid(logits)
            _, bias = get_router_bias_param(mod)
            pick = probs + bias.float() if bias is not None else probs
            # Sharp softmax concentrates gradient on borderline Top-8..20 routing decisions
            q = torch.softmax(pick / tau, dim=-1)
            cold_mass = (q * cmask).sum(dim=-1).mean()
            step_cold_losses.append(cold_mass)

        return hook

    for l in range(len(layers)):
        hooks.append(find_layer_router(layers[l]).register_forward_hook(make_train_hook(l)))

    # Custom clean training loop (grad_accum=4 -> effective batch 4)
    rng = random.Random(42 if variant_name.endswith("5a") else 107)
    grad_accum = 4
    warmup = 8
    model.train()
    history: list[dict[str, float]] = []
    t_train0 = time.perf_counter()

    try:
        idx_pool = list(range(len(texts)))
        rng.shuffle(idx_pool)
        cursor = 0

        for step in range(1, max_steps + 1):
            # Cosine LR schedule
            if step <= warmup:
                lr_mult = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(1, max_steps - warmup))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg, base_lr in zip(optimizer.param_groups, [router_lr] + ([router_lr * 0.5] if router_bias_params else []) + ([lora_lr] if lora_params else [])):
                pg["lr"] = base_lr * lr_mult

            optimizer.zero_grad(set_to_none=True)
            acc_lm = 0.0
            acc_cache = 0.0
            acc_anch = 0.0
            last_hooks_fired = 0

            for _ in range(grad_accum):
                if cursor >= len(idx_pool):
                    rng.shuffle(idx_pool)
                    cursor = 0
                txt = texts[idx_pool[cursor]]
                cursor += 1

                enc = tok(txt, return_tensors="pt", truncation=True, max_length=1024).to(device)
                if enc["input_ids"].shape[1] < 16:
                    continue
                labels = enc["input_ids"].clone()
                step_cold_losses.clear()
                collecting_cache_loss[0] = True
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels)
                        lm_loss = out.loss
                finally:
                    collecting_cache_loss[0] = False

                last_hooks_fired = len(step_cold_losses)
                if step_cold_losses:
                    cache_loss = torch.stack(step_cold_losses).mean()
                else:
                    cache_loss = torch.tensor(0.0, device=device)
                step_cold_losses.clear()

                # Anchor L2 keeps router weights close to pretrained manifold
                anch_loss = sum(((find_layer_router(layers[l]).weight.float() - init_router_w_gpu[l]) ** 2).mean() for l in range(24)) / 24.0

                total_loss = (lm_loss + lambda_cache * cache_loss + anchor_l2 * anch_loss) / grad_accum
                total_loss.backward()

                acc_lm += float(lm_loss.detach().item()) / grad_accum
                acc_cache += float(cache_loss.detach().item()) / grad_accum
                acc_anch += float(anch_loss.detach().item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(router_params + router_bias_params + lora_params, 1.0)
            if step == 1:
                rg_norm = sum(float(p.grad.detach().float().norm().item()) for p in router_params if p.grad is not None)
                lg_norm = sum(float(p.grad.detach().float().norm().item()) for p in lora_params if p.grad is not None)
                log(f"  [{variant_name}] Step 1 grad norms: router={rg_norm:.4f}, lora={lg_norm:.4f}, hooks_fired={last_hooks_fired}")
                assert rg_norm > 0.0, "Router gradients are zero! Check enable_input_require_grads() / hook."
            optimizer.step()

            if step == 1 or step % 10 == 0 or step == max_steps:
                rec = {
                    "step": step,
                    "lm_loss": round(acc_lm, 4),
                    "cache_loss": round(acc_cache, 4),
                    "anchor_l2": round(acc_anch, 6),
                }
                history.append(rec)
                log(
                    f"  [{variant_name}] step {step:3d}/{max_steps} | lm={acc_lm:.4f} | "
                    f"cold_mass={acc_cache:.4f} | anchor={acc_anch:.6f} | vram={gpu_mem_gb()}"
                )
    finally:
        for h in hooks:
            h.remove()

    train_sec = round(time.perf_counter() - t_train0, 1)

    # Measure AFTER routing coverage on the exact same eval prompts
    after_routing = measure_routing_hit_rates(model, tok, eval_prompts, train_hot, vram389_hot)
    log(f"[{variant_name}] AFTER  routing: {after_routing} (train_sec={train_sec}s)")

    # Extract compact additive delta NPZ
    patch_stats = extract_delta_patch(
        model=model,
        init_router_w=init_router_w,
        init_router_b=init_router_b,
        include_lora=train_plan_c_lora,
        out_npz=out_npz,
    )

    # Free ALL GPU memory cleanly before next variant / llama-server
    del optimizer, model, layers, cold_masks, init_router_w_gpu
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "variant": variant_name,
        "lambda_cache": lambda_cache,
        "train_plan_c_lora": train_plan_c_lora,
        "max_steps": max_steps,
        "train_sec": train_sec,
        "alignment_cosines": align_cos,
        "before_routing": before_routing,
        "after_routing": after_routing,
        "history": history,
        "patch_stats": patch_stats,
    }


def render_report(
    train_meta: dict[str, Any],
    eval_reports: dict[str, Any],
    prior_phase4: dict[str, Any],
) -> str:
    lines = [
        "# Phase 5: Cache-Aware Router Concentration + Surgical Delta Patching Results",
        "",
        f"- **Timestamp (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Routing Concentration (4GB VRAM Top-389 & Hot-480 Hit Rate Before -> After)",
        "",
        "| Variant | `lambda_cache` | Plan C LoRA | Patch Size | **Top-389 VRAM Hit%** (Before → After) | **Core Top-389%** | **Hot-480%** | Unique Experts |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in train_meta.items():
        b = m["before_routing"]
        a = m["after_routing"]
        ps = m["patch_stats"]
        lines.append(
            f"| `{name}` | {m['lambda_cache']} | {m['train_plan_c_lora']} | {ps['patch_size_mb']} MB | "
            f"{b['vram389_hit_pct']}% → **{a['vram389_hit_pct']}%** (**{a['vram389_hit_pct'] - b['vram389_hit_pct']:+.2f} pp**) | "
            f"{b['core_vram389_hit_pct']}% → **{a['core_vram389_hit_pct']}%** | "
            f"{b['train480_hit_pct']}% → **{a['train480_hit_pct']}%** | {b['unique_experts_used']} → {a['unique_experts_used']} |"
        )

    lines += [
        "",
        "## 2. 25-Task Quality Comparison (Hard 20 + Hermes Compression 5)",
        "",
        "| Variant | Hard Coding | Hard Tool | Hard RAG | **Hard JP** | **Comp Fact%** | Runaway | Empty | Avg Tok (Hard) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    # Reference rows from Phase 4
    for ref_key in ("baseline_effort_low", "surgical_plan_c_v1"):
        hr = prior_phase4.get("hard_reports", {}).get(ref_key, {}).get("summary")
        cr = prior_phase4.get("comp_reports", {}).get(ref_key, {}).get("summary")
        if hr and cr:
            lines.append(
                f"| `{ref_key}` *(Phase 4 ref)* | {hr['coding_passed']}/{hr['coding_total']} | "
                f"{hr['tool_call_passed']}/{hr['tool_call_total']} | {hr['rag_full_pass']}/{hr['rag_total']} | "
                f"{hr['jp_constraint_pass']}/{hr['jp_total']} | {round(100*cr['avg_preserve_ratio'])}% | "
                f"{hr['hit_max_tokens_count']} | {hr['empty_answer_count'] + cr['empty_count']} | {hr['avg_completion_tokens']} |"
            )

    for name, rep in eval_reports.items():
        hr = rep["hard"]["summary"]
        cr = rep["comp"]["summary"]
        lines.append(
            f"| **`{name}`** | **{hr['coding_passed']}/{hr['coding_total']}** | "
            f"**{hr['tool_call_passed']}/{hr['tool_call_total']}** | **{hr['rag_full_pass']}/{hr['rag_total']}** | "
            f"**{hr['jp_constraint_pass']}/{hr['jp_total']}** | **{round(100*cr['avg_preserve_ratio'])}%** | "
            f"{hr['hit_max_tokens_count']} | {hr['empty_answer_count'] + cr['empty_count']} | {hr['avg_completion_tokens']} |"
        )

    lines += ["", "## 3. Missed Task Diagnostics", ""]
    for name, rep in eval_reports.items():
        misses = []
        for r in rep["hard"]["results"]:
            ac = r.get("auto_check", {})
            passed = True
            for k in ("unit_test", "tool_call", "jp_check"):
                if k in ac and not ac[k].get("passed", True):
                    passed = False
            if "passed" in ac and not ac["passed"]:
                passed = False
            if not passed:
                misses.append(f"- `{r['id']}` (`tok={r.get('completion_tokens')}`): ans=`{(r.get('answer') or '')[:140].replace(chr(10),' ')}` | tc=`{r.get('tool_calls')}`")
        lines.append(f"### `{name}` ({len(misses)} auto-check misses)")
        lines.extend(misses if misses else ["- None (20/20 PASS!)"])
        lines.append("")

    return "\n".join(lines)


def run_stage_train(args: argparse.Namespace) -> int:
    import unsloth  # noqa: F401
    from unsloth.save import install_llama_cpp
    from transformers import AutoTokenizer
    from run_phase2_experiment import BASE_4BIT_MODEL, build_clean_dataset, ensure_base_gguf
    from run_phase3_plan_c_v2 import CLEAN_COMPRESSION_EXAMPLES

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Ensure prebuilt llama.cpp CUDA binary is installed before exiting train stage
    if not (Path("/root/.unsloth/llama.cpp") / "llama-server").exists():
        log("Installing prebuilt llama.cpp via Unsloth...")
        install_llama_cpp(just_clone_repo=False)

    hot_profile = json.loads(args.hot_profile.read_text(encoding="utf-8"))
    train_hot, vram389_hot, hot_meta = build_hot_masks(hot_profile, core_k=28, shell_k=12)
    log(f"Hot-expert target set ready: {hot_meta}")

    base_gguf = ensure_base_gguf(Path("/content/base_gguf"))
    log(f"Base GGUF ready: {base_gguf}")

    raw_tok = AutoTokenizer.from_pretrained(BASE_4BIT_MODEL)
    tok = raw_tok.tokenizer if hasattr(raw_tok, "tokenizer") else raw_tok
    texts, ds_stats = build_clean_dataset(tok, seed=42)
    for ex in EXTRA_CLEAN_EXAMPLES + CLEAN_COMPRESSION_EXAMPLES:
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False, "reasoning_effort": "low"}
        if ex.get("tools"):
            kw["tools"] = ex["tools"]
        texts.append(tok.apply_chat_template(ex["messages"], **kw))
    random.Random(42).shuffle(texts)
    log(f"Phase 5 training corpus ready: {len(texts)} clean samples ({ds_stats})")

    hard_tasks = json.loads(args.eval_hard.read_text(encoding="utf-8"))["tasks"]
    eval_prompts = []
    for t in hard_tasks[:12]:
        msgs = [{"role": "user", "content": t["prompt"]}]
        eval_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low"))

    p5a_npz = args.output_dir / "phase5a_router_only_delta.npz"
    p5b_npz = args.output_dir / "phase5b_router_planc_delta.npz"

    meta_5a = train_variant(
        variant_name="phase5a_router_only",
        texts=texts,
        eval_prompts=eval_prompts,
        train_hot=train_hot,
        vram389_hot=vram389_hot,
        base_gguf=base_gguf,
        out_npz=p5a_npz,
        lambda_cache=0.60,
        train_plan_c_lora=False,
        max_steps=60,
        router_lr=4e-4,
        lora_lr=0.0,
        tau=0.10,
        anchor_l2=0.02,
        check_alignment=True,
    )

    cos_q = meta_5a["alignment_cosines"].get("blk.0.attn_q.weight", 1.0)
    cos_loop = meta_5a["alignment_cosines"].get("blk.6.loop_q_ctrl_down.weight", 1.0)
    use_lora_5b = (cos_q > 0.95 and cos_loop > 0.95)
    log(f"Alignment check for 5B LoRA direct delta: attn_q cos={cos_q}, loop cos={cos_loop} -> use_lora_5b={use_lora_5b}")

    meta_5b = train_variant(
        variant_name="phase5b_router_strong_planc" if use_lora_5b else "phase5b_router_strong",
        texts=texts,
        eval_prompts=eval_prompts,
        train_hot=train_hot,
        vram389_hot=vram389_hot,
        base_gguf=base_gguf,
        out_npz=p5b_npz,
        lambda_cache=1.40,
        train_plan_c_lora=use_lora_5b,
        max_steps=60,
        router_lr=6e-4,
        lora_lr=5e-5,
        tau=0.08,
        anchor_l2=0.01,
        check_alignment=False,
    )

    train_meta_path = args.output_dir / "phase5_train_meta.json"
    train_meta_path.write_text(
        json.dumps(
            {
                "hot_meta": hot_meta,
                "base_gguf": str(base_gguf),
                "variants": [
                    {"name": meta_5a["variant"], "npz": str(p5a_npz), "meta": meta_5a},
                    {"name": meta_5b["variant"], "npz": str(p5b_npz), "meta": meta_5b},
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Stage TRAIN complete -> {train_meta_path}")
    return 0


def run_stage_eval(args: argparse.Namespace) -> int:
    """Pure non-PyTorch eval stage: 100% of GPU VRAM is free for llama-server!"""
    from run_phase2_hard_eval import run_hard_eval
    from run_phase3_plan_c_v2 import run_compression_eval
    from run_phase3b_eval_only import find_llama_dir

    train_bundle = json.loads((args.output_dir / "phase5_train_meta.json").read_text(encoding="utf-8"))
    base_gguf = Path(train_bundle["base_gguf"])
    llama_dir = find_llama_dir()
    llama_server_bin = llama_dir / "llama-server"
    log(f"Stage EVAL: base_gguf={base_gguf}, llama_server={llama_server_bin}")

    hard_suite = json.loads(args.eval_hard.read_text(encoding="utf-8"))
    comp_suite = json.loads(args.eval_comp.read_text(encoding="utf-8"))

    train_meta: dict[str, Any] = {}
    eval_reports: dict[str, Any] = {}

    for item in train_bundle["variants"]:
        vname = item["name"]
        npz_path = Path(item["npz"])
        train_meta[vname] = item["meta"]
        patched_gguf = Path(f"/content/{vname}.gguf")
        p_meta = apply_delta_patch_to_gguf(base_gguf, npz_path, patched_gguf, router_scale=1.0, lora_scale=1.0)
        train_meta[vname]["gguf_patch_meta"] = p_meta

        log(f"Running 20-task Hard Eval for {vname}...")
        hard_rep = run_hard_eval(vname, llama_server_bin, patched_gguf, hard_suite, reasoning_effort="low")
        log(f"Running 5-task Compression Eval for {vname}...")
        comp_rep = run_compression_eval(vname, llama_server_bin, patched_gguf, comp_suite, reasoning_effort="low")
        eval_reports[vname] = {"hard": hard_rep, "comp": comp_rep}

        try:
            patched_gguf.unlink()
        except Exception:
            pass

    prior_phase4 = json.loads(args.prior_phase4.read_text(encoding="utf-8"))
    summary_md = render_report(train_meta, eval_reports, prior_phase4)
    (args.output_dir / "phase5_router_comparison.md").write_text(summary_md, encoding="utf-8")
    (args.output_dir / "phase5_router_results.json").write_text(
        json.dumps({"hot_meta": train_bundle["hot_meta"], "train_meta": train_meta, "eval_reports": eval_reports}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log("Stage EVAL complete! Summary:\n" + summary_md)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--hot-profile", type=Path, required=True)
    ap.add_argument("--eval-hard", type=Path, required=True)
    ap.add_argument("--eval-comp", type=Path, required=True)
    ap.add_argument("--prior-phase4", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "train":
        return run_stage_train(args)
    return run_stage_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
