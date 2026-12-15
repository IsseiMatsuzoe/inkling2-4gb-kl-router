"""Phase 5.5: Pure KL-Distilled Cache-Aware Router Concentration for Inkling 2 Mini.

Goal:
- Achieve Phase 5B's massive real-PC 4GB VRAM speedup (+25-32% decode, 80%+ VRAM Hit%)
  with ZERO quality degradation, ZERO thinking runaway, and ZERO `<|end_message|>` stop-token drift.
- How:
  1. Instead of raw SFT cross-entropy (which shifted stop-token & thinking-length calibration in Phase 5),
     we cache the frozen base model's exact Top-64 teacher logit distributions (`p_teacher`) across
     240 diverse clean multi-domain sequences (JP chat, complex coding, tool calling, extraction/compression).
  2. We train ONLY the 24 MoE router matrices (`blk.{0..23}.ffn_gate_inp.weight`, 7.07M params, 25 MB patch)
     using:
        L = KL(p_teacher || p_student) + lambda_cache * cold_mass_loss + anchor_l2 * ||W - W_init||^2
     where `cold_mass_loss` targets our real-PC 4GB VRAM Hot-408 expert set (Core L06..L17 top-26 + Shell top-8).
  3. Produces universal ~25 MB FP32 router delta `.npz` patches (`+0.0 MB` GGUF overhead!) that drop cleanly
     onto BOTH official `Inkling-2-Mini-UD-Q2_K_XL` AND community uncensored/Heretic/abliterated derivatives.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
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


def build_diverse_kl_corpus(tok: Any, seed: int = 42) -> tuple[list[str], dict[str, int]]:
    """Build 240 clean, balanced multi-domain calibration texts (100% Apache/open public data)."""
    from datasets import load_dataset
    from run_phase2_experiment import CLEAN_HERMES_EXAMPLES, parse_llmjp_record
    from run_phase3_plan_c_v2 import CLEAN_COMPRESSION_EXAMPLES
    from run_phase5_router_concentration import EXTRA_CLEAN_EXAMPLES

    rng = random.Random(seed)
    plan = [
        ("llm-jp/llm-jp-4.1-thinking-sft-data", "multiturn_calm3", "reasoning_low", 60, 450, 2200),
        ("llm-jp/llm-jp-4.1-thinking-sft-data", "llmjp_magpie_sft_v1.0", "reasoning_low", 50, 450, 2200),
        ("llm-jp/llm-jp-4.1-thinking-sft-data", "synthetic_jp_en_coding", "reasoning_low", 60, 900, 3200),
        ("llm-jp/llm-jp-4.1-thinking-sft-data", "nemotron_agentic_mix_v0.1.1_ja", "reasoning_low", 40, 600, 2600),
        ("llm-jp/llm-jp-4.1-thinking-sft-data", "llmjp_extraction_wiki_ja_v0.3", "reasoning_low", 20, 450, 2200),
    ]

    texts: list[str] = []
    stats: dict[str, int] = {}

    for repo, cfg, split, target_n, max_t, max_a in plan:
        log(f"Streaming {cfg} target={target_n}...")
        kept = 0
        scanned = 0
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            for row in ds:
                scanned += 1
                if scanned > target_n * 18:
                    break
                parsed = parse_llmjp_record(row.get("messages"), max_think_chars=max_t, max_ans_chars=max_a)
                if not parsed:
                    continue
                try:
                    kw: dict[str, Any] = {
                        "tokenize": False,
                        "add_generation_prompt": False,
                        "reasoning_effort": "low",
                    }
                    if parsed["tools"]:
                        kw["tools"] = parsed["tools"]
                    txt = tok.apply_chat_template(parsed["messages"], **kw)
                    if 60 <= len(txt) <= 7000:
                        texts.append(txt)
                        kept += 1
                        if kept >= target_n:
                            break
                except Exception:
                    continue
        except Exception as e:
            log(f"Warning streaming {cfg}: {e}")
        stats[cfg] = kept
        log(f"  -> kept {kept}/{target_n} (scanned {scanned})")

    handcrafted = 0
    for ex in CLEAN_HERMES_EXAMPLES + CLEAN_COMPRESSION_EXAMPLES + EXTRA_CLEAN_EXAMPLES:
        kw = {"tokenize": False, "add_generation_prompt": False, "reasoning_effort": "low"}
        if ex.get("tools"):
            kw["tools"] = ex["tools"]
        texts.append(tok.apply_chat_template(ex["messages"], **kw))
        handcrafted += 1
    stats["clean_handcrafted_1x"] = handcrafted

    rng.shuffle(texts)
    log(f"KL calibration corpus ready: {len(texts)} samples | {stats}")
    return texts, stats


def cache_teacher_topk(
    model: Any,
    tok: Any,
    texts: list[str],
    max_length: int = 768,
    topk: int = 64,
    temp: float = 1.0,
) -> list[dict[str, Any]]:
    """Run one frozen-base forward pass per sequence and store exact Top-K teacher probabilities in CPU RAM."""
    import torch
    import torch.nn.functional as F

    model.eval()
    device = next(model.parameters()).device
    cached: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    total_tokens = 0

    with torch.no_grad():
        for i, txt in enumerate(texts):
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=max_length)
            ids = enc["input_ids"]
            if ids.shape[1] < 24:
                continue
            attn = enc["attention_mask"]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids.to(device), attention_mask=attn.to(device)).logits[0, :-1, :]  # [L-1, V]
            # Chunked exact full-vocab log_softmax -> Top-K probs & log_probs
            seq_len = logits.shape[0]
            top_idx_list = []
            top_p_list = []
            top_lp_list = []
            for s in range(0, seq_len, 256):
                chunk = logits[s : s + 256].float() / temp
                lp = F.log_softmax(chunk, dim=-1)
                vals, idx = torch.topk(lp, k=topk, dim=-1)
                top_idx_list.append(idx.to(torch.int32).cpu())
                top_lp_list.append(vals.to(torch.float16).cpu())
                top_p_list.append(vals.exp().to(torch.float16).cpu())

            cached.append({
                "input_ids": ids[0].to(torch.int32).cpu(),
                "top_idx": torch.cat(top_idx_list, dim=0),
                "top_p": torch.cat(top_p_list, dim=0),
                "top_lp": torch.cat(top_lp_list, dim=0),
            })
            total_tokens += seq_len
            if (i + 1) % 60 == 0 or (i + 1) == len(texts):
                log(f"  Cached teacher Top-{topk} logits: {i + 1}/{len(texts)} seqs ({total_tokens:,} toks, {time.perf_counter() - t0:.1f}s)")

    est_mb = sum(
        x["input_ids"].nbytes + x["top_idx"].nbytes + x["top_p"].nbytes + x["top_lp"].nbytes
        for x in cached
    ) / 1e6
    log(f"Teacher cache complete: {len(cached)} seqs, {total_tokens:,} toks, {est_mb:.1f} MB CPU RAM in {time.perf_counter() - t0:.1f}s")
    return cached


def chunked_forward_kl(
    student_logits: Any,
    top_idx: Any,
    top_p: Any,
    top_lp: Any,
    temp: float = 1.0,
    chunk_size: int = 256,
) -> Any:
    """Exact full-vocab forward KL: sum_{k in TopK} p_t(k) * (log p_t(k) - log p_s_full(k)) with low VRAM."""
    import torch
    import torch.nn.functional as F

    seq_len = student_logits.shape[0]
    kl_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    for s in range(0, seq_len, chunk_size):
        e = min(seq_len, s + chunk_size)
        log_ps_full = F.log_softmax(student_logits[s:e].float() / temp, dim=-1)
        idx_c = top_idx[s:e].long()
        log_ps_top = log_ps_full.gather(-1, idx_c)
        pt = top_p[s:e].float()
        lpt = top_lp[s:e].float()
        kl_c = (pt * (lpt - log_ps_top)).sum(dim=-1).sum()
        kl_sum = kl_sum + kl_c
    return (kl_sum / float(seq_len)) * (temp * temp)


def train_kl_router_variant(
    variant_name: str,
    model: Any,
    tok: Any,
    init_router_w: dict[int, Any],
    init_router_b: dict[int, Any],
    teacher_cache: list[dict[str, Any]],
    eval_prompts: list[str],
    train_hot: dict[int, Any],
    vram389_hot: dict[int, Any],
    out_npz: Path,
    lambda_cache: float,
    max_steps: int,
    router_lr: float,
    tau: float,
    anchor_l2: float,
    temp: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Reset routers to init_router_w and train ONLY 24 routers via Pure KL + Cache Concentration."""
    import torch
    import torch.nn.functional as F
    from run_phase2_experiment import gpu_mem_gb
    from run_phase5_router_concentration import (
        extract_delta_patch,
        find_layer_router,
        get_language_layers,
        get_router_bias_param,
        measure_routing_hit_rates,
    )

    log(f"\n================ KL-DISTILL ROUTER VARIANT: {variant_name} ================")
    log(f"  lambda_cache={lambda_cache}, tau={tau}, router_lr={router_lr}, anchor_l2={anchor_l2}, steps={max_steps}")

    layers = get_language_layers(model)

    # Reset all 24 router weights strictly to frozen init snapshot
    with torch.no_grad():
        for l in range(len(layers)):
            gate = find_layer_router(layers[l])
            gate.weight.copy_(init_router_w[l].to(device=gate.weight.device, dtype=gate.weight.dtype))

    # Freeze everything, unfreeze ONLY 24 router weights
    for p in model.parameters():
        p.requires_grad_(False)
    router_params: list[torch.nn.Parameter] = []
    for l in range(len(layers)):
        gate = find_layer_router(layers[l])
        gate.weight.requires_grad_(True)
        router_params.append(gate.weight)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False

    before_routing = measure_routing_hit_rates(model, tok, eval_prompts, train_hot, vram389_hot)
    log(f"[{variant_name}] BEFORE routing: {before_routing}")

    device = router_params[0].device
    cold_masks = {l: (1.0 - train_hot[l]).to(device) for l in range(24)}
    init_router_w_gpu = {l: init_router_w[l].to(device) for l in range(24)}

    optimizer = torch.optim.AdamW([{"params": router_params, "lr": router_lr, "weight_decay": 0.0}], betas=(0.9, 0.95))

    # CRITICAL FIX vs Phase 5A: wrap hook math in `with torch.enable_grad():` so it ALWAYS fires
    # across all 48 router passes (12 Shell + 12*3 Core), even inside gradient checkpointing!
    step_cold_losses: list[torch.Tensor] = []
    collecting_cache_loss = [False]
    hooks = []

    def make_kl_cache_hook(layer_idx: int):
        cmask = cold_masks[layer_idx]

        def hook(mod: Any, args: tuple[Any, ...], output: Any) -> None:
            if not collecting_cache_loss[0]:
                return
            x = args[0]
            w = mod.weight
            if not w.requires_grad:
                return
            with torch.enable_grad():
                logits = F.linear(x.detach().to(w.dtype), w).float()
                probs = torch.sigmoid(logits)
                _, bias = get_router_bias_param(mod)
                pick = probs + bias.float() if bias is not None else probs
                q = torch.softmax(pick / tau, dim=-1)
                cold_mass = (q * cmask).sum(dim=-1).mean()
                step_cold_losses.append(cold_mass)

        return hook

    for l in range(len(layers)):
        hooks.append(find_layer_router(layers[l]).register_forward_hook(make_kl_cache_hook(l)))

    rng = random.Random(seed)
    grad_accum = 4
    warmup = 8
    model.train()
    history: list[dict[str, float]] = []
    t_train0 = time.perf_counter()

    try:
        idx_pool = list(range(len(teacher_cache)))
        rng.shuffle(idx_pool)
        cursor = 0

        for step in range(1, max_steps + 1):
            if step <= warmup:
                lr_mult = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(1, max_steps - warmup))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            optimizer.param_groups[0]["lr"] = router_lr * lr_mult

            optimizer.zero_grad(set_to_none=True)
            acc_kl = 0.0
            acc_cache = 0.0
            acc_anch = 0.0
            last_hooks_fired = 0

            for _ in range(grad_accum):
                if cursor >= len(idx_pool):
                    rng.shuffle(idx_pool)
                    cursor = 0
                item = teacher_cache[idx_pool[cursor]]
                cursor += 1

                ids = item["input_ids"].unsqueeze(0).long().to(device)
                attn = torch.ones_like(ids)
                top_idx = item["top_idx"].to(device)
                top_p = item["top_p"].to(device)
                top_lp = item["top_lp"].to(device)

                step_cold_losses.clear()
                collecting_cache_loss[0] = True
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        student_logits = model(input_ids=ids, attention_mask=attn).logits[0, :-1, :]
                finally:
                    collecting_cache_loss[0] = False

                last_hooks_fired = len(step_cold_losses)
                assert last_hooks_fired == 48, f"Expected 48 router hooks (12 shell + 12*3 core), got {last_hooks_fired}!"
                cache_loss = torch.stack(step_cold_losses).mean()
                step_cold_losses.clear()

                kl_loss = chunked_forward_kl(student_logits, top_idx, top_p, top_lp, temp=temp)
                anch_loss = sum(((find_layer_router(layers[l]).weight.float() - init_router_w_gpu[l]) ** 2).mean() for l in range(24)) / 24.0

                total_loss = (kl_loss + lambda_cache * cache_loss + anchor_l2 * anch_loss) / grad_accum
                total_loss.backward()

                acc_kl += float(kl_loss.detach().item()) / grad_accum
                acc_cache += float(cache_loss.detach().item()) / grad_accum
                acc_anch += float(anch_loss.detach().item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(router_params, 1.0)
            if step == 1:
                rg_norm = sum(float(p.grad.detach().float().norm().item()) for p in router_params if p.grad is not None)
                log(f"  [{variant_name}] Step 1 verified: router_grad={rg_norm:.4f}, hooks_fired={last_hooks_fired}, kl={acc_kl:.6f}, cold_mass={acc_cache:.4f}")
                assert rg_norm > 0.0, "Router grad norm is zero!"
                assert acc_cache > 0.05, f"cache_loss too small ({acc_cache})!"
            optimizer.step()

            if step == 1 or step % 10 == 0 or step == max_steps:
                rec = {
                    "step": step,
                    "kl_loss": round(acc_kl, 5),
                    "cache_loss": round(acc_cache, 4),
                    "anchor_l2": round(acc_anch, 6),
                }
                history.append(rec)
                log(
                    f"  [{variant_name}] step {step:3d}/{max_steps} | kl={acc_kl:.5f} | "
                    f"cold_mass={acc_cache:.4f} | anchor={acc_anch:.6f} | vram={gpu_mem_gb()}"
                )
    finally:
        for h in hooks:
            h.remove()

    train_sec = round(time.perf_counter() - t_train0, 1)
    after_routing = measure_routing_hit_rates(model, tok, eval_prompts, train_hot, vram389_hot)
    log(f"[{variant_name}] AFTER  routing: {after_routing} (train_sec={train_sec}s)")

    patch_stats = extract_delta_patch(
        model=model,
        init_router_w=init_router_w,
        init_router_b=init_router_b,
        include_lora=False,
        out_npz=out_npz,
    )

    del optimizer, cold_masks, init_router_w_gpu
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "variant": variant_name,
        "lambda_cache": lambda_cache,
        "tau": tau,
        "router_lr": router_lr,
        "anchor_l2": anchor_l2,
        "max_steps": max_steps,
        "train_sec": train_sec,
        "before_routing": before_routing,
        "after_routing": after_routing,
        "history": history,
        "patch_stats": patch_stats,
    }


def count_end_leaks(hard_rep: dict[str, Any], comp_rep: dict[str, Any]) -> int:
    leaks = 0
    for r in hard_rep.get("results", []) + comp_rep.get("results", []):
        ans = r.get("answer") or ""
        if "<|end_message|>" in ans or "<|end_thought|>" in ans:
            leaks += 1
    return leaks


def render_phase55_report(
    train_meta: dict[str, Any],
    eval_reports: dict[str, Any],
    prior_phase4: dict[str, Any],
    prior_phase5: dict[str, Any] | None,
) -> str:
    lines = [
        "# Phase 5.5: Pure KL-Distilled Cache-Aware Router Concentration Results",
        "",
        f"- **Timestamp (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "- **Objective:** `KL(p_frozen_base || p_student) + lambda_cache * cold_mass(Hot-408) + anchor_l2` (ZERO SFT label loss, 24 F32 routers only, +0.0 MB GGUF size)",
        "",
        "## 1. Routing Concentration (Top-389 & Hot-408 Before → After)",
        "",
        "| Variant | `lambda_cache` | `tau` | Patch Size | **Top-389 VRAM Hit%** (Before → After) | **Core Top-389%** | **Shell Top-389%** | **Hot-408%** | Final KL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in train_meta.items():
        b = m["before_routing"]
        a = m["after_routing"]
        ps = m["patch_stats"]
        final_kl = m["history"][-1]["kl_loss"] if m.get("history") else "-"
        lines.append(
            f"| **`{name}`** | {m['lambda_cache']} | {m['tau']} | {ps['patch_size_mb']} MB | "
            f"{b['vram389_hit_pct']}% → **{a['vram389_hit_pct']}%** (**{a['vram389_hit_pct'] - b['vram389_hit_pct']:+.2f} pp**) | "
            f"{b['core_vram389_hit_pct']}% → **{a['core_vram389_hit_pct']}%** | "
            f"{b['shell_vram389_hit_pct']}% → **{a['shell_vram389_hit_pct']}%** | "
            f"{b['train480_hit_pct']}% → **{a['train480_hit_pct']}%** | `{final_kl}` |"
        )

    lines += [
        "",
        "## 2. 25-Task Quality Comparison (Hard 20 + Hermes Compression 5)",
        "",
        "| Variant | Hard Coding | Hard Tool | Hard RAG | **Hard JP** | **Comp Fact%** | Runaway | Empty | `<|end_message|>` Leaks | Avg Tok (Hard) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for ref_key in ("baseline_effort_low", "surgical_plan_c_v1"):
        hr = prior_phase4.get("hard_reports", {}).get(ref_key, {}).get("summary")
        cr = prior_phase4.get("comp_reports", {}).get(ref_key, {}).get("summary")
        if hr and cr:
            lines.append(
                f"| `{ref_key}` *(Phase 4 ref)* | {hr['coding_passed']}/{hr['coding_total']} | "
                f"{hr['tool_call_passed']}/{hr['tool_call_total']} | {hr['rag_full_pass']}/{hr['rag_total']} | "
                f"{hr['jp_constraint_pass']}/{hr['jp_total']} | {round(100*cr['avg_preserve_ratio'])}% | "
                f"{hr['hit_max_tokens_count']} | {hr['empty_answer_count'] + cr['empty_count']} | 0 | {hr['avg_completion_tokens']} |"
            )

    if prior_phase5:
        for pk, prep in prior_phase5.get("eval_reports", {}).items():
            hr = prep["hard"]["summary"]
            cr = prep["comp"]["summary"]
            leaks = count_end_leaks(prep["hard"], prep["comp"])
            lines.append(
                f"| `{pk}` *(Phase 5 SFT ref)* | {hr['coding_passed']}/{hr['coding_total']} | "
                f"{hr['tool_call_passed']}/{hr['tool_call_total']} | {hr['rag_full_pass']}/{hr['rag_total']} | "
                f"{hr['jp_constraint_pass']}/{hr['jp_total']} | {round(100*cr['avg_preserve_ratio'])}% | "
                f"{hr['hit_max_tokens_count']} | {hr['empty_answer_count'] + cr['empty_count']} | {leaks} | {hr['avg_completion_tokens']} |"
            )

    for name, rep in eval_reports.items():
        hr = rep["hard"]["summary"]
        cr = rep["comp"]["summary"]
        leaks = count_end_leaks(rep["hard"], rep["comp"])
        lines.append(
            f"| **`{name}`** | **{hr['coding_passed']}/{hr['coding_total']}** | "
            f"**{hr['tool_call_passed']}/{hr['tool_call_total']}** | **{hr['rag_full_pass']}/{hr['rag_total']}** | "
            f"**{hr['jp_constraint_pass']}/{hr['jp_total']}** | **{round(100*cr['avg_preserve_ratio'])}%** | "
            f"{hr['hit_max_tokens_count']} | {hr['empty_answer_count'] + cr['empty_count']} | **{leaks}** | {hr['avg_completion_tokens']} |"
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
        lines.append(f"### `{name}` ({len(misses)} hard auto-check misses)")
        lines.extend(misses if misses else ["- None (20/20 PASS!)"])
        lines.append("")

    return "\n".join(lines)


def run_stage_train(args: argparse.Namespace) -> int:
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastModel
    from unsloth.save import install_llama_cpp
    from run_phase2_experiment import BASE_4BIT_MODEL, ensure_base_gguf
    from run_phase5_router_concentration import (
        build_hot_masks,
        find_layer_router,
        get_language_layers,
        get_router_bias_param,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not (Path("/root/.unsloth/llama.cpp") / "llama-server").exists():
        log("Installing prebuilt llama.cpp via Unsloth...")
        install_llama_cpp(just_clone_repo=False)

    hot_profile = json.loads(args.hot_profile.read_text(encoding="utf-8"))
    # Tight 4GB VRAM Hot-408 target: Core L06..L17 top-26 (312) + Shell top-8 (96) = 408
    train_hot, vram389_hot, hot_meta = build_hot_masks(hot_profile, core_k=26, shell_k=8)
    log(f"Hot-expert target set ready: {hot_meta}")

    base_gguf = ensure_base_gguf(Path("/content/base_gguf"))
    log(f"Base GGUF ready: {base_gguf}")

    # Load 4-bit base model ONCE for teacher caching + both KL router variants!
    model, raw_tok = FastModel.from_pretrained(
        model_name=BASE_4BIT_MODEL,
        max_seq_length=1024,
        load_in_4bit=True,
        dtype=None,
    )
    tok = raw_tok.tokenizer if hasattr(raw_tok, "tokenizer") else raw_tok
    layers = get_language_layers(model)

    # Snapshot initial router weights & biases on CPU
    init_router_w: dict[int, torch.Tensor] = {}
    init_router_b: dict[int, torch.Tensor] = {}
    for l in range(len(layers)):
        gate = find_layer_router(layers[l])
        init_router_w[l] = gate.weight.detach().float().cpu().clone()
        _, b_t = get_router_bias_param(gate)
        if b_t is not None:
            init_router_b[l] = b_t.detach().float().cpu().clone()

    texts, ds_stats = build_diverse_kl_corpus(tok, seed=42)
    teacher_cache = cache_teacher_topk(model, tok, texts, max_length=768, topk=64, temp=1.0)

    hard_tasks = json.loads(args.eval_hard.read_text(encoding="utf-8"))["tasks"]
    eval_prompts = [
        tok.apply_chat_template([{"role": "user", "content": t["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        for t in hard_tasks[:12]
    ]

    p55a_npz = args.output_dir / "phase55a_kl_balanced_delta.npz"
    p55b_npz = args.output_dir / "phase55b_kl_strong_delta.npz"

    meta_a = train_kl_router_variant(
        variant_name="phase55a_kl_balanced",
        model=model,
        tok=tok,
        init_router_w=init_router_w,
        init_router_b=init_router_b,
        teacher_cache=teacher_cache,
        eval_prompts=eval_prompts,
        train_hot=train_hot,
        vram389_hot=vram389_hot,
        out_npz=p55a_npz,
        lambda_cache=0.50,
        max_steps=80,
        router_lr=3e-4,
        tau=0.08,
        anchor_l2=0.02,
        temp=1.0,
        seed=42,
    )

    meta_b = train_kl_router_variant(
        variant_name="phase55b_kl_strong",
        model=model,
        tok=tok,
        init_router_w=init_router_w,
        init_router_b=init_router_b,
        teacher_cache=teacher_cache,
        eval_prompts=eval_prompts,
        train_hot=train_hot,
        vram389_hot=vram389_hot,
        out_npz=p55b_npz,
        lambda_cache=1.20,
        max_steps=80,
        router_lr=4e-4,
        tau=0.07,
        anchor_l2=0.01,
        temp=1.0,
        seed=107,
    )

    meta_path = args.output_dir / "phase55_train_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "hot_meta": hot_meta,
                "dataset_stats": ds_stats,
                "teacher_cached_seqs": len(teacher_cache),
                "base_gguf": str(base_gguf),
                "variants": [
                    {"name": meta_a["variant"], "npz": str(p55a_npz), "meta": meta_a},
                    {"name": meta_b["variant"], "npz": str(p55b_npz), "meta": meta_b},
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Stage TRAIN complete -> {meta_path}")
    return 0


def run_stage_eval(args: argparse.Namespace) -> int:
    from run_phase2_hard_eval import run_hard_eval
    from run_phase3_plan_c_v2 import run_compression_eval
    from run_phase3b_eval_only import find_llama_dir
    from run_phase5_router_concentration import apply_delta_patch_to_gguf

    train_bundle = json.loads((args.output_dir / "phase55_train_meta.json").read_text(encoding="utf-8"))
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
        p_meta = apply_delta_patch_to_gguf(base_gguf, npz_path, patched_gguf, router_scale=1.0, lora_scale=0.0)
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
    prior_phase5 = json.loads(args.prior_phase5.read_text(encoding="utf-8")) if args.prior_phase5 and args.prior_phase5.exists() else None
    summary_md = render_phase55_report(train_meta, eval_reports, prior_phase4, prior_phase5)
    (args.output_dir / "phase55_kl_comparison.md").write_text(summary_md, encoding="utf-8")
    (args.output_dir / "phase55_kl_results.json").write_text(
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
    ap.add_argument("--prior-phase5", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "train":
        return run_stage_train(args)
    return run_stage_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
