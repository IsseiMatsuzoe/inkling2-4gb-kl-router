r"""Local Reusable Surgical Delta Patcher for Inkling 2 Mini GGUFs (Official OR Uncensored/Heretic Derivatives).

Usage:
  python src/apply_surgical_patch.py \
      --base path/to/Inkling-2-Mini-UD-Q2_K_XL.gguf \
      --patch path/to/phase55a_kl_balanced_delta.npz \
      --out path/to/Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf \
      --router-scale 1.0 --lora-scale 0.0

Works on BOTH `inkling2_loop` (Mainline_Support / Unsloth) and `inkling2` (derivative) GGUFs!
Preserves all 528+ MoE experts, embeddings, output head, and norms BIT-EXACT.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np


UNSLOTH_ALIAS = {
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


def apply_patch(
    base_gguf: Path,
    patch_npz: Path,
    out_gguf: Path,
    router_scale: float = 1.0,
    lora_scale: float = 1.0,
) -> dict:
    import gguf

    t0 = time.perf_counter()
    deltas = dict(np.load(str(patch_npz)))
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
            print(f"[WARN] skipped KV {key}: {e}")

    def _writer_shape(arr: np.ndarray, logical_np_shape: tuple[int, ...], qtype) -> tuple[int, ...]:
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

    def lookup_delta(gname: str):
        key = gname
        if key not in deltas:
            m = re.match(r"^(blk\.\d+\.)(.+)$", gname)
            if m and m.group(2) in UNSLOTH_ALIAS:
                alt = m.group(1) + UNSLOTH_ALIAS[m.group(2)]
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
                print(f"[SKIP UNSUPPORTED QUANT] {name} ({base_qtype.name}): {e} -> preserving bit-exact")
                raw_bytes = bt.data
                w_shape = _writer_shape(raw_bytes, np_shape, base_qtype)
                writer.add_tensor_info(name, w_shape, raw_bytes.dtype, raw_bytes.nbytes, raw_dtype=base_qtype)
                prepared.append(raw_bytes)
                preserved_n += 1
                continue

            assert f32.shape == d_arr.shape, f"Shape mismatch {name}: {f32.shape} vs {d_arr.shape}"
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

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for payload in prepared:
        writer.write_tensor_data(payload)
    writer.close()

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "arch": arch,
        "elapsed_sec": elapsed,
        "base_gb": round(base_gguf.stat().st_size / 1e9, 3),
        "out_gb": round(out_gguf.stat().st_size / 1e9, 3),
        "patched_tensors": patched_n,
        "preserved_tensors": preserved_n,
    }
    print("Surgical patch complete:", meta)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--patch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--router-scale", type=float, default=1.0)
    ap.add_argument("--lora-scale", type=float, default=1.0)
    args = ap.parse_args()
    apply_patch(args.base, args.patch, args.out, args.router_scale, args.lora_scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
