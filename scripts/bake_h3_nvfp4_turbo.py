#!/usr/bin/env python3
"""H3-ZeroSpill 16G — Single-Pass BF16 + Turbo 8-step LoRA -> Native NVFP4/INT4 Baker.

Runs streaming layer-by-layer quantization directly on a 16GB consumer GPU (~3.88 GiB peak VRAM, ~121s on RTX 5060 Ti)
using `sfumato-ai/tela` (`tela quantize`), then verifies 1:1 safetensors tensor-key parity against a base checkpoint.

Zero double-quantization: folds the BF16 LoRA into the pristine BF16 base BEFORE quantizing once to NVFP4/INT4.
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(header_len).decode("utf-8"))
    meta = hdr.get("__metadata__", {})
    keys = sorted(k for k in hdr.keys() if k != "__metadata__")
    dtypes = {}
    for k in keys:
        dt = hdr[k]["dtype"]
        dtypes[dt] = dtypes.get(dt, 0) + 1
    return {"meta": meta, "num_tensors": len(keys), "dtypes": dtypes, "keys": set(keys)}


def sha256_prefix(path: Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tela-bin", default=os.environ.get("TELA_BIN", "tela"), help="Path to tela binary")
    ap.add_argument("--format", choices=["nvfp4", "int4"], default="nvfp4",
                    help="nvfp4 for Blackwell sm_120/sm_121 (RTX 50xx); int4 (W4A8) for Ampere/Ada sm_86/sm_89 (RTX 30xx/40xx/L4)")
    ap.add_argument("--base-bf16", required=True, help="Pristine minimax_h3_ref2va_pruned_bf16.safetensors (40.23 GB)")
    ap.add_argument("--lora", required=True, help="Turbo LoRA BF16 path (e.g. minimax_h3_ref2v_turbo_8step_v1.1_768p_h3turbo_bf16.safetensors)")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--act-scales", required=True, help="Path to Tela bundled h3-act-scales.safetensors")
    ap.add_argument("--out", required=True, help="Output baked .safetensors path")
    ap.add_argument("--compare-base", default="", help="Optional existing base NVFP4 checkpoint to verify 1:1 tensor key parity")
    args = ap.parse_args()

    base_in = Path(args.base_bf16).resolve()
    lora_in = Path(args.lora).resolve()
    scales_in = Path(args.act_scales).resolve()
    out_file = Path(args.out).resolve()
    for p in (base_in, lora_in, scales_in):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input: {p}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        args.tela_bin, "quantize",
        "--format", args.format,
        "--in", str(base_in),
        "--lora", f"{lora_in}:{args.lora_strength}",
        "--act-scales", str(scales_in),
        "-o", str(out_file),
    ]
    print("[H3-ZeroSpill] Running:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    elapsed = round(time.perf_counter() - t0, 2)
    if res.returncode != 0 or not out_file.is_file():
        print(f"[H3-ZeroSpill] Quantize failed (exit={res.returncode}) after {elapsed}s", file=sys.stderr)
        return res.returncode or 1

    hdr = read_safetensors_header(out_file)
    report = {
        "ok": True,
        "format": args.format,
        "elapsed_s": elapsed,
        "output": str(out_file),
        "size_gib": round(out_file.stat().st_size / (1024 ** 3), 3),
        "sha256_16": sha256_prefix(out_file),
        "num_tensors": hdr["num_tensors"],
        "dtypes": hdr["dtypes"],
        "metadata": hdr["meta"],
    }
    if args.compare_base and Path(args.compare_base).is_file():
        ref = read_safetensors_header(Path(args.compare_base))
        report["parity"] = {
            "exact_key_match": hdr["keys"] == ref["keys"],
            "only_in_ref": len(ref["keys"] - hdr["keys"]),
            "only_in_baked": len(hdr["keys"] - ref["keys"]),
            "exact_dtype_counts": hdr["dtypes"] == ref["dtypes"],
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
