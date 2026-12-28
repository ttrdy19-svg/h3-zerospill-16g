#!/usr/bin/env python3
"""H3-ZeroSpill 16G — Same-Latent 1:1 VAE FP16 vs INT8 ConvRot Verification & Heatmap Generator.

Decodes the EXACT same saved MiniMax H3 latent twice (`vae-video-dec=fp16` vs `vae-video-dec=int8`) to isolate
pure VAE quantization error (zero DiT seed drift), measuring PSNR, SSIM, MAE, CIE LAB Delta-E (overall, dark-sky,
and skin regions), and generating a 4-panel visual proof grid with a 10x amplified Inferno error heatmap.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np


def sample_frames(mp4_path: Path, indices=(12, 48, 96, 144, 180)) -> dict:
    cap = cv2.VideoCapture(str(mp4_path))
    out, i, want, mx = {}, 0, set(indices), max(indices)
    while i <= mx:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return out


def compute_metrics_and_grid(fp16_mp4: Path, int8_mp4: Path, grid_out: Path) -> dict:
    fa, fb = sample_frames(fp16_mp4), sample_frames(int8_mp4)
    common = sorted(set(fa) & set(fb))
    if not common:
        raise RuntimeError("No overlapping frames found between decoded MP4s.")
    rows = []
    for k in common:
        a, b = fa[k].astype(np.float32), fb[k].astype(np.float32)
        diff = a - b
        mse = float(np.mean(diff * diff))
        psnr = 99.0 if mse < 1e-9 else float(10.0 * np.log10((255.0 ** 2) / mse))
        mae = float(np.mean(np.abs(diff)))
        ga = cv2.cvtColor(fa[k], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(fb[k], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mu1, mu2 = cv2.GaussianBlur(ga, (11, 11), 1.5), cv2.GaussianBlur(gb, (11, 11), 1.5)
        s1 = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1 * mu1
        s2 = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2 * mu2
        s12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1 * mu2
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        ssim = float(np.mean(((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))))
        la = cv2.cvtColor(fa[k], cv2.COLOR_BGR2LAB).astype(np.float32)
        lb = cv2.cvtColor(fb[k], cv2.COLOR_BGR2LAB).astype(np.float32)
        de = np.sqrt(((la[..., 0] - lb[..., 0]) * (100.0 / 255.0)) ** 2 + (la[..., 1] - lb[..., 1]) ** 2 + (la[..., 2] - lb[..., 2]) ** 2)
        dark = ga < 55.0
        ycrcb = cv2.cvtColor(fa[k], cv2.COLOR_BGR2YCrCb)
        skin = (ycrcb[..., 1] >= 133) & (ycrcb[..., 1] <= 173) & (ycrcb[..., 2] >= 77) & (ycrcb[..., 2] <= 127)
        rows.append({
            "frame": k,
            "psnr_db": round(psnr, 2),
            "ssim": round(ssim, 5),
            "mae_255": round(mae, 3),
            "lab_de_mean": round(float(np.mean(de)), 3),
            "dark_lab_de_mean": round(float(np.mean(de[dark])), 3) if np.any(dark) else 0.0,
            "skin_lab_de_mean": round(float(np.mean(de[skin])), 3) if np.any(skin) else 0.0,
        })

    mid = common[len(common) // 2]
    im_a, im_b = fa[mid], fb[mid]
    h, w = im_a.shape[:2]
    heat = cv2.applyColorMap(np.clip(np.mean(np.abs(im_a.astype(np.float32) - im_b.astype(np.float32)), axis=2) * 10.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    crop = np.zeros_like(im_a)
    cy, cx, ch, cw = int(h * 0.10), int(w * 0.30), min(h, 480), min(w // 2 - 4, 600)
    crop[0:h // 2, 0:w // 2] = cv2.resize(im_a[cy:cy + ch, cx:cx + cw], (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    crop[0:h // 2, w // 2:w] = cv2.resize(im_b[cy:cy + ch, cx:cx + cw], (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    crop[h // 2:h, 0:w // 2] = cv2.resize(im_a[0:min(h // 2, 360), 0:min(w // 2, 640)], (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    crop[h // 2:h, w // 2:w] = cv2.resize(im_b[0:min(h // 2, 360), 0:min(w // 2, 640)], (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)

    def tag(img, text):
        o = img.copy()
        cv2.rectangle(o, (8, 8), (min(w - 8, 14 * len(text) + 24), 48), (0, 0, 0), -1)
        cv2.putText(o, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        return o

    grid = np.vstack([
        np.hstack([tag(im_a, "A: VAE FP16 (4.85 GiB)"), tag(im_b, "B: VAE INT8 ConvRot (2.62 GiB)")]),
        np.hstack([tag(heat, "10x Pixel Diff Heatmap (Inferno)"), tag(crop, "1:1 Crops: Top=Face (L:FP16 R:INT8) | Bot=Dark Sky")]),
    ])
    grid = cv2.resize(grid, (1920, int(1920 * grid.shape[0] / grid.shape[1])), interpolation=cv2.INTER_AREA)
    grid_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_out), grid, [cv2.IMWRITE_JPEG_QUALITY, 94])

    return {
        "psnr_db_avg": round(float(np.mean([r["psnr_db"] for r in rows])), 2),
        "ssim_avg": round(float(np.mean([r["ssim"] for r in rows])), 5),
        "mae_255_avg": round(float(np.mean([r["mae_255"] for r in rows])), 3),
        "lab_de_mean": round(float(np.mean([r["lab_de_mean"] for r in rows])), 3),
        "dark_lab_de_mean": round(float(np.mean([r["dark_lab_de_mean"] for r in rows])), 3),
        "skin_lab_de_mean": round(float(np.mean([r["skin_lab_de_mean"] for r in rows])), 3),
        "per_frame": rows,
        "grid_path": str(grid_out),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tela-bin", default=os.environ.get("TELA_BIN", "tela"))
    ap.add_argument("--latent", required=True, help="Saved MiniMax H3 .safetensors latent")
    ap.add_argument("--out-dir", default="out_vae_ab")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_fp16 = out_dir / "vae_fp16.mp4"
    mp4_int8 = out_dir / "vae_int8.mp4"

    timings = {}
    for mode, dst in (("fp16", mp4_fp16), ("int8", mp4_int8)):
        t0 = time.perf_counter()
        subprocess.run([
            args.tela_bin, "decode", str(Path(args.latent).resolve()),
            "-o", str(dst),
            "--quant", f"vae-video-dec={mode}",
            "--crf", "16", "--video-codec", "libx264", "--pix-fmt", "yuv420p",
        ], check=True)
        timings[mode] = round(time.perf_counter() - t0, 2)

    metrics = compute_metrics_and_grid(mp4_fp16, mp4_int8, out_dir / "ab_vae_fp16_vs_int8_grid.jpg")
    print(json.dumps({"timings_s": timings, "speedup": round(timings["fp16"] / max(timings["int8"], 0.01), 2), **metrics}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
