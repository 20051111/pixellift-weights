r"""PixelLift V11.2 — Connected-Texture (CTM) Grid-Sliced Patcher (`render_ctm_patch_colab.py`).

Fixes the systemic issue where `render_modernity_gtnh_v112_colab.py` previously skipped all
non-`w==16` textures, causing every `*_ctm.png` / `*-ctm.png` atlas (32x32 2x2 myctmlib/Chisel CTM,
32x(32*K) animated strips, 64x64/192x64 sheets) to fall back to raw 2x Nearest-Neighbor (`nn2_png_bytes`).

Unlike arbitrary UV sheets (which use stride-8 overlapping windows), CTM atlases consist of
independent `16x16` cells laid out on a 2D grid `(n_rows, n_cols)`:
  - Each `16x16` cell is sliced independently so quadrant borders never bleed across neighbors.
  - Every cell runs through the exact V11.2 pipeline (`Stage 1 v4 8-way D4 TTA -> geom_rules ->
    Stage 2 V11.1 6-step PatchGAN + chroma guard -> faithful palette cleanup`).
  - Stitched back cleanly to `(n_rows * 32, n_cols * 32, 4)` ready to merge directly into
    `Modernity-GTNH-PixelLift-V11.2-2x-PRFix.zip`!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v112_geom_probe_colab as v112_ev
import geom_rules as gr_mod
import model_stage1_v4 as m1_v4
import model_stage2_flow_v41 as flow_v41
import model_stage2_v11_gan as v11_mod
import routeA_sampling_clean as ra

REPO = Path("/content/pixellift")
WORK = Path("/content/v112_ctm_patch")
CTM_RE = re.compile(r"[_-]ctm\.png$", re.I)

URL_MODERNITY = "https://github.com/ModernityGTNH/Modernity-GTNH/releases/download/weekly-29x-2026-12-28/Modernity-29x-65a0d0e.zip"
URL_GTNH_IN = "https://github.com/20051111/pixellift-weights/releases/download/gtnh-input-v1/PixelLift-GTNH-input.zip"


def download_fast(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 10000:
        print(f"[DL] Cached {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB)", flush=True)
        return
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "PixelLift-V11.2-CTM"})
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as f:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
    tmp.replace(dst)
    print(f"[DL] Downloaded {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB) in {time.monotonic()-t0:.1f}s", flush=True)


def encode_png(rgba_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG", compress_level=5)
    return buf.getvalue()


def run_v112_cells(
    m1,
    m2,
    cells_16: list[np.ndarray],
    dev: torch.device,
    pool: concurrent.futures.ThreadPoolExecutor,
) -> list[np.ndarray]:
    N = len(cells_16)
    if N == 0:
        return []
    out_32: list[np.ndarray] = []
    macro = 2048
    t0 = time.monotonic()
    for start in range(0, N, macro):
        sub = cells_16[start : start + macro]
        raw_tta = v112_ev.predict_raw_stage1(m1, sub, dev, use_d4_tta=True)
        bp_list = list(pool.map(lambda pair: gr_mod.regularize_blueprint(pair[0], pair[1])[0], zip(raw_tta, sub)))
        bp_arr = np.stack(bp_list, axis=0).astype(np.float32)

        lr_t = torch.from_numpy(np.stack([a.astype(np.float32) / 255.0 for a in sub])).permute(0, 3, 1, 2).to(dev)
        bp_t = torch.from_numpy(bp_arr).to(dev)
        for i in range(0, len(sub), 128):
            p_rgba = v11_mod.sample_v11_rgba(
                m2, lr_t[i : i + 128], bp_t[i : i + 128], steps=v11_mod.V11_STEPS, chroma_guard=True, chroma_margin=0.018
            )
            arr = p_rgba.permute(0, 2, 3, 1).cpu().numpy()
            for j in range(arr.shape[0]):
                u8 = np.round(arr[j] * 255.0).clip(0, 255).astype(np.uint8)
                u8 = ra.faithful_palette_clean_balanced(u8, sub[i + j], low_merge_radius=8.5, high_merge_radius=4.2)
                out_32.append(u8)
        done = min(start + macro, N)
        dt = time.monotonic() - t0
        print(f"  [CTM-V11.2] {done}/{N} cells ({done/max(dt,0.1):.1f} cell/s, elapsed {dt:.1f}s)", flush=True)
    return out_32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(WORK))
    ap.add_argument("--max-cells", type=int, default=1024)
    ap.add_argument("--out-zip", default="")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    p_mod = work / "Modernity-29x-65a0d0e.zip"
    p_gt = work / "PixelLift-GTNH-input.zip"
    download_fast(URL_MODERNITY, p_mod)
    download_fast(URL_GTNH_IN, p_gt)

    z_mod = zipfile.ZipFile(p_mod)
    z_gt = zipfile.ZipFile(p_gt)
    s_mod = set(z_mod.namelist())
    s_gt = set(z_gt.namelist())

    cells_16: list[np.ndarray] = []
    meta = []  # (path, n_rows, n_cols, start_idx)
    skipped = 0
    for n in sorted(s_mod | s_gt):
        if not CTM_RE.search(n):
            continue
        z = z_mod if n in s_mod else z_gt
        try:
            with Image.open(io.BytesIO(z.read(n))) as im:
                w, h = im.size
                if w < 16 or h < 16 or (w % 16 != 0) or (h % 16 != 0):
                    skipped += 1
                    continue
                n_cols, n_rows = w // 16, h // 16
                if n_rows * n_cols > args.max_cells:
                    skipped += 1
                    continue
                a = np.array(im.convert("RGBA"), dtype=np.uint8)
                if not a[:, :, 3].any():
                    skipped += 1
                    continue
        except Exception:
            skipped += 1
            continue

        start = len(cells_16)
        for r in range(n_rows):
            for c in range(n_cols):
                cells_16.append(a[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16, :].copy())
        meta.append((n, n_rows, n_cols, start))

    print(f"[CTM-Patch] Selected {len(meta)} CTM atlases ({len(cells_16)} total 16x16 cells, skipped={skipped}).", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_dir = REPO / "weights" / "v10_decoupled"
    ck1 = torch.load(w_dir / "stage1_blueprint_v4.pt", map_location="cpu", weights_only=True)
    m1 = m1_v4.BlueprintNetV4(**ck1["cfg"]).to(dev).eval()
    m1.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck1["model"].items()})
    ck2 = torch.load(w_dir / "stage2_v111_patchgan.pt", map_location="cpu", weights_only=True)
    m2 = flow_v41.PixelFlowUNetV41(**ck2["cfg"]).to(dev).eval()
    m2.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck2["model"].items()})

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    t0 = time.monotonic()
    preds_all = run_v112_cells(m1, m2, cells_16, dev, pool)
    pool.shutdown()

    out_zip = Path(args.out_zip) if args.out_zip else (work / "v112_ctm_patch.zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as dst:
        for n, n_rows, n_cols, start in meta:
            sub = preds_all[start : start + n_rows * n_cols]
            if n_rows == 1 and n_cols == 1:
                out_u8 = sub[0]
            else:
                rows = [
                    np.concatenate(sub[r * n_cols : (r + 1) * n_cols], axis=1)
                    for r in range(n_rows)
                ]
                out_u8 = np.concatenate(rows, axis=0)
            dst.writestr(n, encode_png(out_u8))

    sz_mb = out_zip.stat().st_size / 1024.0 / 1024.0
    print(f"[CTM-Patch] Done in {time.monotonic()-t0:.1f}s | {out_zip} ({sz_mb:.2f} MB, {len(meta)} CTM PNGs)", flush=True)


if __name__ == "__main__":
    main()
