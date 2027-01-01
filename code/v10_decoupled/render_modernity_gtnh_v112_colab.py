r"""PixelLift V11.2 — Official `Modernity + GTNH` Production Renderer & Direct `V9-Beta1` Pack Audit (Colab GPU).

Follows `code/v8.1/export8.py`'s EXACT `merge()` + `policy()` + `plan()` rules on the user's real production inputs:
  - Base pack (`source`):  `ModernityGTNH/Modernity-GTNH` (`Modernity-29x-65a0d0e.zip`)
  - GTNH supplement:       `20051111/pixellift-weights` (`PixelLift-GTNH-input.zip`, release `gtnh-input-v1`)
  - Existing finished pack: `20051111/pixellift-weights` (`Modernity-GTNH-PixelLift-V9-Beta1-2x.zip`, release `v9-beta1`)

Outputs (compact & Clash-safe for fast local assembly into the complete game-ready `Modernity-GTNH-PixelLift-V11.2-2x.zip`!):
  1. `v112_rendered_tiles.zip` (chunked <= 4MB parts): ONLY the V11.2 GPU-rendered 32x PNGs (every `16x16` &
     vertical-strip `16x16K` `model` texture across Modernity + GTNH) — local `assemble_local_pack_v112.py`
     merges this with `Modernity-29x-65a0d0e.zip` + `PixelLift-GTNH-input.zip` (applying exact `nn2()` UI-safe
     rules & byte-exact non-PNG preservation) to build the complete ~550 MB game-ready zip locally in ~30s!
  2. Direct Apples-to-Apples Quality Audit (`v112_vs_v9beta1_audit.json`):
     - Compares **V11.2 New Pack** vs **Existing `V9-Beta1` Pack** across:
       (a) ALL overlapping `test_v2` textures with Faithful 32x ground truth (exact `MAE`, `Edge MAE`, `aIoU`,
           `tile_seam`, `detail_ratio`, `contrast_ratio`, `bimodal_blur`, `extra_colors`, head-to-head win-rates!)
       (b) Pack-wide no-reference pixel-art quality metrics across ALL rendered Modernity & GTNH textures
           (16x downsampling color fidelity, dirty intermediate color ratio, contrast preservation, tile seam!).
  3. Visual Comparison Showcases (non-blind spotlight on classic Modernity + GTNH textures):
     - `v112_vs_v9beta1_showcase_modernity.png` (8 classic Modernity base textures: `16x | V9-Beta1 老包 | V11.2 新包`)
     - `v112_vs_v9beta1_showcase_gtnh.png`      (8 classic GTNH mod textures:      `16x | V9-Beta1 老包 | V11.2 新包`)
  4. Sealed 16-Item Double-Blind A/B Pack (`v112_vs_v9beta1_blind_part1.png`, `part2.png`, `v112_vs_v9beta1_blind_key.json`)
     on unseen `test_v2` pairs present in BOTH `Modernity+GTNH` and `V9-Beta1` (ZERO blind spoilers printed!).
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import random
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_orthodox_train_v2_colab as audit_mod
import eval_routeA_probe_colab as ra_eval
import eval_stage6_blind_test_colab as s6
import eval_v112_geom_probe_colab as v112_ev
import geom_d4_symmetry as gd4
import geom_rules as gr_mod
import model_stage2_v11_gan as v11_mod
import routeA_sampling_clean as ra
import train_stage2_colab as s2_base
import train_stage2_v111_gan_colab as v111_tr

WORK = Path("/content/v112_modernity_pack")
REPO = Path("/content/pixellift")
SEED = 20271128

URL_MODERNITY = "https://github.com/ModernityGTNH/Modernity-GTNH/releases/download/weekly-29x-2026-12-28/Modernity-29x-65a0d0e.zip"
URL_GTNH_IN = "https://github.com/20051111/pixellift-weights/releases/download/gtnh-input-v1/PixelLift-GTNH-input.zip"
URL_V9_BETA1 = "https://github.com/20051111/pixellift-weights/releases/download/v9-beta1/Modernity-GTNH-PixelLift-V9-Beta1-2x.zip"


def download_fast(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 10000:
        print(f"[DL] Cached {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB)", flush=True)
        return
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "PixelLift-V11.2"})
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as f:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
    tmp.replace(dst)
    print(f"[DL] Downloaded {dst.name} ({dst.stat().st_size/1024/1024:.1f} MB) in {time.monotonic() - t0:.1f}s", flush=True)


def encode_png(rgba_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _prep_sym_and_reg(args):
    raw_bp, lr_u8 = args
    si = gd4.detect_16x_symmetries(lr_u8)
    si_bp = dict(si)
    si_bp["struct_syms"] = si["vis_syms"]
    bp = gd4.apply_blueprint_symmetry_lock(raw_bp, si_bp)
    bp_reg = gr_mod.regularize_blueprint(bp, lr_u8)[0]
    return bp_reg, si


def _post_clean(args):
    u8, lr_u8, si = args
    u8 = ra.faithful_palette_clean_balanced(u8, lr_u8, low_merge_radius=8.5, high_merge_radius=4.2)
    u8 = gd4.apply_stage2_exact_visual_symmetry(u8, si)
    return u8


def upscale_tiles_v112_fast(
    m1,
    m2,
    tiles_16: list[np.ndarray],
    dev: torch.device,
    tag: str,
    pool: concurrent.futures.ThreadPoolExecutor,
) -> list[np.ndarray]:
    """High-throughput V11.2 pipeline using batched GPU inference + multi-threaded CPU geometry/palette cleanup."""
    N = len(tiles_16)
    if N == 0:
        return []
    t0 = time.monotonic()
    results: list[np.ndarray] = []
    macro = 2048
    for start in range(0, N, macro):
        sub = tiles_16[start : start + macro]
        raw_tta = v112_ev.predict_raw_stage1(m1, sub, dev, use_d4_tta=True)

        prep_out = list(pool.map(_prep_sym_and_reg, [(raw_tta[i], sub[i]) for i in range(len(sub))]))
        bp_arr = np.stack([x[0] for x in prep_out], axis=0).astype(np.float32)
        sym_infos = [x[1] for x in prep_out]

        lr_t = torch.from_numpy(np.stack([a.astype(np.float32) / 255.0 for a in sub])).permute(0, 3, 1, 2).to(dev)
        bp_t = torch.from_numpy(bp_arr).to(dev)
        raw_u8s: list[np.ndarray] = []
        for i in range(0, len(sub), 128):
            p_rgba = v11_mod.sample_v11_rgba(
                m2, lr_t[i : i + 128], bp_t[i : i + 128], steps=v11_mod.V11_STEPS, chroma_guard=True, chroma_margin=0.018
            )
            arr = p_rgba.permute(0, 2, 3, 1).cpu().numpy()
            for j in range(arr.shape[0]):
                raw_u8s.append(np.round(arr[j] * 255.0).clip(0, 255).astype(np.uint8))

        clean_sub = list(pool.map(_post_clean, [(raw_u8s[i], sub[i], sym_infos[i]) for i in range(len(sub))]))
        results.extend(clean_sub)
        done = min(start + macro, N)
        dt = time.monotonic() - t0
        print(f"  [{tag}] {done}/{N} frames ({done/max(dt,0.1):.1f} frames/s, elapsed {dt:.1f}s)", flush=True)
    return results


def render_3col_pack_showcase(
    rows: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]],
    title: str,
    out_path: Path,
    scale: int = 6,
) -> None:
    """3-column real-pack visual comparison: `16x 原图 | V9-Beta1 老成品包 | V11.2 新成品包`."""
    tile = 32 * scale
    left_w, col_gap, row_gap = 270, 22, 22
    hdr_h, cap_h, pad = 72, 26, 22
    W = pad * 2 + left_w + 3 * tile + 2 * col_gap
    H = hdr_h + len(rows) * (tile + cap_h + row_gap) + pad
    canvas = Image.new("RGB", (W, H), (22, 24, 30))
    dr = ImageDraw.Draw(canvas)
    f_title = s2_base.load_font(20)
    f_col = s2_base.load_font(14)
    f_sub = s2_base.load_font(12)

    dr.text((pad, 14), title, fill=(242, 246, 255), font=f_title)
    headers = ["16x Source", "V9-Beta1 Old Pack", "V11.2 New Pack"]
    hcols = [(185, 195, 210), (245, 185, 120), (115, 235, 165)]
    for ci, (h, hc) in enumerate(zip(headers, hcols)):
        cx = pad + left_w + ci * (tile + col_gap)
        dr.text((cx, 46), h, fill=hc, font=f_col)

    for ri, (src_tag, path, lr16, v9_32, v112_32) in enumerate(rows):
        ry = hdr_h + ri * (tile + cap_h + row_gap)
        fname = path.split("/")[-1]
        if len(fname) > 30:
            fname = fname[:27] + "..."
        dr.text((pad, ry + 6), f"[{src_tag}]", fill=(155, 205, 255), font=f_col)
        dr.text((pad, ry + 28), fname, fill=(225, 232, 242), font=f_sub)
        u_lr = len(np.unique(lr16[lr16[:, :, 3] > 127][:, :3], axis=0)) if (lr16[:, :, 3] > 127).any() else 0
        u_v9 = len(np.unique(v9_32[v9_32[:, :, 3] > 127][:, :3], axis=0)) if (v9_32[:, :, 3] > 127).any() else 0
        u_112 = len(np.unique(v112_32[v112_32[:, :, 3] > 127][:, :3], axis=0)) if (v112_32[:, :, 3] > 127).any() else 0
        dr.text((pad, ry + 56), f"Colors: 16x={u_lr} | V9={u_v9} | V11.2={u_112}", fill=(165, 178, 195), font=f_sub)
        # 16x downsampling color fidelity MAE
        def _d16_mae(im32):
            a = im32[:, :, 3].astype(np.float32) / 255.0
            pm = (im32[:, :, :3].astype(np.float32) * a[:, :, None]).reshape(16, 2, 16, 2, 3).mean(axis=(1, 3))
            ab = a.reshape(16, 2, 16, 2).mean(axis=(1, 3))
            m = (lr16[:, :, 3] > 127) & (ab > 0.74)
            if not m.any():
                return 0.0
            return float(np.abs(pm[m] / ab[m, None] - lr16[m, :3].astype(np.float32)).mean())
        dr.text((pad, ry + 78), f"16x Fidelity MAE: V9={_d16_mae(v9_32):.1f} -> V11.2={_d16_mae(v112_32):.1f}", fill=(140, 225, 175), font=f_sub)

        imgs = [lr16.repeat(2, axis=0).repeat(2, axis=1), v9_32, v112_32]
        caps = ["16x Input", f"V9-Beta1 ({u_v9}c)", f"V11.2 ({u_112}c)"]
        bds = [(76, 84, 98), (150, 115, 78), (72, 165, 115)]
        for ci, (im_arr, cap, bd) in enumerate(zip(imgs, caps, bds)):
            cx = pad + left_w + ci * (tile + col_gap)
            comp = s2_base.checker_rgb(im_arr, scale=scale)
            canvas.paste(comp, (cx, ry))
            dr.rectangle([cx - 1, ry - 1, cx + tile, ry + tile], outline=bd, width=2 if ci == 2 else 1)
            dr.text((cx, ry + tile + 4), cap, fill=(165, 175, 190), font=f_sub)
    canvas.save(out_path)


def split_chunks(src: Path, out_dir: Path, stem: str, chunk_bytes: int = 3 * 1024 * 1024) -> int:
    raw = src.read_bytes()
    n = 0
    for i in range(0, len(raw), chunk_bytes):
        (out_dir / f"{stem}.part{n:03d}").write_bytes(raw[i : i + chunk_bytes])
        n += 1
    return n


def main() -> None:
    t_all = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    print(f"[V11.2 Modernity+GTNH Pack] GPU: {torch.cuda.get_device_name(0)}, CPUs: {os.cpu_count()}", flush=True)

    # 1. Download Modernity base pack + GTNH input pack + Existing V9-Beta1 finished pack (1 Gbps on Colab!)
    p_mod = WORK / "Modernity-29x-65a0d0e.zip"
    p_gtnh = WORK / "PixelLift-GTNH-input.zip"
    p_v9 = WORK / "Modernity-GTNH-PixelLift-V9-Beta1-2x.zip"
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as dl_ex:
        f1 = dl_ex.submit(download_fast, URL_MODERNITY, p_mod)
        f2 = dl_ex.submit(download_fast, URL_GTNH_IN, p_gtnh)
        f3 = dl_ex.submit(download_fast, URL_V9_BETA1, p_v9)
        f1.result(); f2.result(); f3.result()

    # 2. Exact `export8.py` merge & plan on Modernity + GTNH
    sys.path.insert(0, str(REPO / "code/v8.1"))
    import export8

    z_mod = zipfile.ZipFile(p_mod)
    z_gt = zipfile.ZipFile(p_gtnh)
    z_v9 = zipfile.ZipFile(p_v9)
    origins, status = export8.merge(z_mod, z_gt)
    pngs = [n for n in origins if export8.ispng(n)]
    print(f"[Merge] Total entries: {len(origins)} | Total PNGs: {len(pngs)} (Modernity={sum(1 for n in pngs if origins[n]=='Modernity')}, GTNH={sum(1 for n in pngs if origins[n]=='GTNH')})", flush=True)

    jobs = []  # (path, origin, n_rows, n_cols)
    frames_16: list[np.ndarray] = []
    skipped = Counter()
    ctm_re = re.compile(r"[_-]ctm\.png$", re.I)

    def _raw(n: str) -> bytes:
        return (z_mod if origins[n] == "Modernity" else z_gt).read(n)

    for n in pngs:
        try:
            raw_b = _raw(n)
            x = export8.arr(raw_b)
        except Exception:
            skipped["unreadable"] += 1
            continue
        side_n = n + ".mcmeta"
        side_b = _raw(side_n) if side_n in origins else None
        pl = export8.plan(n, x, side_b)
        if pl["action"] != "model":
            skipped[f"policy:{pl['action']}"] += 1
            continue
        th, tw = pl["tile"]
        h, w = x.shape[:2]
        # Natively render ALL 16x16 & vertical-strip 16x(16*K) textures with V11.2!
        if tw == 16 and th == 16 and w == 16 and (h % 16 == 0) and (h // 16 <= 128):
            kf = h // 16
            jobs.append((n, origins[n], kf, 1))
            for f in range(kf):
                frames_16.append(x[f * 16 : (f + 1) * 16, :, :])
        # Natively slice & render multi-tile CTM atlases (e.g. 32x32 2x2 myctmlib/Chisel CTM,
        # 32x(32*K) animated CTM strips, 64x64/192x64 sheets) as independent 16x16 cells
        # so border pixels never bleed across quadrants and no CTM falls back to NN2.
        elif ctm_re.search(n) and (w % 16 == 0) and (h % 16 == 0):
            n_cols = w // 16
            n_rows = h // 16
            if n_rows * n_cols <= 1024:
                jobs.append((n, origins[n], n_rows, n_cols))
                for r in range(n_rows):
                    for c in range(n_cols):
                        frames_16.append(x[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16, :])
            else:
                skipped[f"non16_ctm_too_large:{w}x{h}"] += 1
        else:
            skipped[f"non16_model:{w}x{h}"] += 1

    n_mod_jobs = sum(1 for _, o, _, _ in jobs if o == "Modernity")
    n_gt_jobs = sum(1 for _, o, _, _ in jobs if o == "GTNH")
    n_ctm_jobs = sum(1 for p, _, _, _ in jobs if ctm_re.search(p))
    print(f"[Plan] V11.2 16x+CTM model targets: {len(jobs)} PNGs (Modernity={n_mod_jobs}, GTNH={n_gt_jobs}, CTM={n_ctm_jobs}) -> {len(frames_16)} total 16x16 tiles | skipped/other={dict(skipped.most_common(6))}", flush=True)

    # 3. Render ALL 16x frames with V11.2 champion
    m1, m2 = v112_ev.load_v111_models(dev)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(4, os.cpu_count() or 4))
    frames_32 = upscale_tiles_v112_fast(m1, m2, frames_16, dev, "Modernity+GTNH-V11.2", pool)

    # 4. Pack compact V11.2 rendered tiles zip (for fast local merge!) AND keep index for direct V9-Beta1 comparison
    tiles_zip = WORK / "v112_rendered_tiles.zip"
    rendered_map: dict[str, np.ndarray] = {}
    cursor = 0
    t_zip = time.monotonic()
    with zipfile.ZipFile(tiles_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        # Encode PNGs in parallel on CPU!
        def _pack_one(item):
            path, _, n_rows, n_cols, sub_frames = item
            if n_rows == 1 and n_cols == 1:
                out_arr = sub_frames[0]
            elif n_cols == 1:
                out_arr = np.concatenate(sub_frames, axis=0)
            else:
                rows = [
                    np.concatenate(sub_frames[r * n_cols : (r + 1) * n_cols], axis=1)
                    for r in range(n_rows)
                ]
                out_arr = np.concatenate(rows, axis=0)
            return path, encode_png(out_arr), (out_arr if (n_rows == 1 and n_cols == 1) else None)

        work_items = []
        for path, orig, n_rows, n_cols in jobs:
            cnt = n_rows * n_cols
            sub_f = frames_32[cursor : cursor + cnt]
            cursor += cnt
            work_items.append((path, orig, n_rows, n_cols, sub_f))

        for path, png_b, single_arr in pool.map(_pack_one, work_items):
            zout.writestr(path, png_b)
            if single_arr is not None:
                rendered_map[path] = single_arr
    pool.shutdown(wait=True)
    tile_mb = tiles_zip.stat().st_size / 1024.0 / 1024.0
    n_chunks = split_chunks(tiles_zip, WORK, "v112_tiles", chunk_bytes=3 * 1024 * 1024)
    print(f"[Pack] Saved {tiles_zip.name} ({len(jobs)} PNGs, {tile_mb:.2f} MB -> {n_chunks} chunks) in {time.monotonic() - t_zip:.1f}s", flush=True)

    # 5. DIRECT COMPARISON: V11.2 New Pack vs Existing `V9-Beta1` Pack!
    # 5A. Reference-based audit on ALL overlapping sealed `test_v2` textures that exist in BOTH V9-Beta1 and our Modernity+GTNH pack!
    print("[Audit] Comparing V11.2 New Pack vs Existing V9-Beta1 Pack on overlapping test_v2 & pack-wide textures...", flush=True)
    test_items = s6.assemble_sealed_test_v2()
    v9_names = set(z_v9.namelist())
    sys.path.insert(0, str(REPO / "code/v9"))
    import p7_metrics

    ov_items, ov_v9, ov_v112 = [], [], []
    for it in test_items:
        p = it["path"]
        # Map 1.21 `block/`/`item/` -> 1.7.10 `blocks/`/`items/` if needed, or exact match
        cand_p = p if (p in rendered_map and p in v9_names) else None
        if cand_p is None:
            p17 = p.replace("/textures/block/", "/textures/blocks/").replace("/textures/item/", "/textures/items/")
            if p17 in rendered_map and p17 in v9_names:
                cand_p = p17
        if cand_p is None:
            continue
        # Only compare against Faithful 32x GT when the 16x input in Modernity+GTNH actually matches the test_v2 16x input!
        lr_pack = export8.arr(_raw(cand_p))
        if lr_pack.shape != (16, 16, 4):
            continue
        if float(np.abs(lr_pack.astype(np.float32) - it["lr"].astype(np.float32)).mean()) > 4.0:
            continue
        im_v9 = export8.arr(z_v9.read(cand_p))
        if im_v9.shape != (32, 32, 4):
            continue
        ov_items.append({**it, "pack_path": cand_p, "pack_origin": origins[cand_p]})
        ov_v9.append(im_v9)
        ov_v112.append(rendered_map[cand_p])

    print(f"[Audit-GT] Exact 16x-matched overlap between test_v2 and Modernity+GTNH V9-Beta1: {len(ov_items)} textures", flush=True)
    gt_comp = {}
    if len(ov_items) >= 20:
        m_v9 = s6.compute_full_metrics(ov_v9, ov_items, p7_metrics)
        m_112 = s6.compute_full_metrics(ov_v112, ov_items, p7_metrics)
        d_v9 = v111_tr.compute_extra_val_diagnostics(ov_v9, ov_items)
        d_112 = v111_tr.compute_extra_val_diagnostics(ov_v112, ov_items)
        ms9 = [s2_base.compute_rgba_metrics(a, it["hr"]) for a, it in zip(ov_v9, ov_items)]
        ms112 = [s2_base.compute_rgba_metrics(a, it["hr"]) for a, it in zip(ov_v112, ov_items)]
        p7_9 = [p7_metrics.evaluate_pair(a, it["lr"], it["hr"]) for a, it in zip(ov_v9, ov_items)]
        p7_112 = [p7_metrics.evaluate_pair(a, it["lr"], it["hr"]) for a, it in zip(ov_v112, ov_items)]

        def _wr(av, bv, lo=True):
            w = sum(1 for a, b in zip(av, bv) if (b < a - 1e-6 if lo else b > a + 1e-6))
            t = sum(1 for a, b in zip(av, bv) if abs(b - a) <= 1e-6)
            l = len(av) - w - t
            return {"v112_wins": w, "ties": t, "v9_wins": l, "win_rate": round(w / max(w + l, 1), 4)}

        cut_i = [i for i, m in enumerate(ms9) if m["is_cut"]]
        sol_i = [i for i, m in enumerate(ms9) if not m["is_cut"]]
        gt_comp = {
            "n_overlap": len(ov_items),
            "v9_beta1": {**m_v9, **d_v9},
            "v112_new": {**m_112, **d_112},
            "head_to_head": {
                "premul_mae": _wr([m["premul_mae"] for m in ms9], [m["premul_mae"] for m in ms112], True),
                "edge_mae": _wr([m["edge_mae"] for m in ms9], [m["edge_mae"] for m in ms112], True),
                "cutout_alpha_iou": _wr([ms9[i]["a_iou"] for i in cut_i], [ms112[i]["a_iou"] for i in cut_i], False),
                "tile_seam": _wr([p7_9[i]["tile_seam"] for i in sol_i], [p7_112[i]["tile_seam"] for i in sol_i], True),
                "detail_closer_to_1": _wr([abs(m["detail_ratio"] - 1.0) for m in ms9], [abs(m["detail_ratio"] - 1.0) for m in ms112], True),
            },
        }

    # 5B. Pack-Wide No-Reference Audit across 3,000 stratified Modernity + GTNH textures present in BOTH V9-Beta1 & V11.2!
    rng = random.Random(SEED)
    both_mod = [p for p, o, nr, nc in jobs if o == "Modernity" and nr == 1 and nc == 1 and p in v9_names]
    both_gt = [p for p, o, nr, nc in jobs if o == "GTNH" and nr == 1 and nc == 1 and p in v9_names]
    sample_nr = rng.sample(both_mod, min(1500, len(both_mod))) + rng.sample(both_gt, min(1500, len(both_gt)))

    def _nr_stats(paths: list[str], is_v112: bool) -> dict:
        d16_maes, seams, col_ratios, hf_stds, over200 = [], [], [], [], 0
        for p in paths:
            lr = export8.arr(_raw(p))
            im = rendered_map[p] if is_v112 else export8.arr(z_v9.read(p))
            if im.shape != (32, 32, 4):
                continue
            vis32 = im[:, :, 3] > 127
            vis16 = lr[:, :, 3] > 127
            if not vis32.any() or not vis16.any():
                continue
            # 16x downsampling faithfulness
            a = im[:, :, 3].astype(np.float32) / 255.0
            pm = (im[:, :, :3].astype(np.float32) * a[:, :, None]).reshape(16, 2, 16, 2, 3).mean(axis=(1, 3))
            ab = a.reshape(16, 2, 16, 2).mean(axis=(1, 3))
            m = vis16 & (ab > 0.74)
            if m.any():
                d16_maes.append(float(np.abs(pm[m] / ab[m, None] - lr[m, :3].astype(np.float32)).mean()))
            # Tile seam on solid blocks
            if bool(np.all(lr[:, :, 3] > 250)):
                rgb = im[:, :, :3].astype(np.float32)
                s_lr = float(np.abs(rgb[:, 0] - rgb[:, -1]).mean())
                s_tb = float(np.abs(rgb[0, :] - rgb[-1, :]).mean())
                seams.append(0.5 * (s_lr + s_tb))
            # Color count & 32x high-frequency richness
            u32 = len(np.unique(im[vis32][:, :3], axis=0))
            u16 = max(len(np.unique(lr[vis16][:, :3], axis=0)), 1)
            col_ratios.append(u32 / float(u16))
            if u32 > 200:
                over200 += 1
            # 32x subpixel texture richness (mean std inside each 2x2 cell)
            y32 = (0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]).astype(np.float32)
            cell_std = y32.reshape(16, 2, 16, 2).std(axis=(1, 3))
            hf_stds.append(float(cell_std[vis16].mean()))
        return {
            "n_sampled": len(d16_maes),
            "down16_fidelity_mae": round(float(np.mean(d16_maes)), 3),
            "solid_tile_seam": round(float(np.mean(seams)), 3) if seams else 0.0,
            "avg_32x_subpixel_richness": round(float(np.mean(hf_stds)), 3),
            "avg_color_expansion_ratio": round(float(np.mean(col_ratios)), 2),
            "n_over_200_colors": over200,
        }

    nr_comp = {
        "v9_beta1": _nr_stats(sample_nr, False),
        "v112_new": _nr_stats(sample_nr, True),
    }

    # 5C. Render 16-item SEALED Double-Blind A/B Pack (V11.2 vs V9-Beta1) on clean Modernity + GTNH textures!
    # Pick 8 from ov_items (with GT!) + 8 iconic Modernity textures (e.g. diamond_sword, oak_planks, crafting_table, etc.)
    blind_pool = []
    used_bp = set()
    # First pick 16 from ov_items if plenty (all have exact 32x Faithful GT for Row 2!)
    clean_ov = []
    for idx, it in enumerate(ov_items):
        fm = audit_mod.compute_faithfulness_metrics(it["lr"], it["hr"])
        if not ((fm["out_of_gamut"] > 0.45) and (fm["local_chamfer"] > 12.0)):
            ab_d = float(np.abs(ov_v9[idx].astype(np.float32) - ov_v112[idx].astype(np.float32)).mean())
            if ab_d >= 2.0:
                clean_ov.append(idx)
    rng_b = random.Random(SEED + 55)
    rng_b.shuffle(clean_ov)
    chosen_b = clean_ov[:16]
    key_items, sheet_rows = [], []
    for k, idx in enumerate(chosen_b, 1):
        bid = f"P{k:02d}"
        it = ov_items[idx]
        used_bp.add(it["pack_path"])
        swap = rng_b.random() < 0.5
        if swap:
            img_a, img_b = ov_v112[idx], ov_v9[idx]
            a_id, b_id = "v11.2", "v9_beta1"
        else:
            img_a, img_b = ov_v9[idx], ov_v112[idx]
            a_id, b_id = "v9_beta1", "v11.2"
        cat = "Modernity底包" if it["pack_origin"] == "Modernity" else "GTNH补图"
        sheet_rows.append((bid, cat, it, img_a, img_b))
        key_items.append(
            {
                "blind_id": bid,
                "cat": cat,
                "group": it["group"],
                "path": it["pack_path"],
                "A": a_id,
                "B": b_id,
                "old_m": s2_base.compute_rgba_metrics(ov_v9[idx], it["hr"]),
                "new_m": s2_base.compute_rgba_metrics(ov_v112[idx], it["hr"]),
            }
        )
    if len(sheet_rows) >= 10:
        half = (len(sheet_rows) + 1) // 2
        ra_eval.render_blind_pair_sheet(sheet_rows[:half], "V11.2 新成品包 vs V9-Beta1 老成品包 双盲 A/B（上）", WORK / "v112_vs_v9beta1_blind_part1.png", scale=6)
        ra_eval.render_blind_pair_sheet(sheet_rows[half:], "V11.2 新成品包 vs V9-Beta1 老成品包 双盲 A/B（下）", WORK / "v112_vs_v9beta1_blind_part2.png", scale=6)
        (WORK / "v112_vs_v9beta1_blind_key.json").write_text(json.dumps({"seed": SEED, "items": key_items}, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5D. Render Unblinded Real-Pack Showcase (strictly disjoint from blind items!) for Modernity & GTNH!
    mod_want = [
        "assets/minecraft/textures/items/diamond_sword.png",
        "assets/minecraft/textures/items/iron_pickaxe.png",
        "assets/minecraft/textures/items/apple.png",
        "assets/minecraft/textures/blocks/crafting_table_top.png",
        "assets/minecraft/textures/blocks/stonebrick_carved.png",
        "assets/minecraft/textures/blocks/diamond_ore.png",
        "assets/minecraft/textures/blocks/planks_oak.png",
        "assets/minecraft/textures/blocks/furnace_front_off.png",
    ]
    mod_rows = []
    for p in mod_want:
        if p in rendered_map and p in v9_names and p not in used_bp:
            mod_rows.append(("Modernity", p, export8.arr(_raw(p)), export8.arr(z_v9.read(p)), rendered_map[p]))
    # Fill to 8 if any path differed
    for p in both_mod:
        if len(mod_rows) >= 8:
            break
        if p not in used_bp and all(r[1] != p for r in mod_rows):
            v9a = export8.arr(z_v9.read(p))
            if v9a.shape == (32, 32, 4) and float(np.abs(v9a.astype(np.float32) - rendered_map[p].astype(np.float32)).mean()) > 4.0:
                mod_rows.append(("Modernity", p, export8.arr(_raw(p)), v9a, rendered_map[p]))
    render_3col_pack_showcase(mod_rows[:8], "Modernity Base Pack: V9-Beta1 Old Pack vs V11.2 New Pack", WORK / "v112_vs_v9beta1_showcase_modernity.png", scale=6)

    gt_rows = []
    gt_kws = ["MACHINE_CASING", "ingot", "gear", "circuit", "sword", "ore", "brick", "wand"]
    for kw in gt_kws:
        cand = next(
            (
                p for p in both_gt
                if kw.lower() in p.lower()
                and p not in used_bp
                and all(r[1] != p for r in gt_rows)
                and export8.arr(z_v9.read(p)).shape == (32, 32, 4)
                and float(np.abs(export8.arr(z_v9.read(p)).astype(np.float32) - rendered_map[p].astype(np.float32)).mean()) > 3.5
            ),
            None,
        )
        if cand is not None:
            gt_rows.append(("GTNH", cand, export8.arr(_raw(cand)), export8.arr(z_v9.read(cand)), rendered_map[cand]))
    render_3col_pack_showcase(gt_rows[:8], "GTNH Mod Pack: V9-Beta1 Old Pack vs V11.2 New Pack", WORK / "v112_vs_v9beta1_showcase_gtnh.png", scale=6)

    audit = {
        "version": "Modernity-GTNH-PixelLift-V11.2-2x",
        "sources": {
            "modernity_url": URL_MODERNITY,
            "gtnh_input_url": URL_GTNH_IN,
            "compared_old_pack_url": URL_V9_BETA1,
        },
        "render_stats": {
            "total_pack_entries": len(origins),
            "total_pack_pngs": len(pngs),
            "v112_rendered_pngs": len(jobs),
            "v112_modernity_pngs": n_mod_jobs,
            "v112_gtnh_pngs": n_gt_jobs,
            "v112_total_16x_frames": len(frames_16),
            "tiles_zip_mb": round(tile_mb, 2),
            "tiles_chunks": n_chunks,
            "skipped_summary": dict(skipped.most_common(10)),
            "elapsed_total_s": round(time.monotonic() - t_all, 1),
        },
        "gt_overlap_audit": gt_comp,
        "packwide_3000_nr_audit": nr_comp,
        "blind_count": len(sheet_rows),
    }
    (WORK / "v112_vs_v9beta1_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Total elapsed {time.monotonic()-t_all:.1f}s | V11.2 rendered {len(jobs)} PNGs ({len(frames_16)} frames, {tile_mb:.1f} MB in {n_chunks} chunks) | Blind items={len(sheet_rows)} (ZERO blind spoilers printed!)", flush=True)


if __name__ == "__main__":
    main()
