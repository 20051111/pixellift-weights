"""P7 clean ablation & 6-column comparison sheet generator (zero target leakage).

Compares on clean P2 validation:
1. Nearest 2x
2. Frozen V8.1
3. P6.3 EMA 768 (reference only — trained on contaminated pool)
4. P7 clean model (strict & fixed adaptive blend)
5. P7 LayeredTemplate (fitted ONLY from P2 train series; safe fallback on unseen val)

Also evaluates deterministic repeating-pattern preservation (e.g. radar/filter) and
generates 6-column visual sheets (16x16 | NN 2x | V8.1 | P6.3 ref | P7 new | Faithful 32x)
saved strictly outside the git repository.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import net8
import p4_data
import p6_train as p6
import p7_clean_data as cd
import p7_metrics as pm
import p7_template as pt
import p7_train_clean as ptc


def _t_to_u8(t: torch.Tensor) -> np.ndarray:
    return p6.premul_to_rgba_u8(t)


def run_ablation(
    pairs_path: pathlib.Path,
    p7_ckpt: pathlib.Path,
    p63_ckpt: pathlib.Path | None,
    out_dir: pathlib.Path,
    route: str = "new-item",
) -> None:
    if out_dir.resolve().is_relative_to(ROOT):
        raise ValueError("Keep generated sheets outside the git repository")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train, val = ptc.load_route_data(pairs_path, route)
    t_rows, t_lo, t_hi = train
    v_rows, v_lo, v_hi = val
    move = route.endswith("-item")

    base = net8.restore(p4_data.record(route), device).eval()
    p7_rec = torch.load(p7_ckpt, weights_only=True, map_location="cpu")["net"]
    p7_net = net8.restore(p7_rec, device).eval()
    p63_net = None
    if p63_ckpt is not None and p63_ckpt.is_file():
        p63_net = net8.restore(torch.load(p63_ckpt, weights_only=True, map_location="cpu")["net"], device).eval()

    # 1. Fit LayeredTemplate library strictly from TRAINING series (zero val/test HR access!)
    tr_lr_map = {r["path"]: _t_to_u8(t_lo[i]) for i, r in enumerate(t_rows)}
    tr_hr_map = {r["path"]: _t_to_u8(t_hi[i]) for i, r in enumerate(t_rows)}
    tr_series = pt.discover_series(tr_lr_map, corr_threshold=0.82, min_size=2)
    templates = []
    for s in tr_series:
        try:
            tpl = pt.LayeredTemplate.fit_from_series(
                [tr_lr_map[m] for m in s["members"]],
                [tr_hr_map[m] for m in s["members"]],
            )
            tpl.metadata = {"anchor": s["anchor"], "mode": s["mode"], "size": s["size"]}
            templates.append(tpl)
        except ValueError:
            continue
    print(f"FITTED {len(templates)} clean train-only LayeredTemplates from {len(tr_series)} LR series", flush=True)

    # 2. Evaluate all models across full multi-dimensional P7 metrics
    records = []
    im_store = []
    tpl_hits = 0
    with torch.inference_mode():
        for i, row in enumerate(v_rows):
            x = v_lo[i : i + 1].to(device)
            y = v_hi[i : i + 1].to(device)
            prior = F.interpolate(x, scale_factor=2, mode="nearest")
            permit = net8.permissions([row["path"]], device)
            lr_u8 = _t_to_u8(v_lo[i])
            nn_u8 = _t_to_u8(prior[0])
            ref_u8 = _t_to_u8(y[0])
            v81_u8 = _t_to_u8(net8.render(base(x, prior), x, prior, permit, move)[0])
            p7_pred = p7_net(x, prior)
            p7_u8 = _t_to_u8(net8.render(p7_pred, x, prior, permit, move)[0])
            p7_fb_u8 = _t_to_u8(ptc.adaptive_blend_render_fixed(p7_pred, x, prior, permit, move, 0.35)[0])
            p63_u8 = _t_to_u8(net8.render(p63_net(x, prior), x, prior, permit, move)[0]) if p63_net else v81_u8

            # Try train-only template transfer with safe fallback to P7 neural output
            tpl_u8, tpl_mode = p7_u8, "fallback:no_match"
            for tpl in templates:
                try:
                    cand, mode, conf = tpl.apply(lr_u8, fallback_fn=None)
                    tpl_u8, tpl_mode = cand, mode
                    tpl_hits += 1
                    break
                except ValueError:
                    continue

            rec = dict(
                path=row["path"],
                l3=row["l3"],
                radar="/biomeradar/" in row["path"],
                heavy="itemHeavyDutyAlloyIngot" in row["path"],
                semi=bool(((v_lo[i, 3] > 0) & (v_lo[i, 3] < 1)).any().item()),
                tpl_mode=tpl_mode,
                nn=pm.evaluate_pair(nn_u8, lr_u8, ref_u8),
                v81=pm.evaluate_pair(v81_u8, lr_u8, ref_u8),
                p63=pm.evaluate_pair(p63_u8, lr_u8, ref_u8),
                p7_strict=pm.evaluate_pair(p7_u8, lr_u8, ref_u8),
                p7_fblend=pm.evaluate_pair(p7_fb_u8, lr_u8, ref_u8),
                p7_tpl=pm.evaluate_pair(tpl_u8, lr_u8, ref_u8),
            )
            records.append(rec)
            im_store.append((lr_u8, nn_u8, v81_u8, p63_u8, tpl_u8, ref_u8))

    def summarize(subset):
        if not subset:
            return {"n": 0}
        out = {"n": len(subset)}
        for k in ("nn", "v81", "p63", "p7_strict", "p7_fblend", "p7_tpl"):
            out[k] = {
                m: round(float(np.mean([r[k][m] for r in subset])), 4)
                for m in ("mae", "edge_mae", "alpha_mae", "alpha_mismatches", "extra_colors", "rgb_mean_err", "tile_seam")
            }
        return out

    summary = {
        "route": route,
        "train_templates": len(templates),
        "val_template_hits": tpl_hits,
        "all": summarize(records),
        "without_radar": summarize([r for r in records if not r["radar"]]),
        "radar": summarize([r for r in records if r["radar"]]),
        "heavy6": summarize([r for r in records if r["heavy"]]),
        "semi": summarize([r for r in records if r["semi"]]),
    }

    # Heavy6 series consistency check
    heavy_ids = [i for i, r in enumerate(records) if r["heavy"]]
    if len(heavy_ids) == 6:
        refs = [im_store[i][5] for i in heavy_ids]
        summary["heavy6_consistency"] = {
            "v81": pm.series_consistency_metrics([im_store[i][2] for i in heavy_ids], refs),
            "p63": pm.series_consistency_metrics([im_store[i][3] for i in heavy_ids], refs),
            "p7_tpl": pm.series_consistency_metrics([im_store[i][4] for i in heavy_ids], refs),
        }

    (out_dir / "p7_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 6-column comparison sheet: 16x16 | NN 2x | V8.1 | P6.3 ref | P7+tpl | Faithful 32x
    pick = heavy_ids[:6] + [i for i, r in enumerate(records) if r["radar"]][:2] + [i for i, r in enumerate(records) if r["semi"]][:2]
    if pick:
        p6.draw_sheet(
            ["/".join(records[i]["path"].split("/")[-2:]) for i in pick],
            ["Orig 16x", "Nearest 2x", "Frozen V8.1", "P6.3 (ref)", "P7 clean+tpl", "Faithful 32x"],
            [[pt.nn2(im_store[i][0]), im_store[i][1], im_store[i][2], im_store[i][3], im_store[i][4], im_store[i][5]] for i in pick],
            [[None, records[i]["nn"]["mae"], records[i]["v81"]["mae"], records[i]["p63"]["mae"], records[i]["p7_tpl"]["mae"], None] for i in pick],
            f"PixelLift V9 P7 Clean Ablation ({route}): 6-Column Compare",
            str(out_dir / f"p7_compare_{route}.png"),
            tile2=False,
        )
    print("P7 ABLATION SUMMARY:", json.dumps(summary["all"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=pathlib.Path, required=True)
    ap.add_argument("--p7-ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--p63-ckpt", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--route", type=str, default="new-item")
    args = ap.parse_args()
    run_ablation(args.pairs, args.p7_ckpt, args.p63_ckpt, args.out, args.route)


if __name__ == "__main__":
    main()
