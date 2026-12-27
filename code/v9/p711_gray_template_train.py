"""P7.11 dedicated GT grayscale / structural template model trainer (`gt5-item` specialist).

Motivation (from P7.9v2 GPU ablation):
  Mixing the +901 recovered `gregtech/materialicons` grayscale templates directly into
  the general `gt5-item` fine-tuning loop caused `gt5-item` to drift past step 64
  (`10.5146 -> 10.6618`) because uniform grayscale templates overwhelmed colored items.

Solution (P7.11 specialist branch):
  Train a dedicated grayscale/template structure checkpoint (`gt5-item-p711-struct.pt`)
  specifically on near-grayscale / `materialicons/` pairs from pixel-verified `train_v2`,
  with lower LR (`1e-5`) and strong pair-consistency (`0.08`). Evaluate separately on:
    - grayscale/metallic-template validation subset
    - colored/organic validation subset
    - full `gt5-item` validation set (94 sprites)
  Never overwrites `V8.1 gt5-item.pt` or `gt5-item-p79v2.pt`!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import net8
import p4_data
import p61_series as p61
import p6_train as p6
import p7_train_clean as ptc
import p79_train_split_v2 as v2

SEED = 41093


def is_near_grayscale(x_premul: torch.Tensor, max_chroma: float = 0.08, min_frac: float = 0.85) -> bool:
    """Check if visible pixels of a premul (4, H, W) tensor are near-grayscale."""
    a = x_premul[3]
    vis = a > 0.05
    if int(vis.sum().item()) < 4:
        return False
    rgb = x_premul[:3] / a.clamp_min(1e-4)
    chroma = rgb.max(dim=0).values - rgb.min(dim=0).values
    return float((chroma[vis] <= max_chroma).float().mean().item()) >= min_frac


def filter_subset(batch_tuple, keep_mask: list[bool]):
    rows, x, y = batch_tuple
    idx = [i for i, k in enumerate(keep_mask) if k]
    if not idx:
        return [], x[:0], y[:0]
    it = torch.tensor(idx, dtype=torch.long)
    return [rows[i] for i in idx], x[it], y[it]


def train_p711(pairs_v2_zip: pathlib.Path, out_dir: pathlib.Path, steps: int = 256, lr: float = 1.0e-5) -> dict:
    assert torch.cuda.is_available(), "CUDA GPU required for P7.11 training!"
    device = torch.device("cuda:0")

    with ZipFile(pairs_v2_zip) as z:
        tr_all = json.loads(z.read("_meta_train_v2.json").decode("utf-8"))
        va_all = json.loads(z.read("_meta_val_v2.json").decode("utf-8"))
        train_full = v2._batches_v2(z, tr_all, "gt5-item")
        val_full = v2._batches_v2(z, va_all, "gt5-item")

    # Select grayscale / materialicons specialist training set
    tr_mask = [
        ("materialicons/" in r["path"]) or is_near_grayscale(train_full[1][i])
        for i, r in enumerate(train_full[0])
    ]
    train_spec = filter_subset(train_full, tr_mask)
    va_gray_mask = [is_near_grayscale(val_full[1][i]) for i in range(len(val_full[0]))]
    va_col_mask = [not m for m in va_gray_mask]
    val_gray = filter_subset(val_full, va_gray_mask)
    val_col = filter_subset(val_full, va_col_mask)

    groups = p61.build_same_shape_pairs(train_spec)
    print(
        f"=== P7.11 STRUCT SPECIALIST | train_spec={len(train_spec[0])}/{len(train_full[0])} "
        f"pair_groups={len(groups)} | val_gray={len(val_gray[0])} val_col={len(val_col[0])} ===",
        flush=True,
    )

    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    teacher = net8.restore(p4_data.record("gt5-item"), device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    net = net8.restore(p4_data.record("gt5-item"), device)
    ema_net = net8.restore(p4_data.record("gt5-item"), device).eval()

    def _eval_split(model):
        out = {}
        for name, ds in [("all", val_full), ("gray", val_gray), ("color", val_col)]:
            if not ds[0]:
                continue
            sc, _ = ptc.evaluate_clean(model, ds, "gt5-item", False, 0.0, device)
            sc_b, _ = ptc.evaluate_clean(model, ds, "gt5-item", False, 0.35, device)
            out[name] = dict(
                n=len(ds[0]),
                fam=round(sc["family_mae"], 4),
                mae=round(sc["mae"], 4),
                edge=round(sc["edge"], 4),
                blend_mae=round(sc_b["mae"], 4),
                extra=round(sc["extra_colors"], 2),
            )
        return out

    base_sc = _eval_split(teacher)
    print("  base V8.1:", json.dumps(base_sc), flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    best_score, best_rec, best_eval, history = None, None, None, []
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        net.train()
        rows, x, y = p6.sample(train_spec, step, False, device)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss_main = p6.p6_loss(pred, x, y, 0.0, step / steps)
        with torch.no_grad():
            t_pred = teacher(x, prior)
        loss_dist = ptc.selective_distill_loss(pred, t_pred, x, y, prior, permit)
        pp = p61.sample_pairs(train_spec, groups, step, device)
        loss_pair = p61.pair_consistency_loss(net, pp[0], pp[1]) if pp is not None else pred[0].new_zeros(())
        loss = loss_main + 0.15 * loss_dist + 0.08 * loss_pair
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        ptc.ema_update(ema_net, net, 0.990)

        if step % 64 == 0 or step == steps:
            ev = _eval_split(ema_net)
            rec = {"step": step, "elapsed": round(time.monotonic() - t0, 1), **ev}
            history.append(rec)
            print(f"  ema@{step:3d}: {json.dumps(ev)}", flush=True)
            key = ev["gray"]["fam"] if "gray" in ev else ev["all"]["fam"]
            if best_score is None or key < best_score:
                best_score = key
                best_rec = ema_net.record()
                best_eval = rec

    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(route="gt5-item-struct", steps=steps, lr=lr, score=best_eval, net=best_rec), out_dir / "gt5-item-p711-struct.pt")
    rep = dict(
        gpu=torch.cuda.get_device_name(0),
        peak_vram_mb=peak_mb,
        train_spec=len(train_spec[0]),
        train_total=len(train_full[0]),
        pair_groups=len(groups),
        baseline=base_sc,
        best=best_eval,
        history=history,
    )
    (out_dir / "summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-v2", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    args = ap.parse_args()
    train_p711(args.pairs_v2, args.out, args.steps, args.lr)


if __name__ == "__main__":
    main()
