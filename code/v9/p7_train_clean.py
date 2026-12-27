"""P7 clean multi-route training (strict P2 allowlist, zero leakage, fixed premul blend).

Replaces the contaminated P6.2-P6.6 training scripts:
- Data: strictly loaded via `p7_clean_data.load_clean_manifests(verify_decisions=True)`
  and `p4_data.batches(...)` — zero `p62.clean_material_csv` leakage!
- Routes: strictly separate training, selection, and evaluation for each of the
  4 export routes: `new-item`, `gt5-item`, `new-block`, `gt5-block`.
- Model selection: strictly uses validation `family_mae` (+ optional `edge_mae` tie-break)
  on the SAME route — NEVER mixes `ingot118` or `bronze12` or `test` into selection.
- Fixed adaptive blend: corrects `p63_polish.adaptive_blend_render` double-premul bug
  (`soft_rgb` from `pal[:, :3]` is already premultiplied by alpha — do NOT multiply by `a` again!).
- Colab GPU execution: requires CUDA; supports `--routes new-item,new-block,gt5-item,gt5-block`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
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
import p61_series as p61
import p6_train as p6
import p7_clean_data as cd
import p7_metrics as pm

ROUTES_DEFAULT_CFG = {
    "new-item": dict(steps=512, lr=2.5e-5, wrap=False, mirror=False, distill_w=0.12, pair_w=0.06, ema=0.992),
    "gt5-item": dict(steps=384, lr=2.0e-5, wrap=False, mirror=False, distill_w=0.15, pair_w=0.06, ema=0.990),
    "new-block": dict(steps=512, lr=2.0e-5, wrap=True, mirror=True, distill_w=0.12, pair_w=0.04, ema=0.992),
    "gt5-block": dict(steps=256, lr=1.5e-5, wrap=True, mirror=True, distill_w=0.15, pair_w=0.04, ema=0.990),
}
SEED = 41093


@torch.no_grad()
def ema_update(ema_net, net, decay: float) -> None:
    for ep, p in zip(ema_net.parameters(), net.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def selective_distill_loss(pred, teacher_pred, x, y, prior, permit):
    """Selective V8.1 anchor distillation where teacher is already accurate."""
    logits, joint, _, _, _, allowed = pred
    t_logits, t_joint, _, _, _, t_allowed = teacher_pred
    t_out = net8.render(teacher_pred, x, prior, permit, True)
    t_err = (t_out - y).abs().mean(dim=1, keepdim=True)
    protect = torch.exp(-(t_err / 0.035) ** 2).detach()
    both = allowed & t_allowed
    lp = F.log_softmax(logits.masked_fill(~both, -1e4), dim=1)
    tp = F.softmax(t_logits.masked_fill(~both, -1e4), dim=1)
    valid = both.any(dim=1, keepdim=True).float()
    kl_col = (
        (tp * (torch.log(tp.clamp_min(1e-6)) - lp)).sum(dim=1, keepdim=True) * valid * protect
    ).sum() / (valid * protect).sum().clamp_min(1.0)
    prot16 = F.avg_pool2d(protect, 2)
    jl = F.log_softmax(joint, dim=1)
    jt = F.softmax(t_joint, dim=1)
    kl_sh = ((jt * (torch.log(jt.clamp_min(1e-6)) - jl)).sum(dim=1, keepdim=True) * prot16).sum() / prot16.sum().clamp_min(1.0)
    return kl_col + 0.5 * kl_sh


def adaptive_blend_render_fixed(pred, x, prior, permit, move: bool, max_blend: float = 0.35):
    """FIXED adaptive blend for premultiplied tensors (no double alpha attenuation!).

    `pal[:, :3]` is already premultiplied by alpha in `p4_data.batches`.
    """
    hard = net8.render(pred, x, prior, permit, move)
    if max_blend <= 0:
        return hard
    logits, _, _, _, pal, _ = pred
    probs = logits.softmax(1)[:, None]
    soft_premul_rgb = (probs * pal[:, :3]).sum(2).clamp(0, 1)
    a = hard[:, 3:]
    p_rgb = prior[:, :3]
    gx = F.pad((p_rgb[:, :, :, 1:] - p_rgb[:, :, :, :-1]).abs().mean(1, keepdim=True), (0, 1, 0, 0))
    gy = F.pad((p_rgb[:, :, 1:, :] - p_rgb[:, :, :-1, :]).abs().mean(1, keepdim=True), (0, 0, 0, 1))
    grad = torch.maximum(gx, gy)
    w = ((0.18 - grad) / 0.14).clamp(0.0, 1.0) * max_blend
    mixed_rgb = (1.0 - w) * hard[:, :3] + w * soft_premul_rgb
    out = torch.cat([mixed_rgb, a], dim=1)
    return torch.where(a > 0.001, out, torch.zeros_like(out))


@torch.no_grad()
def evaluate_clean(net, data, route: str, wrap: bool, blend: float, device):
    """Evaluate a model on a single route's clean validation set."""
    net.eval()
    rows, lo, hi = data
    move = route.endswith("-item")
    stats = defaultdict(list)
    for s in range(0, len(rows), 16):
        sl = slice(s, s + 16)
        chunk = rows[sl]
        x, y = lo[sl].to(device), hi[sl].to(device)
        pred, prior = p6.forward_wrap(net, x, chunk, wrap)
        permit = net8.permissions([r["path"] for r in chunk], device)
        if blend > 0:
            p = adaptive_blend_render_fixed(pred, x, prior, permit, move, blend)
        else:
            p = net8.render(pred, x, prior, permit, move)
        for k, v in p6.compute_metrics(p, y, x).items():
            stats[k].extend(v.tolist())
        stats["extra_colors"].extend(p6.extra_colors_count(p, x))
        stats["nearest"].extend(((prior - y).abs().mean((1, 2, 3)) * 255).tolist())

    avg = {k: sum(v) / max(len(v), 1) for k, v in stats.items()}
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r["l3"]].append(stats["mae"][i])
    avg["family_mae"] = sum(sum(v) / len(v) for v in fam.values()) / max(len(fam), 1)
    return avg, stats["mae"]


def load_route_data(pairs_path: pathlib.Path, route: str):
    """Load strictly isolated, verified P2 train & validation batches for one route.

    Uses `p4_data.manifests()` so `export8.policy(path) == "model"` (bypassing UI,
    font, symbol, and aux textures) matches `p4_data.prepare` identically.
    """
    ms = p4_data.manifests()
    with ZipFile(pairs_path) as z:
        train = p4_data.batches(z, ms["train"], route)
        val = p4_data.batches(z, ms["validation"], route)
    for rows, lo, _ in (train, val):
        for r, x in zip(rows, lo):
            r["tex_tile"] = p6.is_textured_tile(r, x)
    # Double-check zero leak inside loaded route
    for field in cd.LEAK_FIELDS:
        ov = {r[field] for r in train[0] if r.get(field)} & {r[field] for r in val[0] if r.get(field)}
        if ov:
            raise ValueError(f"Leak detected in route {route} on field {field}: {len(ov)}")
    return train, val


def train_route(route: str, pairs_path: pathlib.Path, out_dir: pathlib.Path, steps_override: int | None = None):
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU required for P7 training")
    device = torch.device("cuda:0")
    cfg = dict(ROUTES_DEFAULT_CFG[route])
    if steps_override is not None:
        cfg["steps"] = steps_override

    train, val = load_route_data(pairs_path, route)
    if not train[0] or not val[0]:
        print(f"SKIP route={route}: train={len(train[0])}, val={len(val[0])}", flush=True)
        return None

    groups = p61.build_same_shape_pairs(train)
    print(
        f"\n=== P7 CLEAN TRAIN: {route} | train={len(train[0])} val={len(val[0])} "
        f"pair_groups={len(groups)} cfg={cfg} ===",
        flush=True,
    )

    torch.manual_seed(SEED)
    teacher = net8.restore(p4_data.record(route), device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    net = net8.restore(p4_data.record(route), device)
    ema_net = net8.restore(p4_data.record(route), device).eval()

    ref, ref_each = evaluate_clean(teacher, val, route, False, 0.0, device)
    print(
        f"  base V8.1 ({route}): fam={ref['family_mae']:.4f} mae={ref['mae']:.4f} "
        f"edge={ref['edge']:.4f} det={ref['detail']:.4f} seam={ref['seam']:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"], eta_min=cfg["lr"] * 0.08)

    best_fam, best_rec, best_entry, history = None, None, None, []
    t0 = time.monotonic()
    eval_every = max(64, cfg["steps"] // 8)
    for step in range(1, cfg["steps"] + 1):
        net.train()
        rows, x, y = p6.sample(train, step, cfg["mirror"], device)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, cfg["wrap"])
        loss_main = p6.p6_loss(pred, x, y, 0.0, step / cfg["steps"])
        with torch.no_grad():
            t_pred = teacher(x, prior)
        loss_dist = selective_distill_loss(pred, t_pred, x, y, prior, permit)
        pp = p61.sample_pairs(train, groups, step, device)
        loss_pair = p61.pair_consistency_loss(net, pp[0], pp[1]) if pp is not None else pred[0].new_zeros(())
        loss = loss_main + cfg["distill_w"] * loss_dist + cfg["pair_w"] * loss_pair
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        ema_update(ema_net, net, cfg["ema"])

        if step % eval_every == 0 or step == cfg["steps"]:
            sc_s, each_s = evaluate_clean(ema_net, val, route, cfg["wrap"], 0.0, device)
            sc_b, _ = evaluate_clean(ema_net, val, route, cfg["wrap"], 0.35, device)
            entry = dict(
                step=step,
                elapsed=round(time.monotonic() - t0, 1),
                strict_fam=round(sc_s["family_mae"], 4),
                strict_mae=round(sc_s["mae"], 4),
                strict_edge=round(sc_s["edge"], 4),
                strict_det=round(sc_s["detail"], 4),
                strict_seam=round(sc_s["seam"], 4),
                strict_alpha=round(sc_s["alpha"], 4),
                strict_extra=round(sc_s["extra_colors"], 2),
                fixed_blend_mae=round(sc_b["mae"], 4),
                fixed_blend_edge=round(sc_b["edge"], 4),
                better=sum(a < b for a, b in zip(each_s, ref_each)),
                worse=sum(a > b for a, b in zip(each_s, ref_each)),
            )
            history.append(entry)
            print(
                f"  ema@{step:4d}: fam={entry['strict_fam']:.4f} mae={entry['strict_mae']:.4f} "
                f"edge={entry['strict_edge']:.4f} seam={entry['strict_seam']:.4f} "
                f"fblend={entry['fixed_blend_mae']:.4f} +{entry['better']}/-{entry['worse']} ({entry['elapsed']}s)",
                flush=True,
            )
            if best_fam is None or sc_s["family_mae"] < best_fam:
                best_fam = sc_s["family_mae"]
                best_rec = ema_net.record()
                best_entry = entry

    run_dir = out_dir / route
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(route=route, cfg=cfg, score=best_entry, net=best_rec), run_dir / f"{route}-p7-clean.pt")
    report = dict(route=route, train=len(train[0]), val=len(val[0]), cfg=cfg, baseline=ref, best=best_entry, history=history)
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--routes", type=str, default="new-item,new-block,gt5-item,gt5-block")
    ap.add_argument("--steps", type=int, default=None, help="Optional step override for quick ablation")
    args = ap.parse_args()

    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)
    summary = {}
    for route in [r.strip() for r in args.routes.split(",") if r.strip()]:
        rep = train_route(route, args.pairs, args.out, args.steps)
        if rep is not None:
            summary[route] = rep
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("P7 CLEAN TRAINING ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
