"""P6.1: Finer texture loss + same-shape/different-material pair consistency + series visual sheets."""

import json, pathlib, sys, time
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import p4_data
import p6_train as p6
import net8

SEED = 41093
BATCH = 16
PAIR_COUNT = 4  # 4 same-shape pairs (8 imgs) per step for consistency regularization
PAIR_WEIGHT = 0.10


def build_same_shape_pairs(data):
    """Find pairs within the same l3 family that share identical alpha masks but differ in RGB."""
    rows, lo, _ = data
    by_l3 = defaultdict(list)
    for i, r in enumerate(rows):
        by_l3[r["l3"]].append(i)
    groups = []
    for k, ids in by_l3.items():
        if len(ids) < 2:
            continue
        # Sub-group by exact alpha mask signature
        by_alpha = defaultdict(list)
        for i in ids:
            sig = tuple((lo[i, 3] > 0.5).flatten().tolist())
            by_alpha[sig].append(i)
        for gids in by_alpha.values():
            if len(gids) >= 2:
                # Ensure not all identical RGB
                first = lo[gids[0], :3]
                if any((lo[j, :3] - first).abs().max().item() > 0.02 for j in gids[1:]):
                    groups.append(gids)
    return groups


def sample_pairs(data, groups, step, device):
    rows, lo, hi = data
    rng = torch.Generator().manual_seed(SEED + 100000 + step)
    if not groups:
        return None
    g_ids = torch.randint(0, len(groups), (PAIR_COUNT,), generator=rng).tolist()
    idx_a, idx_b = [], []
    for gi in g_ids:
        g = groups[gi]
        perm = torch.randperm(len(g), generator=rng)[:2].tolist()
        idx_a.append(g[perm[0]])
        idx_b.append(g[perm[1]])
    xa = lo[idx_a].to(device)
    xb = lo[idx_b].to(device)
    return xa, xb


def pair_consistency_loss(net, xa, xb, rows_dummy=None):
    """Enforce consistent 2x2 subpixel layout & 3x3 relative sampling pattern across same-shape variants."""
    pa = F.interpolate(xa, scale_factor=2, mode="nearest")
    pb = F.interpolate(xb, scale_factor=2, mode="nearest")
    out_a = net(xa, pa)
    out_b = net(xb, pb)
    la, ja, _, _, _, aa = out_a
    lb, jb, _, _, _, ab = out_b
    # Align 3x3 relative sampling probability distribution where both palettes allow the slot
    both_allowed = aa & ab
    pa_dist = F.softmax(la.masked_fill(~both_allowed, -1e4), dim=1)
    pb_dist = F.softmax(lb.masked_fill(~both_allowed, -1e4), dim=1)
    valid = both_allowed.any(dim=1, keepdim=True).float()
    colour_cons = ((pa_dist - pb_dist).abs() * valid).sum() / (valid.sum() * pa_dist.shape[1]).clamp_min(1.0)
    # Align 2x2 joint layout shape head
    shape_cons = (F.softmax(ja, dim=1) - F.softmax(jb, dim=1)).abs().mean()
    return colour_cons + shape_cons


def run_one(name, route, pairs_path, out_dir, steps, lr, wrap, blend, mirror):
    device = torch.device("cuda:0")
    train, val = p6.load_data(pairs_path, route)
    groups = build_same_shape_pairs(train)
    print(
        f"\n=== P6.1 RUN: {name} (route={route}, train={len(train[0])}, val={len(val[0])}, "
        f"same_shape_groups={len(groups)}, steps={steps}, lr={lr}, wrap={wrap}, blend={blend}) ===",
        flush=True,
    )
    torch.manual_seed(SEED)
    base = net8.restore(p4_data.record(route), device)
    ref, ref_each = p6.evaluate(base, val, route, False, 0.0, device)
    net = net8.restore(p4_data.record(route), device)
    del base

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    best, best_rec, stale, history = None, None, 0, []
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        net.train()
        rows, x, y = p6.sample(train, step, mirror, device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, wrap)
        loss = p6.p6_loss(pred, x, y, blend, step / steps)
        pp = sample_pairs(train, groups, step, device)
        pl_val = 0.0
        if pp is not None:
            pl = pair_consistency_loss(net, pp[0], pp[1])
            pl_val = pl.item()
            loss = loss + PAIR_WEIGHT * pl
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()

        if step == 1:
            print(f"  step=1 loss={loss.item():.4f} pair_cons={pl_val:.4f}", flush=True)
        if step % 64 == 0 or step == steps:
            sc_b, each_b = p6.evaluate(net, val, route, wrap, blend, device)
            sc_s, each_s = p6.evaluate(net, val, route, wrap, 0.0, device)
            sc_b.update(
                step=step,
                strict_fam=sc_s["family_mae"],
                strict_mae=sc_s["mae"],
                pair_cons=round(pl_val, 4),
                elapsed=round(time.monotonic() - t0, 1),
                better=sum(a < b for a, b in zip(each_b, ref_each)),
                worse=sum(a > b for a, b in zip(each_b, ref_each)),
            )
            history.append(sc_b)
            if best is None or sc_b["family_mae"] < best["family_mae"]:
                best = sc_b
                best_rec = net.record()
                stale = 0
            else:
                stale += 1
            print(
                f"  val@{step:3d}: fam={sc_b['family_mae']:.4f} mae={sc_b['mae']:.4f} "
                f"edge={sc_b['edge']:.4f} det={sc_b['detail']:.4f} (strict_fam={sc_s['family_mae']:.4f}) "
                f"pair={pl_val:.4f} +{sc_b['better']}/-{sc_b['worse']} ({sc_b['elapsed']}s)",
                flush=True,
            )
            if stale >= 4:
                print(f"  early stop at step {step}", flush=True)
                break

    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(score=best, net=best_rec), run_dir / "best.pt")
    report = dict(name=name, route=route, baseline=ref, best=best, same_shape_groups=len(groups), history=history)
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return best_rec, report, val


def main():
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    out_dir = pathlib.Path("/content/p61_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)

    rec_item, rep_item, val_item = run_one(
        "new-item_p61", "new-item", pairs_path, out_dir,
        steps=512, lr=3e-5, wrap=False, blend=0.35, mirror=False,
    )
    rec_blk, rep_blk, val_blk = run_one(
        "new-block_p61", "new-block", pairs_path, out_dir,
        steps=512, lr=2e-5, wrap=True, blend=0.25, mirror=True,
    )

    summary = {"new-item_p61": rep_item, "new-block_p61": rep_blk}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # --- Visual Sheet 1: Full Ingot Series (all 7 validation ingots!) ---
    vrows_i, lo_i, hi_i = val_item
    base_i = net8.restore(p4_data.record("new-item"), device)
    p61_i = net8.restore(rec_item, device)
    im_nn = [p6.premul_to_rgba_u8(F.interpolate(x[None], scale_factor=2, mode="nearest")[0]) for x in lo_i]
    im_rf = [p6.premul_to_rgba_u8(y) for y in hi_i]
    mae_nn = [((F.interpolate(x[None], scale_factor=2, mode="nearest")[0] - y).abs().mean() * 255).item() for x, y in zip(lo_i, hi_i)]
    im_base, mae_base = p6.predict_all(base_i, val_item, "new-item", False, 0.0, device)
    im_s, mae_s = p6.predict_all(p61_i, val_item, "new-item", False, 0.0, device)
    im_b, mae_b = p6.predict_all(p61_i, val_item, "new-item", False, 0.35, device)

    ingot_ids = [i for i, r in enumerate(vrows_i) if "ingot" in r["path"].lower()]
    ingot_ids.sort(key=lambda i: vrows_i[i]["path"])
    p6.draw_sheet(
        [vrows_i[i]["path"].split("/")[-1] for i in ingot_ids],
        ["Nearest 2x", "Frozen V8.1", "P6.1 strict", "P6.1 blend", "Faithful 32x"],
        [[im_nn[i], im_base[i], im_s[i], im_b[i], im_rf[i]] for i in ingot_ids],
        [[mae_nn[i], mae_base[i], mae_s[i], mae_b[i], None] for i in ingot_ids],
        "PixelLift V9 P6.1: All Validation Ingots (HeavyDutyAlloy T4-T9 + Alloy)",
        "/content/p61_compare_ingots.png",
        tile2=False,
    )

    # --- Visual Sheet 2: Same-Shape Different-Material Series (Axe Heads + Battlesign Handles) ---
    axe_ids = [i for i, r in enumerate(vrows_i) if "_axe_head.png" in r["path"].lower()]
    axe_ids.sort(key=lambda i: vrows_i[i]["path"])
    pick_series = axe_ids[:6]
    # Add 2 battlesign handles if present
    bs_ids = [i for i, r in enumerate(vrows_i) if "_battlesign_handle.png" in r["path"].lower()]
    bs_ids.sort(key=lambda i: vrows_i[i]["path"])
    pick_series += bs_ids[:2]
    p6.draw_sheet(
        [vrows_i[i]["path"].split("/")[-1] for i in pick_series],
        ["Nearest 2x", "Frozen V8.1", "P6.1 strict", "P6.1 blend", "Faithful 32x"],
        [[im_nn[i], im_base[i], im_s[i], im_b[i], im_rf[i]] for i in pick_series],
        [[mae_nn[i], mae_base[i], mae_s[i], mae_b[i], None] for i in pick_series],
        "PixelLift V9 P6.1: Same-Shape Different-Material Series (Tinkers Tools)",
        "/content/p61_compare_series.png",
        tile2=False,
    )

    print("P6.1 ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
