"""P6.3: Quality-first polish training with EMA, V8.1 anchor distillation, crisp-edge upsampling, and 4-panel evaluation."""

import copy, json, pathlib, sys, time
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import p4_data
import p6_train as p6
import p61_series as p61
import p62_bronze as p62
import net8

SEED = 41093
STEPS = 1024
LR = 2e-5
EMA_DECAY = 0.992
DISTILL_W = 0.12  # Keeps V8.1's near-perfect accuracy on standard ingots & already-clean sprites


def internal_edge_score(x):
    """Compute crisp internal-edge density on a 16x16 premultiplied tensor."""
    vis = (x[3] > 0.99).float()
    eroded = -F.max_pool2d(-vis[None, None], 3, stride=1, padding=1)[0, 0]
    if eroded.sum() < 24:
        return 0.0, 0
    dx = (x[:3, :, 1:] - x[:3, :, :-1]).abs().mean(0)
    dy = (x[:3, 1:, :] - x[:3, :-1, :]).abs().mean(0)
    ex = eroded[:, 1:] * eroded[:, :-1]
    ey = eroded[1:, :] * eroded[:-1, :]
    sharp = (((dx > 0.14).float() * ex).sum() + ((dy > 0.14).float() * ey).sum()) / (ex.sum() + ey.sum()).clamp_min(1.0)
    q = (x[:3, x[3] > 0.5].T * 255 + 0.5).clamp(0, 255).to(torch.int64)
    n_col = len(set(((q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]).tolist()))
    return sharp.item(), n_col


@torch.no_grad()
def ema_update(ema_net, net, decay):
    for ep, p in zip(ema_net.parameters(), net.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def distill_loss(pred, teacher_pred, x, y, prior, permit):
    """Selective teacher distillation: protect pixels where frozen V8.1 is already very close to HR target."""
    logits, joint, _, _, pal, allowed = pred
    t_logits, t_joint, _, _, _, t_allowed = teacher_pred
    # Render teacher output error per pixel to know where teacher is already great
    t_out = net8.render(teacher_pred, x, prior, permit, True)
    t_err = (t_out - y).abs().mean(dim=1, keepdim=True)  # (B, 1, 32, 32)
    # Weight strongly where teacher error < 6/255 (~0.024)
    protect = torch.exp(-(t_err / 0.035) ** 2).detach()
    # KL on allowed palette logits
    both = allowed & t_allowed
    lp = F.log_softmax(logits.masked_fill(~both, -1e4), dim=1)
    tp = F.softmax(t_logits.masked_fill(~both, -1e4), dim=1)
    valid = both.any(dim=1, keepdim=True).float()
    kl_col = ((tp * (torch.log(tp.clamp_min(1e-6)) - lp)).sum(dim=1, keepdim=True) * valid * protect).sum() / (valid * protect).sum().clamp_min(1.0)
    # KL on 2x2 joint layout head (downsampled protect mask)
    prot16 = F.avg_pool2d(protect, 2)
    jl = F.log_softmax(joint, dim=1)
    jt = F.softmax(t_joint, dim=1)
    kl_sh = ((jt * (torch.log(jt.clamp_min(1e-6)) - jl)).sum(dim=1, keepdim=True) * prot16).sum() / prot16.sum().clamp_min(1.0)
    return kl_col + 0.5 * kl_sh


def adaptive_blend_render(pred, x, prior, permit, move, max_blend=0.35):
    """Apply soft RGB blending only on smooth/low-contrast transitions, keep crisp edges strict."""
    hard = net8.render(pred, x, prior, permit, move)
    if max_blend <= 0:
        return hard
    logits, _, _, _, pal, _ = pred
    probs = logits.softmax(1)[:, None]
    soft_rgb = (probs * pal[:, :3]).sum(2).clamp(0, 1)
    a = hard[:, 3:]
    # Measure local gradient on LR upscaled: keep hard edges strict, soften gentle gradients
    p_rgb = prior[:, :3]
    gx = F.pad((p_rgb[:, :, :, 1:] - p_rgb[:, :, :, :-1]).abs().mean(1, keepdim=True), (0, 1, 0, 0))
    gy = F.pad((p_rgb[:, :, 1:, :] - p_rgb[:, :, :-1, :]).abs().mean(1, keepdim=True), (0, 0, 0, 1))
    grad = torch.maximum(gx, gy)
    # Strong edge (grad > 0.16) -> 0 blend (razor sharp); gentle shading -> max_blend (silky smooth)
    w = ((0.18 - grad) / 0.14).clamp(0.0, 1.0) * max_blend
    mixed_rgb = (1.0 - w) * hard[:, :3] + w * (soft_rgb * a)
    out = torch.cat([mixed_rgb, a], dim=1)
    return torch.where(a > 0.001, out, torch.zeros_like(out))


@torch.no_grad()
def eval_panel(net, items, base_net, device, blend_mode="strict"):
    net.eval()
    mv, mn, mc = [], [], []
    im_n, im_v, im_c, im_y = [], [], [], []
    for path, x1, y1 in items:
        x = x1[None].to(device)
        y = y1[None].to(device)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([path], device)
        move = "/item" in path.lower()
        rv = net8.render(base_net(x, prior), x, prior, permit, move)
        pred = net(x, prior)
        if blend_mode == "strict":
            rc = net8.render(pred, x, prior, permit, move)
        elif blend_mode == "adaptive":
            rc = adaptive_blend_render(pred, x, prior, permit, move, 0.35)
        else:
            rc = p6.render_p6(pred, x, prior, permit, move, 0.35)
        mn.append(((prior - y).abs().mean() * 255).item())
        mv.append(((rv - y).abs().mean() * 255).item())
        mc.append(((rc - y).abs().mean() * 255).item())
        im_n.append(p6.premul_to_rgba_u8(prior[0]))
        im_v.append(p6.premul_to_rgba_u8(rv[0]))
        im_c.append(p6.premul_to_rgba_u8(rc[0]))
        im_y.append(p6.premul_to_rgba_u8(y[0]))
    avg = lambda a: sum(a) / max(len(a), 1)
    return dict(
        n=len(items), nearest=avg(mn), v81=avg(mv), cand=avg(mc),
        better=sum(a < b for a, b in zip(mc, mv)),
        worse=sum(a > b for a, b in zip(mc, mv)),
        mn=mn, mv=mv, mc=mc, im_n=im_n, im_v=im_v, im_c=im_c, im_y=im_y,
    )


def main():
    src_dir = pathlib.Path("/content/p5_src")
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    out_dir = pathlib.Path("/content/p63_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)

    ms = p4_data.manifests()
    _, extra_train, bronze_cands, clean_stats = p62.clean_material_csv(
        ROOT / "reports/v9/material_series.csv",
        src_dir,
        out_dir / "material_series_clean.csv",
        ms["train"],
        ms["validation"],
    )
    train_base, val = p6.load_data(pairs_path, "new-item")
    tr_rows, tr_lo, tr_hi = list(train_base[0]), train_base[1], train_base[2]
    if extra_train:
        ex_rows = [e[0] for e in extra_train]
        ex_lo = torch.stack([e[1] for e in extra_train])
        ex_hi = torch.stack([e[2] for e in extra_train])
        w_base = sum(float(r["weight"]) for r in tr_rows)
        per_ex = (0.30 * w_base) / max(len(ex_rows), 1)
        for r in ex_rows:
            r["weight"] = per_ex
        tr_rows = tr_rows + ex_rows
        tr_lo = torch.cat([tr_lo, ex_lo], dim=0)
        tr_hi = torch.cat([tr_hi, ex_hi], dim=0)

    # Upsample clean internal-edge sprites by 1.8x to sharpen inner contours & grids
    crisp_cnt = 0
    for i, r in enumerate(tr_rows):
        sf, nc = internal_edge_score(tr_lo[i])
        if 4 <= nc <= 14 and 0.12 <= sf <= 0.65:
            r["weight"] = float(r["weight"]) * 1.8
            crisp_cnt += 1
    train_merged = (tr_rows, tr_lo, tr_hi)
    groups = p61.build_same_shape_pairs(train_merged)
    print(f"MERGED train={len(tr_rows)} (extra={len(extra_train)}, crisp_upsampled={crisp_cnt}), same_shape_groups={len(groups)}", flush=True)

    # Collect evaluation panels
    # 1. All unique static 16->32 ingots (118)
    sources = {
        "A": (ZipFile(src_dir / "26.4.jar"), ZipFile(src_dir / "Faithful.32x.-.26.4.zip")),
        "B": (ZipFile(src_dir / "mods.zip"), ZipFile(src_dir / "GTNH-Faithful-x32.v2.2.1.zip")),
    }
    seen_sha, all_ingots = set(), []
    try:
        for g, (zl, zh) in sources.items():
            for path in sorted(set(zl.namelist()) & set(zh.namelist())):
                low = path.lower()
                if not low.endswith(".png") or "ingot" not in low or "/item" not in low:
                    continue
                if any(w in low for w in ("overlay", "mold", "cast", "frame", "gui")):
                    continue
                la, hl, e1 = p62.load_png_rgba(zl, path, 16)
                ha, hh, e2 = p62.load_png_rgba(zh, path, 32)
                if e1 or e2 or (hl, hh) in seen_sha:
                    continue
                seen_sha.add((hl, hh))
                all_ingots.append((path, p62.rgba_to_premul(la), p62.rgba_to_premul(ha)))
    finally:
        for zl, zh in sources.values():
            zl.close()
            zh.close()

    # 2. Clean inner edges (16 diverse validation sprites)
    vrows, lo_v, hi_v = val
    edge_cands = []
    for i, r in enumerate(vrows):
        if "ingot" in r["path"].lower() or "biomeradar" in r["path"].lower():
            continue
        sf, nc = internal_edge_score(lo_v[i])
        if 4 <= nc <= 14 and 0.12 <= sf <= 0.65:
            edge_cands.append((sf, nc, i))
    edge_cands.sort(key=lambda t: (-t[0], t[1]))
    picked_edge, seen_dir = [], {}
    for sf, nc, idx in edge_cands:
        key = "/".join(vrows[idx]["path"].split("/")[:-1])
        if seen_dir.get(key, 0) >= 2:
            continue
        seen_dir[key] = seen_dir.get(key, 0) + 1
        picked_edge.append((vrows[idx]["path"], lo_v[idx], hi_v[idx]))
        if len(picked_edge) >= 16:
            break

    # 3. Bronze 12
    bronze_items = [b for b in bronze_cands if "/item" in b[1].lower()]
    bronze_blocks = [b for b in bronze_cands if "/block" in b[1].lower()]
    def bprio(b):
        p = b[1].lower()
        for idx, kw in enumerate(["ingot", "plate", "gear", "dust", "nugget", "stick", "rod", "sword", "pickaxe", "axe", "chest", "casing", "frame"]):
            if kw in p:
                return (idx, len(p), p)
        return (99, len(p), p)
    bronze_items.sort(key=bprio)
    bronze_blocks.sort(key=bprio)
    bronze12 = [(b[1], b[2], b[3]) for b in (bronze_items[:10] + bronze_blocks[:2])]

    # Train P6.3 with EMA + V8.1 selective anchor distillation
    torch.manual_seed(SEED)
    teacher = net8.restore(p4_data.record("new-item"), device).eval()
    net = net8.restore(p4_data.record("new-item"), device)
    ema_net = net8.restore(p4_data.record("new-item"), device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    ref, ref_each = p6.evaluate(teacher, val, "new-item", False, 0.0, device)
    print(f"BASELINE V8.1 val: fam={ref['family_mae']:.4f} mae={ref['mae']:.4f} edge={ref['edge']:.4f} det={ref['detail']:.4f}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR * 0.05)

    best_score, best_rec, best_info, history = None, None, None, []
    t0 = time.monotonic()
    for step in range(1, STEPS + 1):
        net.train()
        rows, x, y = p6.sample(train_merged, step, False, device)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss_main = p6.p6_loss(pred, x, y, 0.0, step / STEPS)
        with torch.no_grad():
            t_pred = teacher(x, prior)
        loss_dist = distill_loss(pred, t_pred, x, y, prior, permit)
        pp = p61.sample_pairs(train_merged, groups, step, device)
        loss_pair = p61.pair_consistency_loss(net, pp[0], pp[1]) if pp is not None else pred[0].new_zeros(())
        loss = loss_main + DISTILL_W * loss_dist + 0.08 * loss_pair
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        ema_update(ema_net, net, EMA_DECAY)

        if step == 1:
            print(f"  step=1 main={loss_main.item():.4f} dist={loss_dist.item():.4f} pair={loss_pair.item():.4f}", flush=True)
        if step % 128 == 0 or step == STEPS:
            sc_s, each_s = p6.evaluate(ema_net, val, "new-item", False, 0.0, device)
            ing_s = eval_panel(ema_net, all_ingots, teacher, device, "strict")
            edg_s = eval_panel(ema_net, picked_edge, teacher, device, "strict")
            brz_s = eval_panel(ema_net, bronze12, teacher, device, "strict")
            # Composite score: want lower val fam + ingots not regressed + crisp inner edges improved
            comp = sc_s["family_mae"] + 0.35 * ing_s["cand"] + 0.25 * edg_s["cand"]
            entry = dict(
                step=step, elapsed=round(time.monotonic() - t0, 1),
                val_fam=round(sc_s["family_mae"], 4), val_mae=round(sc_s["mae"], 4),
                val_edge=round(sc_s["edge"], 4), val_det=round(sc_s["detail"], 4),
                better=sum(a < b for a, b in zip(each_s, ref_each)),
                worse=sum(a > b for a, b in zip(each_s, ref_each)),
                ingot_mae=round(ing_s["cand"], 4), ingot_bw=f"{ing_s['better']}/{ing_s['worse']}",
                edge_mae=round(edg_s["cand"], 4), bronze_mae=round(brz_s["cand"], 4),
                comp=round(comp, 4),
            )
            history.append(entry)
            print(
                f"  ema@{step:4d}: fam={entry['val_fam']:.4f} mae={entry['val_mae']:.4f} (+{entry['better']}/-{entry['worse']}) | "
                f"ing118={entry['ingot_mae']:.3f}({entry['ingot_bw']}) vs {ing_s['v81']:.3f} | "
                f"edges={entry['edge_mae']:.2f} vs {edg_s['v81']:.2f} | bronze={entry['bronze_mae']:.2f} vs {brz_s['v81']:.2f} | "
                f"comp={entry['comp']:.4f} ({entry['elapsed']}s)",
                flush=True,
            )
            if best_score is None or comp < best_score:
                best_score = comp
                best_rec = ema_net.record()
                best_info = entry

    torch.save(dict(score=best_info, net=best_rec), out_dir / "p63_best.pt")
    best_net = net8.restore(best_rec, device).eval()

    # Final 4-panel visual comparisons: Nearest | Frozen V8.1 | P6.3 strict | P6.3 adaptive | Faithful 32x
    def save_panel_sheet(items, title, fname, sort_mode=None):
        ps = eval_panel(best_net, items, teacher, device, "strict")
        pa = eval_panel(best_net, items, teacher, device, "adaptive")
        idxs = list(range(len(items)))
        if sort_mode == "worst_delta":
            idxs.sort(key=lambda i: ps["mc"][i] - ps["mv"][i], reverse=True)
            idxs = idxs[:16]
        elif sort_mode == "alloy_first":
            idxs.sort(key=lambda i: (0 if "heavydutyalloyingot" in items[i][0].lower() else 1, ps["mc"][i] - ps["mv"][i]))
            idxs = idxs[:16]
        p6.draw_sheet(
            ["/".join(items[i][0].split("/")[-2:]) for i in idxs],
            ["Nearest 2x", "Frozen V8.1", "P6.3 strict", "P6.3 adapt", "Faithful 32x"],
            [[ps["im_n"][i], ps["im_v"][i], ps["im_c"][i], pa["im_c"][i], ps["im_y"][i]] for i in idxs],
            [[ps["mn"][i], ps["mv"][i], ps["mc"][i], pa["mc"][i], None] for i in idxs],
            title,
            fname,
            tile2=False,
        )
        return dict(
            n=ps["n"], nearest=round(ps["nearest"], 4), v81=round(ps["v81"], 4),
            strict=round(ps["cand"], 4), adapt=round(pa["cand"], 4),
            strict_bw=f"{ps['better']}/{ps['worse']}", adapt_bw=f"{pa['better']}/{pa['worse']}",
        )

    s_ing = save_panel_sheet(all_ingots, "P6.3 Ingots (HeavyDutyAlloy T4-T9 + top improved)", "/content/p63_ingots.png", "alloy_first")
    s_edg = save_panel_sheet(picked_edge, "P6.3 Clean Internal Edges (16 diverse sprites)", "/content/p63_edges.png")
    s_brz = save_panel_sheet(bronze12, "P6.3 Bronze Series (12 textures)", "/content/p63_bronze.png")
    # Also fixed smooth/hard items from P6
    want = ["fruit_potashapple", "elementiumBoots", "itemHeavyDutyAlloyIngotT6", "biomeradar/6.png", "biomeradar/23.png", "itemAdsorptionFilterDirty", "brain.png", "peanutbutterItem"]
    fixed_items = []
    for kw in want:
        for i, r in enumerate(vrows):
            if kw in r["path"]:
                fixed_items.append((r["path"], lo_v[i], hi_v[i]))
                break
    s_fix = save_panel_sheet(fixed_items, "P6.3 Fixed Benchmark Items (smooth / metal / hard edges)", "/content/p63_fixed.png")

    summary = dict(
        best_step=best_info["step"],
        best_info=best_info,
        baseline_val=dict(fam=round(ref["family_mae"], 4), mae=round(ref["mae"], 4), edge=round(ref["edge"], 4), detail=round(ref["detail"], 4)),
        panels=dict(ingots_118=s_ing, clean_edges_16=s_edg, bronze_12=s_brz, fixed_8=s_fix),
        history=history,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("P6.3 SUMMARY:", json.dumps(summary["panels"]), flush=True)
    print("P6.3 ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
