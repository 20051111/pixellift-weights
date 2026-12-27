"""P6.4: Targeted ingot interior texture polish starting from P6.3 EMA@768 checkpoint."""

import json, pathlib, sys, time
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import p4_data
import p6_train as p6
import p61_series as p61
import p62_bronze as p62
import p63_polish as p63
import net8

SEED = 41093
STEPS = 512
LR = 1.5e-5
EMA_DECAY = 0.990
DISTILL_W = 0.18
BAND_W = 0.14


def interior_flat_run_score(x):
    """Identify sprites with clean metallic plates, stripes, bands, or repeating interior patterns."""
    vis = (x[3] > 0.99).float()
    eroded = -F.max_pool2d(-vis[None, None], 3, stride=1, padding=1)[0, 0]
    if eroded.sum() < 28:
        return 0.0
    rgb = x[:3]
    # Horizontal & vertical 2-step similarity inside opaque interior (bands/plates/stripes)
    dh1 = (rgb[:, :, 1:] - rgb[:, :, :-1]).abs().mean(0)
    dv1 = (rgb[:, 1:, :] - rgb[:, :-1, :]).abs().mean(0)
    eh = eroded[:, 1:] * eroded[:, :-1]
    ev = eroded[1:, :] * eroded[:-1, :]
    flat_h = ((dh1 < 0.04).float() * eh).sum() / eh.sum().clamp_min(1.0)
    flat_v = ((dv1 < 0.04).float() * ev).sum() / ev.sum().clamp_min(1.0)
    # Also require some interior contrast (actual seam/band rather than blank square)
    contrast = (((dh1 > 0.10).float() * eh).sum() + ((dv1 > 0.10).float() * ev).sum()) / (eh.sum() + ev.sum()).clamp_min(1.0)
    has_band = (contrast.item() > 0.06) and (max(flat_h.item(), flat_v.item()) > 0.30)
    return float(contrast.item() * max(flat_h.item(), flat_v.item())) if has_band else 0.0


def interior_banding_loss(pred, x, y, prior, permit):
    """Smooth jitter inside flat metal faces & straighten horizontal/vertical/diagonal bands matching HR ref."""
    logits, _, _, _, pal, _ = pred
    probs = logits.softmax(1)[:, None]
    rgb = (probs * pal[:, :3]).sum(2)
    a = y[:, 3:]
    # Reference interior visibility mask (eroded opaque)
    vis = (a > 0.99).float()
    eroded = -F.max_pool2d(-vis, 3, stride=1, padding=1)
    y_rgb = y[:, :3]

    losses = []
    # 1. Flat-direction smoothness: where HR target is flat over 1px AND 2px span, penalize prediction bumps
    for d in (2, 3):
        d1_y = y_rgb.diff(dim=d).abs().amax(dim=1, keepdim=True)
        m1 = (d1_y < 2.0 / 255.0).float() * eroded.narrow(d, 0, 31) * eroded.narrow(d, 1, 31)
        d1_p = rgb.diff(dim=d).abs().mean(dim=1, keepdim=True)
        losses.append((d1_p * m1).sum() / m1.sum().clamp_min(1.0))

        # 2-pixel second difference (laplacian flatness along stripes/plates)
        if d == 3:
            lap_y = (y_rgb[:, :, :, :-2] + y_rgb[:, :, :, 2:] - 2 * y_rgb[:, :, :, 1:-1]).abs().amax(dim=1, keepdim=True)
            lap_p = (rgb[:, :, :, :-2] + rgb[:, :, :, 2:] - 2 * rgb[:, :, :, 1:-1]).abs().mean(dim=1, keepdim=True)
            m2 = (lap_y < 3.0 / 255.0).float() * eroded[:, :, :, 1:-1]
        else:
            lap_y = (y_rgb[:, :, :-2, :] + y_rgb[:, :, 2:, :] - 2 * y_rgb[:, :, 1:-1, :]).abs().amax(dim=1, keepdim=True)
            lap_p = (rgb[:, :, :-2, :] + rgb[:, :, 2:, :] - 2 * rgb[:, :, 1:-1, :]).abs().mean(dim=1, keepdim=True)
            m2 = (lap_y < 3.0 / 255.0).float() * eroded[:, :, 1:-1, :]
        losses.append(0.75 * (lap_p * m2).sum() / m2.sum().clamp_min(1.0))

    # 2. Diagonal stripe consistency (matches isometric ingot top/side beveled edges!)
    for (dy1, dy2, dx1, dx2) in ((0, -1, 0, -1), (0, -1, 1, None)):
        sl_y1 = y_rgb[:, :, :31, :31] if dx2 is not None else y_rgb[:, :, :31, 1:]
        sl_y2 = y_rgb[:, :, 1:, 1:] if dx2 is not None else y_rgb[:, :, 1:, :31]
        sl_p1 = rgb[:, :, :31, :31] if dx2 is not None else rgb[:, :, :31, 1:]
        sl_p2 = rgb[:, :, 1:, 1:] if dx2 is not None else rgb[:, :, 1:, :31]
        em = eroded[:, :, :31, :31] * eroded[:, :, 1:, 1:] if dx2 is not None else eroded[:, :, :31, 1:] * eroded[:, :, 1:, :31]
        flat_d = ((sl_y1 - sl_y2).abs().amax(dim=1, keepdim=True) < 2.0 / 255.0).float() * em
        diff_d = (sl_p1 - sl_p2).abs().mean(dim=1, keepdim=True)
        losses.append(0.8 * (diff_d * flat_d).sum() / flat_d.sum().clamp_min(1.0))

    # 3. Direct interior-only L1 error (focus gradients inside the sprite, not outer border)
    int_err = ((rgb - y_rgb).abs().mean(dim=1, keepdim=True) * eroded).sum() / eroded.sum().clamp_min(1.0)
    losses.append(1.2 * int_err)

    return sum(losses) / len(losses)


def main():
    src_dir = pathlib.Path("/content/p5_src")
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    p63_ckpt = pathlib.Path("/content/p63_base.pt")
    out_dir = pathlib.Path("/content/p64_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)

    ms = p4_data.manifests()
    _, extra_train, bronze_cands, _ = p62.clean_material_csv(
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

    # Upsample clean-edge AND banded/metallic-interior sprites
    band_cnt, crisp_cnt = 0, 0
    for i, r in enumerate(tr_rows):
        b_sc = interior_flat_run_score(tr_lo[i])
        sf, nc = p63.internal_edge_score(tr_lo[i])
        if b_sc > 0:
            r["weight"] = float(r["weight"]) * 2.0
            band_cnt += 1
        elif 4 <= nc <= 14 and 0.12 <= sf <= 0.65:
            r["weight"] = float(r["weight"]) * 1.5
            crisp_cnt += 1
    train_merged = (tr_rows, tr_lo, tr_hi)
    groups = p61.build_same_shape_pairs(train_merged)
    print(f"MERGED train={len(tr_rows)} (banded_2x={band_cnt}, crisp_1.5x={crisp_cnt})", flush=True)

    # Load evaluation panels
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

    alloy_ingots = [it for it in all_ingots if "heavydutyalloyingot" in it[0].lower() or "itemingotalloy" in it[0].lower()]
    alloy_ingots.sort(key=lambda x: x[0])

    # Load clean inner edges 16
    vrows, lo_v, hi_v = val
    edge_cands = []
    for i, r in enumerate(vrows):
        if "ingot" in r["path"].lower() or "biomeradar" in r["path"].lower():
            continue
        sf, nc = p63.internal_edge_score(lo_v[i])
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

    # Load P6.3 EMA@768 as starting point AND anchor teacher
    ck = torch.load(p63_ckpt, weights_only=True, map_location="cpu")
    p63_rec = ck["net"]
    teacher = net8.restore(p63_rec, device).eval()
    v81_base = net8.restore(p4_data.record("new-item"), device).eval()
    net = net8.restore(p63_rec, device)
    ema_net = net8.restore(p63_rec, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in v81_base.parameters():
        p.requires_grad_(False)

    ref63_ing = p63.eval_panel(teacher, all_ingots, v81_base, device, "strict")
    ref63_all = p63.eval_panel(teacher, alloy_ingots, v81_base, device, "strict")
    ref63_edg = p63.eval_panel(teacher, picked_edge, v81_base, device, "strict")
    print(
        f"START P6.3: ing118={ref63_ing['cand']:.4f} (v81={ref63_ing['v81']:.4f}) | "
        f"alloy7={ref63_all['cand']:.4f} (v81={ref63_all['v81']:.4f}) | "
        f"edges16={ref63_edg['cand']:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR * 0.05)

    best_score, best_rec, best_info, history = None, p63_rec, dict(step=0, ing118=ref63_ing["cand"], alloy7=ref63_all["cand"], edges16=ref63_edg["cand"]), []
    t0 = time.monotonic()
    for step in range(1, STEPS + 1):
        net.train()
        rows, x, y = p6.sample(train_merged, step, False, device)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss_main = p6.p6_loss(pred, x, y, 0.0, 0.5 + 0.5 * step / STEPS)
        loss_band = interior_banding_loss(pred, x, y, prior, permit)
        with torch.no_grad():
            t_pred = teacher(x, prior)
        loss_dist = p63.distill_loss(pred, t_pred, x, y, prior, permit)
        pp = p61.sample_pairs(train_merged, groups, step, device)
        loss_pair = p61.pair_consistency_loss(net, pp[0], pp[1]) if pp is not None else pred[0].new_zeros(())
        loss = loss_main + BAND_W * loss_band + DISTILL_W * loss_dist + 0.06 * loss_pair
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        p63.ema_update(ema_net, net, EMA_DECAY)

        if step == 1:
            print(f"  step=1 main={loss_main.item():.4f} band={loss_band.item():.4f} dist={loss_dist.item():.4f}", flush=True)
        if step % 64 == 0 or step == STEPS:
            ing = p63.eval_panel(ema_net, all_ingots, teacher, device, "strict")
            aly = p63.eval_panel(ema_net, alloy_ingots, teacher, device, "strict")
            edg = p63.eval_panel(ema_net, picked_edge, teacher, device, "strict")
            # Composite strongly favors ingot interior quality without regressing crisp edges
            comp = 0.55 * ing["cand"] + 0.30 * aly["cand"] + 0.15 * edg["cand"]
            entry = dict(
                step=step, elapsed=round(time.monotonic() - t0, 1),
                ing118=round(ing["cand"], 4), ing_bw_vs_63=f"{ing['better']}/{ing['worse']}",
                alloy7=round(aly["cand"], 4), alloy_bw_vs_63=f"{aly['better']}/{aly['worse']}",
                edges16=round(edg["cand"], 4), comp=round(comp, 4),
            )
            history.append(entry)
            print(
                f"  ema@{step:3d}: ing118={entry['ing118']:.4f}({entry['ing_bw_vs_63']}) | "
                f"alloy7={entry['alloy7']:.4f}({entry['alloy_bw_vs_63']}) | "
                f"edges16={entry['edges16']:.4f} | comp={entry['comp']:.4f} ({entry['elapsed']}s)",
                flush=True,
            )
            if best_score is None or comp < best_score:
                best_score = comp
                best_rec = ema_net.record()
                best_info = entry

    torch.save(dict(score=best_info, net=best_rec), out_dir / "p64_best.pt")
    best_net = net8.restore(best_rec, device).eval()

    # Render side-by-side: Nearest | V8.1 | P6.3 | P6.4 | Faithful 32x
    def render_compare(items, title, fname):
        p_v = p63.eval_panel(v81_base, items, teacher, device, "strict")
        p_63 = p63.eval_panel(teacher, items, v81_base, device, "strict")
        p_64 = p63.eval_panel(best_net, items, teacher, device, "strict")
        p6.draw_sheet(
            ["/".join(items[i][0].split("/")[-2:]) for i in range(len(items))],
            ["Nearest 2x", "Frozen V8.1", "P6.3", "P6.4 (int)", "Faithful 32x"],
            [[p_v["im_n"][i], p_v["im_c"][i], p_63["im_c"][i], p_64["im_c"][i], p_v["im_y"][i]] for i in range(len(items))],
            [[p_v["mn"][i], p_v["mc"][i], p_63["mc"][i], p_64["mc"][i], None] for i in range(len(items))],
            title,
            fname,
            tile2=False,
        )
        return dict(
            n=len(items),
            v81=round(p_v["cand"], 4),
            p63=round(p_63["cand"], 4),
            p64=round(p_64["cand"], 4),
            p64_vs_63_bw=f"{p_64['better']}/{p_64['worse']}",
        )

    s_alloy = render_compare(alloy_ingots, "P6.4 Ingot Interior Polish: HeavyDutyAlloy T4-T9 + Alloy (P6.3 vs P6.4)", "/content/p64_alloy_ingots.png")

    # Also pick 10 textured/complex ingots (non-alloy) with biggest change vs P6.3
    p_64_all = p63.eval_panel(best_net, all_ingots, teacher, device, "strict")
    non_alloy = [i for i, it in enumerate(all_ingots) if "heavydutyalloyingot" not in it[0].lower() and "itemingotalloy" not in it[0].lower()]
    non_alloy.sort(key=lambda i: p_64_all["mc"][i] - p_64_all["mv"][i])
    pick_top = [all_ingots[i] for i in non_alloy[:10]]
    s_top = render_compare(pick_top, "P6.4 Top 10 Most Improved Non-Alloy Ingots (vs P6.3)", "/content/p64_top10_ingots.png")

    s_edg = render_compare(picked_edge, "P6.4 Regression Check: Clean Internal Edges (16 sprites)", "/content/p64_edges_check.png")

    summary = dict(
        best_info=best_info,
        alloy7=s_alloy,
        ingots118=dict(
            v81=round(ref63_ing["v81"], 4),
            p63=round(ref63_ing["cand"], 4),
            p64=round(p_64_all["cand"], 4),
            p64_vs_63_bw=f"{p_64_all['better']}/{p_64_all['worse']}",
        ),
        edges16=s_edg,
        top10=s_top,
        history=history,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("P6.4 SUMMARY:", json.dumps(dict(best=best_info, alloy7=s_alloy, ingots118=summary["ingots118"], edges16=s_edg)), flush=True)
    print("P6.4 ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
