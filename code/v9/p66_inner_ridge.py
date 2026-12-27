"""P6.6: Inner bevel ridge & 1px thin-line polish starting from P6.3 EMA@768 checkpoint."""

import json, pathlib, sys, time
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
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
LR = 1.6e-5
EMA_DECAY = 0.990
DISTILL_W = 0.14
RIDGE_W = 0.25
GEOM_PER_BATCH = 2  # 2/16 = 12.5% (gentle, won't harden organic fruit)


def ridge_mask(y):
    """Detect crisp 1px internal bevel highlight ridges & dark creases inside opaque interior."""
    lum = (0.299 * y[:, 0] + 0.587 * y[:, 1] + 0.114 * y[:, 2]).unsqueeze(1)
    vis = (y[:, 3:] > 0.99).float()
    eroded = -F.max_pool2d(-vis, 3, stride=1, padding=1)
    p = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    # 1D perpendicular contrast: ridge if brighter or darker than both sides along H, V, or either diagonal
    pairs = [
        (p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:]),   # horizontal
        (p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]),   # vertical
        (p[:, :, :-2, :-2], p[:, :, 2:, 2:]),      # diag
        (p[:, :, :-2, 2:], p[:, :, 2:, :-2]),      # anti-diag
    ]
    ridge = torch.zeros_like(lum)
    for a, b in pairs:
        hi = ((lum - a > 0.045) & (lum - b > 0.045)).float()
        lo = ((a - lum > 0.045) & (b - lum > 0.045)).float()
        ridge = torch.maximum(ridge, torch.maximum(hi, lo))
    return ridge * eroded


def inner_ridge_loss(pred, x, y):
    """Strongly supervise 1px internal bevel highlight lines & creases so faces don't blur together."""
    logits, _, _, _, pal, _ = pred
    probs = logits.softmax(1)[:, None]
    rgb = (probs * pal[:, :3]).sum(2)
    y_rgb = y[:, :3]
    vis = (y[:, 3:] > 0.99).float()
    eroded = -F.max_pool2d(-vis, 3, stride=1, padding=1)
    rm = ridge_mask(y)
    # 1. Direct L1 focused heavily on 1px ridges (8x weight vs normal interior pixels)
    weight = eroded * (1.0 + 9.0 * rm)
    l1_ridge = ((rgb - y_rgb).abs().mean(dim=1, keepdim=True) * weight).sum() / weight.sum().clamp_min(1.0)
    # 2. Directional contrast preservation on ridges (keeps the bevel bright & sharp, not averaged out)
    err_g = []
    for d in (2, 3):
        dy = y_rgb.diff(dim=d)
        dp = rgb.diff(dim=d)
        m = torch.maximum(rm.narrow(d, 0, 31), rm.narrow(d, 1, 31)) * eroded.narrow(d, 0, 31) * eroded.narrow(d, 1, 31)
        err_g.append(((dp - dy).abs().mean(dim=1, keepdim=True) * m).sum() / m.sum().clamp_min(1.0))
    return l1_ridge + 0.8 * sum(err_g) / 2.0


def gen_bevel_ingot_pair(rng):
    """Generate oblique rectangular ingot with crisp 1px inner white bevel highlight ridges (Faithful style)."""
    # Choose realistic metallic or colored palette
    if rng.random() < 0.60:
        v = int(rng.integers(95, 195))
        tint = rng.integers(-22, 23, size=3)
        top = np.clip(np.array([v, v, v]) + tint, 60, 225)
    else:
        top = rng.integers(85, 220, size=3)
    front = np.clip((top * rng.uniform(0.70, 0.84)).astype(np.int32), 20, 255)
    side = np.clip((top * rng.uniform(0.50, 0.66)).astype(np.int32), 15, 255)
    outline = np.clip((top * 0.25).astype(np.int32), 5, 120)
    hi = np.clip((top * 1.28 + 38).astype(np.int32), 0, 255)
    accent = rng.integers(30, 235, size=3)

    hr = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(hr)

    # Random flip left/right so model learns both diagonal bevel orientations
    dx = int(rng.integers(0, 2))
    dy = int(rng.integers(-1, 2))
    # Oblique ingot vertices (matches real Minecraft/GTNH ingot proportions!)
    p_tl = (18 + dx, 5 + dy)   # top-back
    p_tr = (29 + dx, 11 + dy)  # top-right
    p_tm = (12 + dx, 20 + dy)  # front-top-left? Let's match exact standard ingot geometry:
    # Real ingot in image: long edge runs bottom-left to top-right (2:1 slope), short face on bottom-left
    A = (2 + dx, 14 + dy)      # far-left top corner
    B = (20 + dx, 5 + dy)      # top-back corner
    C = (29 + dx, 10 + dy)     # far-right top corner
    D = (11 + dx, 19 + dy)     # inner top-front-left corner (where all 3 faces meet!)
    E = (2 + dx, 21 + dy)      # bottom-left-back
    F_ = (11 + dx, 26 + dy)    # bottom-front-corner
    G = (29 + dx, 17 + dy)     # bottom-right-corner

    # Fill 3 faces
    d.polygon([A, B, C, D], fill=(*top, 255))
    d.polygon([A, D, F_, E], fill=(*side, 255))
    d.polygon([D, C, G, F_], fill=(*front, 255))

    # Optionally add clean horizontal/oblique colored alloy band with evenly spaced dot rivets
    if rng.random() < 0.45:
        for t in range(18):
            x = int(round(D[0] + (C[0] - D[0]) * t / 17.0))
            y0 = int(round(D[1] + (C[1] - D[1]) * t / 17.0)) + 2
            for k in range(3):
                d.point((x, y0 + k), fill=(*accent, 255))
            if t % 3 == 1:
                d.point((x, y0 + 1), fill=(*hi, 255))
        for t in range(9):
            x = int(round(A[0] + (D[0] - A[0]) * t / 8.0))
            y0 = int(round(A[1] + (D[1] - A[1]) * t / 8.0)) + 2
            for k in range(3):
                d.point((x, y0 + k), fill=(*np.clip((accent * 0.72).astype(np.int32), 0, 255), 255))

    # Crisp 1px INNER WHITE BEVEL HIGHLIGHT RIDGES (the exact feature user pointed out!)
    d.line([A, D], fill=(*hi, 255), width=1)
    d.line([D, C], fill=(*hi, 255), width=1)
    d.line([D, F_], fill=(*hi, 255), width=1)

    # Outer dark outline
    d.line([A, B, C, G, F_, E, A], fill=(*outline, 255), width=1)

    if rng.random() < 0.5:
        hr = hr.transpose(Image.FLIP_LEFT_RIGHT)

    hr_arr = np.array(hr, dtype=np.uint8)
    lr = hr.resize((16, 16), Image.BOX if rng.random() < 0.7 else Image.NEAREST)
    lr_arr = np.array(lr, dtype=np.uint8)
    lr_arr[..., 3] = np.where(lr_arr[..., 3] >= 128, 255, 0)
    hr_arr[..., 3] = np.where(hr_arr[..., 3] >= 128, 255, 0)
    return lr_arr, hr_arr


def gen_thin_cross_pair(rng):
    """Generate 1px-thin crisp 45°/2:1 diagonal X-cross / vent / diamond grid in 32x32,
    paired with a blocky 16x16 coarse staircase so the model learns to THIN 2x2 blocks into 1px diagonals!"""
    v = int(rng.integers(90, 175))
    bg_mid = (v, v, v)
    bg_dark = (max(25, v - 45), max(25, v - 45), max(25, v - 45))
    bg_light = (min(235, v + 35), min(235, v + 35), min(235, v + 35))
    c_hi = tuple(int(x) for x in rng.integers(180, 255, size=3))
    c_acc = tuple(int(x) for x in rng.integers(100, 240, size=3))

    # Build 32x32 target with RAZOR-THIN 1px 45-degree diagonal lines (NOT width=2!)
    hr = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(hr)
    d.rectangle([2, 2, 29, 29], fill=(*bg_mid, 255))
    d.rectangle([6, 6, 25, 25], fill=(*bg_dark, 255))
    # Bevel frame highlight (1px thin!)
    d.line([(2, 2), (29, 2)], fill=(*bg_light, 255), width=1)
    d.line([(2, 2), (2, 29)], fill=(*bg_light, 255), width=1)
    # 1px razor-thin diagonal rails from corners to center (alternating accent/highlight like reactorVent!)
    for t in range(6, 26):
        c1 = c_acc if (t % 2 == 0) else c_hi
        # Main diagonal 1px
        d.point((t, t), fill=(*c1, 255))
        d.point((t, 31 - t), fill=(*c1, 255))
        # Adjacent 1px thin guide rail
        if t + 1 < 26:
            d.point((t + 1, t), fill=(*bg_light, 255))
            d.point((t - 1, t), fill=(*bg_light, 255))
            d.point((t + 1, 31 - t), fill=(*bg_light, 255))
            d.point((t - 1, 31 - t), fill=(*bg_light, 255))
    # Small bright center gem
    d.rectangle([14, 14, 17, 17], fill=(*c_hi, 255))
    d.rectangle([15, 15, 16, 16], fill=(*c_acc, 255))

    hr_arr = np.array(hr, dtype=np.uint8)
    # Downsample to 16x16 using BOX so the 1px diagonal turns into the exact coarse 2x2 staircase seen in reactorVent!
    lr = hr.resize((16, 16), Image.BOX)
    lr_arr = np.array(lr, dtype=np.uint8)
    lr_arr[..., 3] = np.where(lr_arr[..., 3] >= 128, 255, 0)
    hr_arr[..., 3] = np.where(hr_arr[..., 3] >= 128, 255, 0)
    return lr_arr, hr_arr


def bevel_batch(count, step, device):
    rng = np.random.default_rng(SEED + 999000 + step * 37)
    lrs, hrs, rows = [], [], []
    for i in range(count):
        if i % 2 == 0:
            la, ha = gen_bevel_ingot_pair(rng)
        else:
            la, ha = gen_thin_cross_pair(rng)
        lrs.append(p62.rgba_to_premul(la))
        hrs.append(p62.rgba_to_premul(ha))
        rows.append({"group": "G", "path": f"assets/synth/textures/items/bevel_{i}.png", "tex_tile": False})
    return rows, torch.stack(lrs).to(device), torch.stack(hrs).to(device)


def main():
    src_dir = pathlib.Path("/content/p5_src")
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    p63_ckpt = pathlib.Path("/content/p63_base.pt")
    out_dir = pathlib.Path("/content/p66_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)

    ms = p4_data.manifests()
    _, extra_train, _, _ = p62.clean_material_csv(
        ROOT / "reports/v9/material_series.csv", src_dir,
        out_dir / "material_series_clean.csv", ms["train"], ms["validation"],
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
    train_merged = (tr_rows, tr_lo, tr_hi)

    # Load all unique static 16->32 ingots (118)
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

    alloy7 = sorted([it for it in all_ingots if "heavydutyalloyingot" in it[0].lower() or "itemingotalloy" in it[0].lower()], key=lambda x: x[0])

    # Spotlight sheet: iron_ingot (exact one user screenshotted!) + copper/gold/silver/tin/lead/steel/netherite/draconium
    spot_keys = [
        "item/iron_ingot.png", "item/gold_ingot.png", "item/copper_ingot.png",
        "base/silver_ingot.png", "base/tin_ingot.png", "ingotLead", "ingotSteel",
        "item/netherite_ingot.png", "draconiumIngot.png", "thauminite_ingot.png",
    ]
    spotlight = []
    for kw in spot_keys:
        for it in all_ingots:
            if kw.lower() in it[0].lower() and it[0] not in [s[0] for s in spotlight]:
                spotlight.append(it)
                break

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
        if len(picked_edge) >= 12:
            break

    # Start from P6.3 EMA@768
    p63_rec = torch.load(p63_ckpt, weights_only=True, map_location="cpu")["net"]
    teacher = net8.restore(p63_rec, device).eval()
    v81_base = net8.restore(p4_data.record("new-item"), device).eval()
    net = net8.restore(p63_rec, device)
    ema_net = net8.restore(p63_rec, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in v81_base.parameters():
        p.requires_grad_(False)

    r63_ing = p63.eval_panel(teacher, all_ingots, v81_base, device, "strict")
    r63_aly = p63.eval_panel(teacher, alloy7, v81_base, device, "strict")
    r63_edg = p63.eval_panel(teacher, picked_edge, v81_base, device, "strict")
    r63_spo = p63.eval_panel(teacher, spotlight, v81_base, device, "strict")
    print(f"START P6.3: ing118={r63_ing['cand']:.4f} | spot10={r63_spo['cand']:.4f} | alloy7={r63_aly['cand']:.4f} | edges12={r63_edg['cand']:.4f}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR * 0.05)

    best_score, best_rec, best_info, history = None, p63_rec, dict(step=0), []
    t0 = time.monotonic()
    for step in range(1, STEPS + 1):
        net.train()
        r_rows, rx, ry = p6.sample(train_merged, step, False, device)
        r_rows, rx, ry = r_rows[:14], rx[:14], ry[:14]
        g_rows, gx, gy = bevel_batch(GEOM_PER_BATCH, step, device)
        rows = r_rows + g_rows
        x = torch.cat([rx, gx], dim=0)
        y = torch.cat([ry, gy], dim=0)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)

        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss_main = p6.p6_loss(pred, x, y, 0.0, 0.5 + 0.5 * step / STEPS)
        loss_ridge = inner_ridge_loss(pred, x, y)
        with torch.no_grad():
            t_pred = teacher(rx, F.interpolate(rx, scale_factor=2, mode="nearest"))
        pred_r = tuple(t[:14] for t in pred)
        loss_dist = p63.distill_loss(pred_r, t_pred, rx, ry, prior[:14], permit[:14])
        loss = loss_main + RIDGE_W * loss_ridge + DISTILL_W * loss_dist
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        p63.ema_update(ema_net, net, EMA_DECAY)

        if step == 1:
            print(f"  step=1 main={loss_main.item():.4f} ridge={loss_ridge.item():.4f} dist={loss_dist.item():.4f}", flush=True)
        if step % 64 == 0 or step == STEPS:
            ing = p63.eval_panel(ema_net, all_ingots, teacher, device, "strict")
            spo = p63.eval_panel(ema_net, spotlight, teacher, device, "strict")
            aly = p63.eval_panel(ema_net, alloy7, teacher, device, "strict")
            edg = p63.eval_panel(ema_net, picked_edge, teacher, device, "strict")
            comp = 0.35 * ing["cand"] + 0.30 * spo["cand"] + 0.20 * aly["cand"] + 0.15 * edg["cand"]
            entry = dict(
                step=step, elapsed=round(time.monotonic() - t0, 1),
                ing118=round(ing["cand"], 4), ing_bw=f"{ing['better']}/{ing['worse']}",
                spot10=round(spo["cand"], 4), spot_bw=f"{spo['better']}/{spo['worse']}",
                alloy7=round(aly["cand"], 4), alloy_bw=f"{aly['better']}/{aly['worse']}",
                edges12=round(edg["cand"], 4), comp=round(comp, 4),
            )
            history.append(entry)
            print(
                f"  ema@{step:3d}: ing118={entry['ing118']:.4f}({entry['ing_bw']}) | "
                f"spot10={entry['spot10']:.4f}({entry['spot_bw']}) | "
                f"alloy7={entry['alloy7']:.4f}({entry['alloy_bw']}) | "
                f"edges12={entry['edges12']:.4f} | comp={entry['comp']:.4f} ({entry['elapsed']}s)",
                flush=True,
            )
            if best_score is None or comp < best_score:
                best_score = comp
                best_rec = ema_net.record()
                best_info = entry

    torch.save(dict(score=best_info, net=best_rec), out_dir / "p66_best.pt")
    best_net = net8.restore(best_rec, device).eval()

    def render_compare(items, title, fname):
        pv = p63.eval_panel(v81_base, items, teacher, device, "strict")
        p63p = p63.eval_panel(teacher, items, v81_base, device, "strict")
        p66p = p63.eval_panel(best_net, items, teacher, device, "strict")
        p6.draw_sheet(
            ["/".join(items[i][0].split("/")[-2:]) for i in range(len(items))],
            ["Nearest 2x", "Frozen V8.1", "P6.3", "P6.6 (ridge)", "Faithful 32x"],
            [[pv["im_n"][i], pv["im_c"][i], p63p["im_c"][i], p66p["im_c"][i], pv["im_y"][i]] for i in range(len(items))],
            [[pv["mn"][i], pv["mc"][i], p63p["mc"][i], p66p["mc"][i], None] for i in range(len(items))],
            title,
            fname,
            tile2=False,
        )
        return dict(v81=round(pv["cand"], 4), p63=round(p63p["cand"], 4), p66=round(p66p["cand"], 4), bw_vs_63=f"{p66p['better']}/{p66p['worse']}")

    ss = render_compare(spotlight, "P6.6 Inner Bevel Ridge: Spotlight Ingots (incl. iron_ingot!)", "/content/p66_spotlight_ingots.png")
    sa = render_compare(alloy7, "P6.6 Inner Bevel Ridge: HeavyDutyAlloy T4-T9 + Alloy", "/content/p66_alloy_ingots.png")
    se = render_compare(picked_edge, "P6.6 Regression Check: Clean Internal Edges (12 sprites)", "/content/p66_edges_check.png")

    p66_all = p63.eval_panel(best_net, all_ingots, teacher, device, "strict")
    summary = dict(
        best_info=best_info, spotlight10=ss, alloy7=sa, edges12=se,
        ingots118=dict(v81=round(r63_ing["v81"], 4), p63=round(r63_ing["cand"], 4), p66=round(p66_all["cand"], 4), bw_vs_63=f"{p66_all['better']}/{p66_all['worse']}"),
        history=history,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("P6.6 SUMMARY:", json.dumps(dict(best=best_info, ingots118=summary["ingots118"], spotlight10=ss, alloy7=sa, edges12=se)), flush=True)
    print("P6.6 ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
