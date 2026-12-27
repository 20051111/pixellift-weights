"""P6.5: Mix 75% real textures + 25% procedural crisp geometry (lines, diagonals, bands, rivets, grids, rings)."""

import json, math, pathlib, sys, time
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
LR = 1.8e-5
EMA_DECAY = 0.990
DISTILL_W = 0.14
GEOM_PER_BATCH = 4  # 4 out of 16 = 25%


def rand_palette(rng):
    # Mix metallic neutral palettes and vibrant colored palettes
    if rng.random() < 0.5:
        v = rng.integers(55, 190)
        tint = rng.integers(-18, 19, size=3)
        base = np.clip(np.array([v, v, v]) + tint, 25, 225)
    else:
        base = rng.integers(45, 210, size=3)
    dark = np.clip((base * rng.uniform(0.35, 0.60)).astype(np.int32), 0, 255)
    light = np.clip((base * rng.uniform(1.18, 1.45) + 12).astype(np.int32), 0, 255)
    outline = np.clip((base * 0.22).astype(np.int32), 0, 255)
    accent = rng.integers(30, 240, size=3)
    return tuple(base.tolist()), tuple(dark.tolist()), tuple(light.tolist()), tuple(outline.tolist()), tuple(accent.tolist())


def gen_geom_pair(rng):
    """Generate one exact aligned 16x16 -> 32x32 pixel-art geometry pair."""
    base, dark, light, outline, accent = rand_palette(rng)
    bg_transparent = rng.random() < 0.70
    bg = (0, 0, 0, 0) if bg_transparent else (*dark, 255)
    hr = Image.new("RGBA", (32, 32), bg)
    d = ImageDraw.Draw(hr)
    kind = int(rng.integers(0, 6))

    if kind == 0:
        # Crisp horizontal/vertical double-pixel lines & stripes on a box
        d.rectangle([4, 4, 27, 27], fill=(*base, 255), outline=(*outline, 255), width=2)
        for y in range(8, 25, int(rng.integers(4, 7))):
            col = (*accent, 255) if rng.random() < 0.5 else (*light, 255)
            d.line([(6, y), (25, y)], fill=col, width=1)
        if rng.random() < 0.5:
            for x in range(8, 25, int(rng.integers(5, 8))):
                d.line([(x, 6), (x, 25)], fill=(*dark, 255), width=1)
    elif kind == 1:
        # 45° / 26.5° (2:1) clean diagonal lines & isometric bevel
        if bg_transparent:
            d.polygon([(4, 12), (18, 4), (27, 10), (27, 20), (13, 27), (4, 21)], fill=(*base, 255))
            d.polygon([(4, 12), (18, 4), (27, 10), (13, 18)], fill=(*light, 255))
            d.polygon([(4, 12), (13, 18), (13, 27), (4, 21)], fill=(*dark, 255))
            d.line([(4, 12), (18, 4), (27, 10), (27, 20), (13, 27), (4, 21), (4, 12)], fill=(*outline, 255), width=2)
        else:
            for offset in range(-28, 40, int(rng.integers(5, 9))):
                c = (*light, 255) if (offset // 5) % 2 == 0 else (*accent, 255)
                d.line([(0, offset), (31, offset + (16 if rng.random() < 0.5 else 31))], fill=c, width=2)
    elif kind == 2:
        # Banded alloy ingot-like block with evenly spaced rivets (strictly synthetic!)
        d.polygon([(2, 11), (16, 4), (29, 11), (29, 21), (15, 28), (2, 21)], fill=(*base, 255))
        d.polygon([(2, 11), (16, 4), (29, 11), (15, 17)], fill=(*light, 255))
        d.polygon([(2, 11), (15, 17), (15, 28), (2, 21)], fill=(*dark, 255))
        # Colored middle band
        for k in range(0, 14, 2):
            y1 = 15 + (k // 2)
            d.point((2 + k, y1), fill=(*accent, 255))
            d.point((2 + k, y1 + 1), fill=(*accent, 255))
            d.point((2 + k, y1 + 2), fill=(*accent, 255))
            if k % 4 == 0:
                d.point((2 + k, y1 + 1), fill=(*light, 255))
        for k in range(0, 15, 2):
            y1 = 22 - (k // 2)
            d.point((15 + k, y1), fill=(*accent, 255))
            d.point((15 + k, y1 + 1), fill=(*accent, 255))
            d.point((15 + k, y1 + 2), fill=(*accent, 255))
            if k % 4 == 0:
                d.point((15 + k, y1 + 1), fill=(*dark, 255))
        d.line([(2, 11), (16, 4), (29, 11), (29, 21), (15, 28), (2, 21), (2, 11)], fill=(*outline, 255), width=2)
    elif kind == 3:
        # Nested square frame + clean diagonal cross (vent / radar style)
        d.rectangle([2, 2, 29, 29], fill=(*base, 255), outline=(*outline, 255), width=2)
        d.rectangle([6, 6, 25, 25], fill=(*dark, 255), outline=(*light, 255), width=1)
        d.line([(6, 6), (25, 25)], fill=(*light, 255), width=2)
        d.line([(25, 6), (6, 25)], fill=(*light, 255), width=2)
        d.rectangle([13, 13, 18, 18], fill=(*accent, 255), outline=(*outline, 255), width=1)
    elif kind == 4:
        # Crisp checkerboard / mesh grid (filter style)
        x0, y0 = int(rng.integers(3, 8)), int(rng.integers(3, 8))
        x1, y1 = int(rng.integers(22, 28)), int(rng.integers(22, 28))
        d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(*accent, 255), outline=(*outline, 255), width=1)
        step = 2 if rng.random() < 0.7 else 4
        for y in range(y0, y1, step):
            for x in range(x0, x1, step):
                c = (*light, 255) if ((x // step + y // step) % 2 == 0) else (*outline, 255)
                d.rectangle([x, y, min(x + step - 1, x1), min(y + step - 1, y1)], fill=c)
    else:
        # Concentric crisp rings / disc
        d.ellipse([2, 2, 29, 29], fill=(*dark, 255), outline=(*outline, 255), width=2)
        d.ellipse([7, 7, 24, 24], fill=(*base, 255), outline=(*light, 255), width=1)
        d.ellipse([12, 12, 19, 19], fill=(*accent, 255), outline=(*outline, 255), width=1)

    hr_arr = np.array(hr, dtype=np.uint8)
    # Exact 2x2 area downsample to create clean 16x16 LR (matching real game downscaling)
    lr = hr.resize((16, 16), Image.NEAREST if rng.random() < 0.35 else Image.BOX)
    lr_arr = np.array(lr, dtype=np.uint8)
    # Snap alpha to binary so net8 binary-shape head works cleanly
    lr_arr[..., 3] = np.where(lr_arr[..., 3] >= 128, 255, 0)
    hr_arr[..., 3] = np.where(hr_arr[..., 3] >= 128, 255, 0)
    return lr_arr, hr_arr


def geom_batch(count, step, device):
    rng = np.random.default_rng(SEED + 777000 + step * 31)
    lrs, hrs, rows = [], [], []
    for i in range(count):
        la, ha = gen_geom_pair(rng)
        lrs.append(p62.rgba_to_premul(la))
        hrs.append(p62.rgba_to_premul(ha))
        rows.append({"group": "G", "path": f"assets/synth/textures/items/geom_{i}.png", "tex_tile": False})
    return rows, torch.stack(lrs).to(device), torch.stack(hrs).to(device)


def save_geom_preview(dest):
    rng = np.random.default_rng(12345)
    tiles = []
    for _ in range(12):
        la, ha = gen_geom_pair(rng)
        l_im = Image.fromarray(la, "RGBA").resize((128, 128), Image.NEAREST)
        h_im = Image.fromarray(ha, "RGBA").resize((128, 128), Image.NEAREST)
        bg_l = Image.fromarray(p6.checker(128, 128, 16), "RGB")
        bg_h = Image.fromarray(p6.checker(128, 128, 16), "RGB")
        bg_l.paste(l_im, (0, 0), l_im)
        bg_h.paste(h_im, (0, 0), h_im)
        tiles.append((bg_l, bg_h))
    cols, rows_n = 4, 3
    W = cols * (2 * 128 + 16) + 16
    H = rows_n * (128 + 16) + 16
    c = Image.new("RGB", (W, H), (28, 30, 36))
    for i, (bl, bh) in enumerate(tiles):
        r, col = divmod(i, cols)
        x0 = 16 + col * (2 * 128 + 16)
        y0 = 16 + r * (128 + 16)
        c.paste(bl, (x0, y0))
        c.paste(bh, (x0 + 128 + 2, y0))
    c.save(dest)
    print("SAVED GEOM PREVIEW:", dest, c.size, flush=True)


def main():
    src_dir = pathlib.Path("/content/p5_src")
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    p63_ckpt = pathlib.Path("/content/p63_base.pt")
    out_dir = pathlib.Path("/content/p65_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)

    save_geom_preview("/content/p65_geom_preview.png")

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
    train_merged = (tr_rows, tr_lo, tr_hi)

    # Collect evaluation panels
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

    vrows, lo_v, hi_v = val
    want = [
        "biomeradar/6.png", "itemAdsorptionFilterDirty", "music_disc_5", "reactorVentGold",
        "genesis.png", "fruit_potashapple", "elementiumBoots", "brain.png", "birch_boat", "cake.png",
    ]
    mixed_check = []
    for kw in want:
        for i, r in enumerate(vrows):
            if kw in r["path"]:
                mixed_check.append((r["path"], lo_v[i], hi_v[i]))
                break

    # Load P6.3 EMA@768 as starting checkpoint & teacher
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
    r63_mix = p63.eval_panel(teacher, mixed_check, v81_base, device, "strict")
    print(f"START P6.3: ing118={r63_ing['cand']:.4f} | alloy7={r63_aly['cand']:.4f} | mixed10={r63_mix['cand']:.4f}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR * 0.05)

    best_score, best_rec, best_info, history = None, p63_rec, dict(step=0), []
    t0 = time.monotonic()
    for step in range(1, STEPS + 1):
        net.train()
        # 12 real + 4 synthetic crisp geometry
        r_rows, rx, ry = p6.sample(train_merged, step, False, device)
        r_rows, rx, ry = r_rows[:12], rx[:12], ry[:12]
        g_rows, gx, gy = geom_batch(GEOM_PER_BATCH, step, device)
        rows = r_rows + g_rows
        x = torch.cat([rx, gx], dim=0)
        y = torch.cat([ry, gy], dim=0)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)

        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss_main = p6.p6_loss(pred, x, y, 0.0, 0.5 + 0.5 * step / STEPS)
        # Apply selective teacher distillation only on the 12 real samples
        with torch.no_grad():
            t_pred = teacher(rx, F.interpolate(rx, scale_factor=2, mode="nearest"))
        pred_r = tuple(t[:12] for t in pred)
        loss_dist = p63.distill_loss(pred_r, t_pred, rx, ry, prior[:12], permit[:12])
        loss = loss_main + DISTILL_W * loss_dist
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        p63.ema_update(ema_net, net, EMA_DECAY)

        if step == 1:
            print(f"  step=1 main={loss_main.item():.4f} dist={loss_dist.item():.4f}", flush=True)
        if step % 64 == 0 or step == STEPS:
            ing = p63.eval_panel(ema_net, all_ingots, teacher, device, "strict")
            aly = p63.eval_panel(ema_net, alloy7, teacher, device, "strict")
            mix = p63.eval_panel(ema_net, mixed_check, teacher, device, "strict")
            comp = 0.40 * ing["cand"] + 0.30 * aly["cand"] + 0.30 * mix["cand"]
            entry = dict(
                step=step, elapsed=round(time.monotonic() - t0, 1),
                ing118=round(ing["cand"], 4), ing_bw=f"{ing['better']}/{ing['worse']}",
                alloy7=round(aly["cand"], 4), alloy_bw=f"{aly['better']}/{aly['worse']}",
                mixed10=round(mix["cand"], 4), mix_bw=f"{mix['better']}/{mix['worse']}",
                comp=round(comp, 4),
            )
            history.append(entry)
            print(
                f"  ema@{step:3d}: ing118={entry['ing118']:.4f}({entry['ing_bw']}) | "
                f"alloy7={entry['alloy7']:.4f}({entry['alloy_bw']}) | "
                f"mixed10={entry['mixed10']:.4f}({entry['mix_bw']}) | comp={entry['comp']:.4f} ({entry['elapsed']}s)",
                flush=True,
            )
            if best_score is None or comp < best_score:
                best_score = comp
                best_rec = ema_net.record()
                best_info = entry

    torch.save(dict(score=best_info, net=best_rec), out_dir / "p65_best.pt")
    best_net = net8.restore(best_rec, device).eval()

    def render_compare(items, title, fname):
        pv = p63.eval_panel(v81_base, items, teacher, device, "strict")
        p63p = p63.eval_panel(teacher, items, v81_base, device, "strict")
        p65p = p63.eval_panel(best_net, items, teacher, device, "strict")
        p6.draw_sheet(
            ["/".join(items[i][0].split("/")[-2:]) for i in range(len(items))],
            ["Nearest 2x", "Frozen V8.1", "P6.3", "P6.5 (geom)", "Faithful 32x"],
            [[pv["im_n"][i], pv["im_c"][i], p63p["im_c"][i], p65p["im_c"][i], pv["im_y"][i]] for i in range(len(items))],
            [[pv["mn"][i], pv["mc"][i], p63p["mc"][i], p65p["mc"][i], None] for i in range(len(items))],
            title,
            fname,
            tile2=False,
        )
        return dict(v81=round(pv["cand"], 4), p63=round(p63p["cand"], 4), p65=round(p65p["cand"], 4), bw_vs_63=f"{p65p['better']}/{p65p['worse']}")

    sa = render_compare(alloy7, "P6.5 Geom Mix: HeavyDutyAlloy T4-T9 + Alloy (P6.3 vs P6.5)", "/content/p65_alloy_ingots.png")
    sm = render_compare(mixed_check, "P6.5 Geom Mix: Hard Edges vs Organic Items (P6.3 vs P6.5)", "/content/p65_edges_and_fixed.png")

    p65_all = p63.eval_panel(best_net, all_ingots, teacher, device, "strict")
    non_aly = [i for i, it in enumerate(all_ingots) if "heavydutyalloyingot" not in it[0].lower() and "itemingotalloy" not in it[0].lower()]
    non_aly.sort(key=lambda i: p65_all["mc"][i] - p65_all["mv"][i])
    st = render_compare([all_ingots[i] for i in non_aly[:10]], "P6.5 Top 10 Most Improved Non-Alloy Ingots (vs P6.3)", "/content/p65_top_ingots.png")

    summary = dict(best_info=best_info, alloy7=sa, mixed10=sm, ingots118=dict(v81=round(r63_ing["v81"], 4), p63=round(r63_ing["cand"], 4), p65=round(p65_all["cand"], 4), bw_vs_63=f"{p65_all['better']}/{p65_all['worse']}"), history=history)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("P6.5 SUMMARY:", json.dumps(summary["ingots118"]), json.dumps(sa), json.dumps(sm), flush=True)
    print("P6.5 ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
