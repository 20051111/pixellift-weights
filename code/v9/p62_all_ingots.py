"""Render visual comparison sheets for ALL unique 16x16->32x32 ingot textures across the 4 official archives."""

import hashlib, io, json, pathlib, sys, time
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
import p61_series as p61
import p62_bronze as p62
import net8

SEED = 41093


def main():
    src_dir = pathlib.Path("/content/p5_src")
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    out_dir = pathlib.Path("/content/p62_ingots")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ms = p4_data.manifests()
    # Reuse P6.2 cleaning (keeps all ingots out of extra_train? No, reproduce exact P6.2 run so weights match!)
    _, extra_train, _, _ = p62.clean_material_csv(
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
    groups = p61.build_same_shape_pairs(train_merged)

    # Train exact P6.2 to 192 steps (best checkpoint from P6.2 run)
    torch.manual_seed(SEED)
    base = net8.restore(p4_data.record("new-item"), device).eval()
    net = net8.restore(p4_data.record("new-item"), device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=512, eta_min=3e-6)
    t0 = time.monotonic()
    for step in range(1, 193):
        net.train()
        rows, x, y = p6.sample(train_merged, step, False, device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss = p6.p6_loss(pred, x, y, 0.35, step / 512.0)
        pp = p61.sample_pairs(train_merged, groups, step, device)
        if pp is not None:
            loss = loss + 0.10 * p61.pair_consistency_loss(net, pp[0], pp[1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
    net.eval()
    print(f"P6.2@192 ready in {time.monotonic()-t0:.1f}s", flush=True)

    # Collect ALL unique 16x16->32x32 static ingot textures across A and B
    sources = {
        "A": (ZipFile(src_dir / "26.4.jar"), ZipFile(src_dir / "Faithful.32x.-.26.4.zip")),
        "B": (ZipFile(src_dir / "mods.zip"), ZipFile(src_dir / "GTNH-Faithful-x32.v2.2.1.zip")),
    }
    seen_sha = set()
    ingots = []
    train_paths = {r["path"] for r in ms["train"]}
    val_paths = {r["path"] for r in ms["validation"]}
    try:
        for g, (zl, zh) in sources.items():
            common = sorted(set(zl.namelist()) & set(zh.namelist()))
            for path in common:
                low = path.lower()
                if not low.endswith(".png") or "ingot" not in low:
                    continue
                if "overlay" in low or "mold" in low or "cast" in low or "frame" in low or "gui" in low:
                    continue
                if "/item" not in low:
                    continue
                la, hl, e1 = p62.load_png_rgba(zl, path, 16)
                ha, hh, e2 = p62.load_png_rgba(zh, path, 32)
                if e1 or e2:
                    continue
                pair_sig = (hl, hh)
                if pair_sig in seen_sha:
                    continue
                seen_sha.add(pair_sig)
                # Filter out completely unrelated non-ingot items by simple check? No, keep all unique static 16->32 ingots!
                ingots.append((g, path, p62.rgba_to_premul(la), p62.rgba_to_premul(ha), path in train_paths, path in val_paths))
    finally:
        for zl, zh in sources.values():
            zl.close()
            zh.close()

    print(f"TOTAL UNIQUE STATIC 16->32 INGOTS: {len(ingots)}", flush=True)

    # Evaluate all ingots
    recs = []
    with torch.no_grad():
        for g, path, x1, y1, in_tr, in_va in ingots:
            x = x1[None].to(device)
            y = y1[None].to(device)
            prior = F.interpolate(x, scale_factor=2, mode="nearest")
            permit = net8.permissions([path], device)
            r_v81 = net8.render(base(x, prior), x, prior, permit, True)
            pred_62 = net(x, prior)
            r_s = p6.render_p6(pred_62, x, prior, permit, True, 0.0)
            r_b = p6.render_p6(pred_62, x, prior, permit, True, 0.35)
            recs.append(dict(
                group=g, path=path, in_tr=in_tr, in_va=in_va,
                mn=((prior - y).abs().mean() * 255).item(),
                mv=((r_v81 - y).abs().mean() * 255).item(),
                ms=((r_s - y).abs().mean() * 255).item(),
                mb=((r_b - y).abs().mean() * 255).item(),
                im_n=p6.premul_to_rgba_u8(prior[0]),
                im_v=p6.premul_to_rgba_u8(r_v81[0]),
                im_s=p6.premul_to_rgba_u8(r_s[0]),
                im_b=p6.premul_to_rgba_u8(r_b[0]),
                im_y=p6.premul_to_rgba_u8(y[0]),
            ))

    # Sort by delta (P6.2 strict vs V8.1) or path
    n = len(recs)
    avg = lambda k: sum(r[k] for r in recs) / max(n, 1)
    better_s = sum(r["ms"] < r["mv"] for r in recs)
    worse_s = sum(r["ms"] > r["mv"] for r in recs)
    better_b = sum(r["mb"] < r["mv"] for r in recs)
    worse_b = sum(r["mb"] > r["mv"] for r in recs)
    stats = dict(
        count=n,
        avg_nearest=round(avg("mn"), 4),
        avg_v81=round(avg("mv"), 4),
        avg_p62_strict=round(avg("ms"), 4),
        avg_p62_blend=round(avg("mb"), 4),
        strict_better=better_s, strict_worse=worse_s,
        blend_better=better_b, blend_worse=worse_b,
        in_p2_train=sum(r["in_tr"] for r in recs),
        in_p2_val=sum(r["in_va"] for r in recs),
    )
    print("ALL INGOTS STATS:", json.dumps(stats), flush=True)

    # Sort into pages (max 20 rows per sheet, sorted alphabetically by mod/filename for easy browsing)
    # Wait: if >40, pick representative pages: Page 1 (top 20 most improved/interesting), Page 2 (middle/GT iconset), Page 3 (most regressed)
    # Actually let's check how many: render ALL if <= 48, else 3 sheets of 20 (sorted by mod/name) or top/mid/bot!
    recs.sort(key=lambda r: r["ms"] - r["mv"])
    per_page = 20
    sheets = []
    if n <= 60:
        for i in range(0, n, per_page):
            chunk = recs[i:i + per_page]
            fname = f"/content/all_ingots_p{i // per_page + 1}.png"
            p6.draw_sheet(
                ["/".join(r["path"].split("/")[-2:]) for r in chunk],
                ["Nearest 2x", "Frozen V8.1", "P6.2 strict", "P6.2 blend", "Faithful 32x"],
                [[r["im_n"], r["im_v"], r["im_s"], r["im_b"], r["im_y"]] for r in chunk],
                [[r["mn"], r["mv"], r["ms"], r["mb"], None] for r in chunk],
                f"All Static 16->32 Ingots (Part {i // per_page + 1}, rows {i+1}-{i+len(chunk)} of {n}, sorted by strict gain)",
                fname,
                tile2=False,
            )
            sheets.append(fname)
    else:
        # 3 sheets: Top 20 improved, 20 representative median (incl materialicons), Bottom 20 regressed
        picks = [
            ("all_ingots_best20.png", recs[:20], f"All Ingots (n={n}) - Top 20 Most Improved (P6.2 vs V8.1)"),
            ("all_ingots_mid20.png", recs[n//2 - 10:n//2 + 10], f"All Ingots (n={n}) - 20 Median Representative"),
            ("all_ingots_worst20.png", recs[-20:], f"All Ingots (n={n}) - 20 Most Regressed (P6.2 vs V8.1)"),
        ]
        for fname, chunk, title in picks:
            fp = f"/content/{fname}"
            p6.draw_sheet(
                ["/".join(r["path"].split("/")[-2:]) for r in chunk],
                ["Nearest 2x", "Frozen V8.1", "P6.2 strict", "P6.2 blend", "Faithful 32x"],
                [[r["im_n"], r["im_v"], r["im_s"], r["im_b"], r["im_y"]] for r in chunk],
                [[r["mn"], r["mv"], r["ms"], r["mb"], None] for r in chunk],
                title,
                fp,
                tile2=False,
            )
            sheets.append(fp)

    out_summary = dict(
        stats=stats,
        sheets=sheets,
        rows=[
            dict(group=r["group"], path=r["path"], nearest=round(r["mn"], 2), v81=round(r["mv"], 2),
                 strict=round(r["ms"], 2), blend=round(r["mb"], 2), in_tr=r["in_tr"], in_va=r["in_va"])
            for r in recs
        ],
    )
    (out_dir / "all_ingots_summary.json").write_text(json.dumps(out_summary, indent=2))

    # --- Extra sheet: Clean internal edges (sharp internal contours, low noise, non-ingot) ---
    vrows, lo_v, hi_v = val
    edge_cands = []
    with torch.no_grad():
        for i, r in enumerate(vrows):
            if "ingot" in r["path"].lower() or "biomeradar" in r["path"].lower():
                continue
            x = lo_v[i]
            y = hi_v[i]
            # Interior mask (eroded visible alpha so we measure INTERNAL edges, not outer silhouette)
            vis = (x[3] > 0.99).float()
            eroded = -F.max_pool2d(-vis[None, None], 3, stride=1, padding=1)[0, 0]
            if eroded.sum() < 40:
                continue
            # Internal edge strength in HR reference: sharp jumps inside the sprite
            dx = (x[:3, :, 1:] - x[:3, :, :-1]).abs().mean(0)
            dy = (x[:3, 1:, :] - x[:3, :-1, :]).abs().mean(0)
            ex = eroded[:, 1:] * eroded[:, :-1]
            ey = eroded[1:, :] * eroded[:-1, :]
            sharp_frac = (((dx > 0.14).float() * ex).sum() + ((dy > 0.14).float() * ey).sum()) / (ex.sum() + ey.sum()).clamp_min(1.0)
            # Cleanliness: few unique colors (crisp palette, not noisy photo)
            q = (x[:3, x[3] > 0.5].T * 255 + 0.5).clamp(0, 255).to(torch.int64)
            n_col = len(set(((q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]).tolist()))
            if 4 <= n_col <= 14 and 0.12 <= sharp_frac.item() <= 0.65:
                edge_cands.append((sharp_frac.item(), n_col, i))

    # Pick diverse 16 clean internal-edge sprites (avoid >2 from same prefix/folder)
    edge_cands.sort(key=lambda t: (-t[0], t[1]))
    picked_edge = []
    seen_dir = {}
    for sf, nc, idx in edge_cands:
        key = "/".join(vrows[idx]["path"].split("/")[:-1])
        # Also dedup very similar names
        if seen_dir.get(key, 0) >= 2:
            continue
        seen_dir[key] = seen_dir.get(key, 0) + 1
        picked_edge.append(idx)
        if len(picked_edge) >= 16:
            break

    im_ne, im_ve, im_se, im_be, im_ye = [], [], [], [], []
    m_ne, m_ve, m_se, m_be = [], [], [], []
    with torch.no_grad():
        for idx in picked_edge:
            x = lo_v[idx:idx+1].to(device)
            y = hi_v[idx:idx+1].to(device)
            prior = F.interpolate(x, scale_factor=2, mode="nearest")
            permit = net8.permissions([vrows[idx]["path"]], device)
            rv = net8.render(base(x, prior), x, prior, permit, True)
            p62_out = net(x, prior)
            rs = p6.render_p6(p62_out, x, prior, permit, True, 0.0)
            rb = p6.render_p6(p62_out, x, prior, permit, True, 0.35)
            im_ne.append(p6.premul_to_rgba_u8(prior[0]))
            im_ve.append(p6.premul_to_rgba_u8(rv[0]))
            im_se.append(p6.premul_to_rgba_u8(rs[0]))
            im_be.append(p6.premul_to_rgba_u8(rb[0]))
            im_ye.append(p6.premul_to_rgba_u8(y[0]))
            m_ne.append(((prior - y).abs().mean() * 255).item())
            m_ve.append(((rv - y).abs().mean() * 255).item())
            m_se.append(((rs - y).abs().mean() * 255).item())
            m_be.append(((rb - y).abs().mean() * 255).item())

    edge_sheet = "/content/clean_inner_edges.png"
    p6.draw_sheet(
        ["/".join(vrows[i]["path"].split("/")[-2:]) for i in picked_edge],
        ["Nearest 2x", "Frozen V8.1", "P6.2 strict", "P6.2 blend", "Faithful 32x"],
        [[im_ne[k], im_ve[k], im_se[k], im_be[k], im_ye[k]] for k in range(len(picked_edge))],
        [[m_ne[k], m_ve[k], m_se[k], m_be[k], None] for k in range(len(picked_edge))],
        "Clean Internal Edges Comparison (16 diverse sprites, 4-14 colors, sharp internal borders)",
        edge_sheet,
        tile2=False,
    )
    sheets.append(edge_sheet)
    print(
        f"CLEAN INNER EDGES (n={len(picked_edge)}): nearest={sum(m_ne)/len(m_ne):.2f} "
        f"v81={sum(m_ve)/len(m_ve):.2f} strict={sum(m_se)/len(m_se):.2f} blend={sum(m_be)/len(m_be):.2f}",
        flush=True,
    )
    print("ALL INGOTS DONE! SHEETS:", sheets, flush=True)


if __name__ == "__main__":
    main()
