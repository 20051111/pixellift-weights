"""P6.2: Clean material_series.csv, add clean GT materialicons/custom/named items to training, evaluate bronze series."""

import csv, hashlib, io, json, pathlib, sys, time
from collections import Counter, defaultdict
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
import net8

SEED = 41093


def is_grayscale_rgba(arr):
    vis = arr[..., 3] > 10
    if not vis.any():
        return False
    rgb = arr[vis][:, :3].astype(np.int16)
    diff = np.maximum(np.abs(rgb[:, 0] - rgb[:, 1]), np.abs(rgb[:, 1] - rgb[:, 2]))
    return float(np.percentile(diff, 95)) <= 3.0


def load_png_rgba(zf, path, expect_size):
    raw = zf.read(path)
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "PNG" or getattr(im, "n_frames", 1) != 1:
            return None, None, "non_static_png"
        if im.size != (expect_size, expect_size):
            return None, None, f"bad_size_{im.size[0]}x{im.size[1]}"
        arr = np.array(im.convert("RGBA"))
    if (arr[..., 3] > 10).sum() == 0:
        return None, None, "empty_alpha"
    return arr, hashlib.sha256(raw).hexdigest(), None


def rgba_to_premul(arr):
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    t[:3] *= t[3:]
    return t


def clean_material_csv(raw_csv, src_dir, out_csv, ms_train, ms_val):
    val_paths = {r["path"] for r in ms_val}
    val_lr = {r["lr"] for r in ms_val}
    val_hr = {r["hr"] for r in ms_val}
    train_paths = {r["path"] for r in ms_train}

    sources = {
        "A": (ZipFile(src_dir / "26.4.jar"), ZipFile(src_dir / "Faithful.32x.-.26.4.zip")),
        "B": (ZipFile(src_dir / "mods.zip"), ZipFile(src_dir / "GTNH-Faithful-x32.v2.2.1.zip")),
    }
    raw_rows = list(csv.DictReader(raw_csv.open(encoding="utf-8")))
    clean_rows = []
    reason_counts = Counter()
    extra_train = []  # (row_dict, lr_tensor, hr_tensor)
    bronze_candidates = []

    try:
        for r in raw_rows:
            g, kind, mat_id, form, path = r["group"], r["kind"], r["material_id"], r["form"], r["path"]
            zl, zh = sources[g]
            if form.endswith("_overlay") or "overlay" in path.lower():
                reason = "skip_overlay"
            elif path not in zl.namelist() or path not in zh.namelist():
                reason = "missing_pair"
            else:
                la, hl, e1 = load_png_rgba(zl, path, 16)
                ha, hh, e2 = load_png_rgba(zh, path, 32)
                if e1:
                    reason = f"lr_{e1}"
                elif e2:
                    reason = f"hr_{e2}"
                elif hl in val_lr or hh in val_hr or path in val_paths:
                    reason = "in_val_isolated"
                else:
                    # Simple structural alignment check (nearest upscaled LR vs HR alpha IoU)
                    lm = la[..., 3] > 10
                    hm = ha[..., 3] > 10
                    lm2 = np.repeat(np.repeat(lm, 2, axis=0), 2, axis=1)
                    inter = np.logical_and(lm2, hm).sum()
                    union = np.logical_or(lm2, hm).sum()
                    iou = float(inter / union) if union > 0 else 1.0
                    # For solid/color check, compute color corr / MAE between NN and HR
                    la2 = np.repeat(np.repeat(la, 2, axis=0), 2, axis=1).astype(np.float32)
                    mae_nn = float(np.abs(la2 - ha.astype(np.float32)).mean())
                    if iou < 0.70:
                        reason = "low_alpha_iou"
                    elif mae_nn > 42.0:
                        reason = "likely_redrawn"
                    else:
                        gray_lr = is_grayscale_rgba(la)
                        gray_hr = is_grayscale_rgba(ha)
                        is_item = "/item" in path.lower()
                        is_bronze = "bronze" in path.lower()
                        status = "clean"
                        reason = "ok"
                        clean_rows.append(
                            dict(
                                group=g, kind=kind, material_id=mat_id, form=form, path=path,
                                lr_sha=hl[:16], hr_sha=hh[:16],
                                grayscale=int(gray_lr and gray_hr),
                                alpha_iou=round(iou, 3), mae_nn=round(mae_nn, 2),
                                in_p2_train=int(path in train_paths),
                                is_bronze=int(is_bronze), status=status, reason=reason,
                            )
                        )
                        reason_counts[reason] += 1
                        # Add clean non-bronze items not already in P2 train to P6.2 extra training pool
                        if is_item and not is_bronze and path not in train_paths:
                            extra_train.append((
                                {"group": g, "path": path, "l3": f"mat:{mat_id}", "weight": 0.5, "route": "new-item", "tex_tile": False},
                                rgba_to_premul(la),
                                rgba_to_premul(ha),
                            ))
                        continue
            reason_counts[reason] += 1
            clean_rows.append(
                dict(
                    group=g, kind=kind, material_id=mat_id, form=form, path=path,
                    lr_sha="", hr_sha="", grayscale=0, alpha_iou=0.0, mae_nn=0.0,
                    in_p2_train=int(path in train_paths),
                    is_bronze=int("bronze" in path.lower()), status="excluded", reason=reason,
                )
            )

        # Collect ALL bronze 16x16->32x32 item textures from B (GTNH) and A (vanilla) for visual inspection
        for g, (zl, zh) in sources.items():
            common = sorted(set(zl.namelist()) & set(zh.namelist()))
            for path in common:
                if not path.lower().endswith(".png") or "bronze" not in path.lower():
                    continue
                if "/item" not in path.lower() and "/block" not in path.lower():
                    continue
                la, hl, e1 = load_png_rgba(zl, path, 16)
                ha, hh, e2 = load_png_rgba(zh, path, 32)
                if e1 or e2:
                    continue
                bronze_candidates.append((g, path, rgba_to_premul(la), rgba_to_premul(ha), path in train_paths, path in val_paths))
    finally:
        for zl, zh in sources.values():
            zl.close()
            zh.close()

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clean_rows[0].keys()))
        w.writeheader()
        w.writerows(clean_rows)

    print("CLEAN CSV STATS:", dict(reason_counts), flush=True)
    print("  Clean rows kept:", sum(1 for r in clean_rows if r["status"] == "clean"), flush=True)
    print("  Extra material items added to P6.2 train:", len(extra_train), flush=True)
    print("  Total bronze 16->32 candidates found:", len(bronze_candidates), flush=True)
    return clean_rows, extra_train, bronze_candidates, dict(reason_counts)


def main():
    src_dir = pathlib.Path("/content/p5_src")
    pairs_path = pathlib.Path("/content/p4/pairs.zip")
    out_dir = pathlib.Path("/content/p62_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)

    ms = p4_data.manifests()
    clean_rows, extra_train, bronze_cands, stats = clean_material_csv(
        ROOT / "reports/v9/material_series.csv",
        src_dir,
        pathlib.Path("/content/material_series_clean.csv"),
        ms["train"],
        ms["validation"],
    )

    # Load base P2 new-item train & val
    train_base, val = p6.load_data(pairs_path, "new-item")
    tr_rows, tr_lo, tr_hi = list(train_base[0]), train_base[1], train_base[2]
    # Merge extra clean material items
    if extra_train:
        ex_rows = [e[0] for e in extra_train]
        ex_lo = torch.stack([e[1] for e in extra_train])
        ex_hi = torch.stack([e[2] for e in extra_train])
        # Balance extra items weight gently (~25% of training draws)
        w_base = sum(float(r["weight"]) for r in tr_rows)
        per_ex = (0.30 * w_base) / max(len(ex_rows), 1)
        for r in ex_rows:
            r["weight"] = per_ex
        tr_rows = tr_rows + ex_rows
        tr_lo = torch.cat([tr_lo, ex_lo], dim=0)
        tr_hi = torch.cat([tr_hi, ex_hi], dim=0)
    train_merged = (tr_rows, tr_lo, tr_hi)
    groups = p61.build_same_shape_pairs(train_merged)
    print(f"MERGED new-item train={len(tr_rows)} (added {len(extra_train)}), val={len(val[0])}, same_shape_groups={len(groups)}", flush=True)

    # Train P6.2 (512 steps, cosine lr 3e-5, P6 fine-detail loss + pair consistency)
    torch.manual_seed(SEED)
    base = net8.restore(p4_data.record("new-item"), device)
    ref, ref_each = p6.evaluate(base, val, "new-item", False, 0.0, device)
    net = net8.restore(p4_data.record("new-item"), device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=0.0001)
    steps = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-6)

    best, best_rec, stale, history = None, None, 0, []
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        net.train()
        rows, x, y = p6.sample(train_merged, step, False, device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, False)
        loss = p6.p6_loss(pred, x, y, 0.35, step / steps)
        pp = p61.sample_pairs(train_merged, groups, step, device)
        pl_val = 0.0
        if pp is not None:
            pl = p61.pair_consistency_loss(net, pp[0], pp[1])
            pl_val = pl.item()
            loss = loss + 0.10 * pl
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1:
            print(f"  step=1 loss={loss.item():.4f} pair={pl_val:.4f}", flush=True)
        if step % 64 == 0 or step == steps:
            sc_b, each_b = p6.evaluate(net, val, "new-item", False, 0.35, device)
            sc_s, _ = p6.evaluate(net, val, "new-item", False, 0.0, device)
            sc_b.update(
                step=step, strict_fam=sc_s["family_mae"], strict_mae=sc_s["mae"],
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
                f"edge={sc_b['edge']:.4f} det={sc_b['detail']:.4f} (strict={sc_s['family_mae']:.4f}) "
                f"+{sc_b['better']}/-{sc_b['worse']} ({sc_b['elapsed']}s)",
                flush=True,
            )
            if stale >= 4:
                print(f"  early stop at step {step}", flush=True)
                break

    torch.save(dict(score=best, net=best_rec), out_dir / "best.pt")

    # Render Bronze Series Visual Comparison!
    p62_net = net8.restore(best_rec, device).eval()
    base.eval()
    # Select diverse bronze items (prefer items first, then interesting blocks; avoid duplicates)
    bronze_items = [b for b in bronze_cands if "/item" in b[1].lower()]
    bronze_blocks = [b for b in bronze_cands if "/block" in b[1].lower()]
    # Pick up to 12 diverse bronze textures (prioritize ingot, plate, gear, dust, tool, sword, pickaxe, etc.)
    def priority(b):
        p = b[1].lower()
        for idx, kw in enumerate(["ingot", "plate", "gear", "dust", "nugget", "stick", "rod", "sword", "pickaxe", "axe", "chest", "casing", "frame"]):
            if kw in p:
                return (idx, len(p), p)
        return (99, len(p), p)
    bronze_items.sort(key=priority)
    bronze_blocks.sort(key=priority)
    picked = bronze_items[:10] + bronze_blocks[:2]
    print(f"BRONZE VISUAL PICK ({len(picked)}/{len(bronze_cands)}):")
    for b in picked:
        print(f"  [{b[0]}] {b[1]} (p2_tr={b[4]}, p2_va={b[5]})")

    im_nn, im_v81, im_s, im_b, im_rf = [], [], [], [], []
    m_nn, m_v81, m_s, m_b = [], [], [], []
    with torch.no_grad():
        for g, path, x1, y1, _, _ in picked:
            x = x1[None].to(device)
            y = y1[None].to(device)
            prior = F.interpolate(x, scale_factor=2, mode="nearest")
            permit = net8.permissions([path], device)
            move = "/item" in path.lower()
            r_v81 = net8.render(base(x, prior), x, prior, permit, move)
            pred_62 = p62_net(x, prior)
            r_s = p6.render_p6(pred_62, x, prior, permit, move, 0.0)
            r_b = p6.render_p6(pred_62, x, prior, permit, move, 0.35)

            im_nn.append(p6.premul_to_rgba_u8(prior[0]))
            im_v81.append(p6.premul_to_rgba_u8(r_v81[0]))
            im_s.append(p6.premul_to_rgba_u8(r_s[0]))
            im_b.append(p6.premul_to_rgba_u8(r_b[0]))
            im_rf.append(p6.premul_to_rgba_u8(y[0]))

            m_nn.append(((prior - y).abs().mean() * 255).item())
            m_v81.append(((r_v81 - y).abs().mean() * 255).item())
            m_s.append(((r_s - y).abs().mean() * 255).item())
            m_b.append(((r_b - y).abs().mean() * 255).item())

    p6.draw_sheet(
        ["/".join(b[1].split("/")[-2:]) for b in picked],
        ["Nearest 2x", "Frozen V8.1", "P6.2 strict", "P6.2 blend", "Faithful 32x"],
        [[im_nn[i], im_v81[i], im_s[i], im_b[i], im_rf[i]] for i in range(len(picked))],
        [[m_nn[i], m_v81[i], m_s[i], m_b[i], None] for i in range(len(picked))],
        "PixelLift V9 P6.2: Bronze Series Comparison (After Cleaning material_series.csv)",
        "/content/p62_compare_bronze.png",
        tile2=False,
    )

    summary = dict(
        clean_stats=stats,
        extra_train_count=len(extra_train),
        bronze_total=len(bronze_cands),
        bronze_picked=[b[1] for b in picked],
        bronze_mae=dict(
            nearest=round(sum(m_nn)/len(m_nn), 4) if m_nn else 0,
            v81=round(sum(m_v81)/len(m_v81), 4) if m_v81 else 0,
            p62_strict=round(sum(m_s)/len(m_s), 4) if m_s else 0,
            p62_blend=round(sum(m_b)/len(m_b), 4) if m_b else 0,
        ),
        baseline=ref,
        best=best,
        history=history,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("P6.2 ALL DONE!", json.dumps(summary["bronze_mae"]), flush=True)


if __name__ == "__main__":
    main()
