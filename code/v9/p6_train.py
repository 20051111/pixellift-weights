"""P6 training and visual evaluation: finer texture detail, softer transitions, textured tile validation."""

import json, math, pathlib, re, sys, time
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
import net8

CONFIG = json.loads((ROOT / "code/v9/p6.json").read_text(encoding="utf-8"))
LW = CONFIG["loss_weights"]


def is_textured_tile(row, lr_tensor_1):
    """Expand tileable validation beyond solid concrete to textured blocks."""
    path = row["path"].lower()
    if not path.startswith("assets/minecraft/textures/block/"):
        return False
    if "concrete" in path or "glass" in path or "pane" in path or "banner" in path:
        return False
    if (lr_tensor_1[3] < 0.999).any():
        return False
    # Require meaningful internal texture variance (exclude flat solid colors)
    std = lr_tensor_1[:3].std().item()
    return std > 0.035


def forward_wrap(net, x, rows, wrap):
    prior = F.interpolate(x, scale_factor=2, mode="nearest")
    if not wrap or not any(r.get("tex_tile") for r in rows):
        return net(x, prior), prior
    ids = torch.tensor([i for i, r in enumerate(rows) if r.get("tex_tile")], device=x.device)
    halo = 2 * len(net.core.blocks) + 4
    p = torch.arange(-halo, 16 + halo, device=x.device) % 16
    xx = x[ids].index_select(2, p).index_select(3, p)
    out = net(xx, F.interpolate(xx, scale_factor=2, mode="nearest"))
    crop = []
    for i, t in enumerate(out):
        s = halo if i == 1 else 2 * halo
        crop.append(t[..., s:-s, s:-s])
    if len(ids) == len(rows):
        return tuple(crop), prior
    base = net(x, prior)
    return tuple(t.index_copy(0, ids, c) for t, c in zip(base, crop)), prior


def render_p6(pred, x, prior, permit, move, blend):
    """Render using strict discrete V8.1 render, optionally blended with soft palette expectation."""
    hard = net8.render(pred, x, prior, permit, move)
    if blend <= 0:
        return hard
    logits, _, _, _, pal, _ = pred
    # Soft RGB expectation within the exact same legal 3x3 local palette
    probs = logits.softmax(1)[:, None]
    soft_rgb = (probs * pal[:, :3]).sum(2).clamp(0, 1)
    a = hard[:, 3:]
    # Preserve exact hard alpha; blend RGB softly only where visible
    mixed_rgb = (1.0 - blend) * hard[:, :3] + blend * (soft_rgb * a)
    out = torch.cat([mixed_rgb, a], dim=1)
    return torch.where(a > 0.001, out, torch.zeros_like(out))


def p6_loss(pred, x, y, blend=0.0, progress=0.5):
    logits, joint, alpha, raw, pal, allowed = pred
    temp = 1.10 - 0.25 * progress
    py = y[:, 3:]

    # Exact multi-positive cross-entropy restricted strictly to allowed candidates (guaranteed >= 0).
    distance = (pal[:, :3] - y[:, :3, None]).abs().mean(1).masked_fill(~allowed, 4.0)
    best = distance.amin(1, keepdim=True)
    match = (distance <= best + 1 / 255) & allowed
    visible = (py[:, 0] > 0.999) & match.any(1)
    weights = visible.float() * torch.exp(-3 * best[:, 0].clamp(0, 4.0))
    logp = F.log_softmax(logits, dim=1)
    safe_match = torch.where(visible[:, None], match, allowed)
    pos_logp = logp.masked_fill(~safe_match, -torch.inf).logsumexp(1)
    ce = (-pos_logp).clamp_min(0.0)
    colour = (weights * ce).sum() / weights.sum().clamp_min(1.0)

    prob = F.softmax(logits / temp, dim=1)
    soft = (prob[:, None] * pal[:, :3]).sum(2)
    hard = pal[:, :3].gather(2, logits.argmax(1)[:, None, None].expand(-1, 3, 1, -1, -1)).squeeze(2)
    # In blend mode, train closer to soft palette expectation so gradients favor smooth transitions
    ste_mix = (1.0 - blend) * (0.20 + 0.45 * progress) if blend > 0 else (0.20 + 0.45 * progress)
    rgb = soft + (hard - soft).detach() * ste_mix

    mask = F.pixel_shuffle(torch.einsum("bkhw,kc->bchw", joint.softmax(1), net8.bits(x)), 2)
    binary = (
        ((x[:, 3:] < 0.001) | (x[:, 3:] > 0.999)).all((2, 3), keepdim=True)
        & ((py < 0.001) | (py > 0.999)).all((2, 3), keepdim=True)
    )
    a = torch.where(binary, mask, F.interpolate(x[:, 3:], scale_factor=2))
    p = torch.cat([torch.where(binary, rgb * a, rgb), a], 1)

    ids = net8.layout_ids(py)
    moving = ((ids != 0) & (ids != 15)).float()
    shape = (F.cross_entropy(joint, ids, reduction="none") * (1 + 4 * moving) * binary[:, 0]).mean()
    shape = shape + 0.25 * (F.binary_cross_entropy_with_logits(alpha, py, reduction="none") * binary).mean()

    dy = net8.residual(y)
    place = ((net8.residual(p) - dy).abs() * (1 + 2 * (dy.abs().amax(2, keepdim=True) > 0.035))).mean()
    err = p - y
    edge = (err.diff(dim=2).abs().mean() + err.diff(dim=3).abs().mean()) * 0.5
    detail = (net8.sharpness(p) - net8.sharpness(y)).abs().mean()
    anti_dot = F.relu(net8.speckle_score(p) - net8.speckle_score(y) - LW["anti_dot_tol"]).mean()
    cycle = (F.avg_pool2d(p, 2) - x).abs().mean()
    anchor = (raw - y).abs().mean()

    cost = (
        LW["colour"] * colour
        + LW["shape"] * shape
        + LW["err"] * err.abs().mean()
        + LW["place"] * place
        + LW["edge"] * edge
        + LW["detail"] * detail
        + LW["anti_dot"] * anti_dot
        + LW["cycle"] * cycle
        + LW["anchor"] * anchor
    )
    if not torch.isfinite(cost) or cost < 0:
        raise ArithmeticError(f"invalid p6 loss: {cost.item()}")
    return cost


def extra_colors_count(pred_t, lr_t):
    # Count distinct quantized RGB colors in pred not present in LR (visible pixels)
    out = []
    for p, l in zip(pred_t, lr_t):
        pm = p[3] > 0.01
        lm = l[3] > 0.01
        if not pm.any():
            out.append(0.0)
            continue
        def pack(t, m):
            a = t[3:].clamp_min(1e-4)
            rgb = (t[:3] / a).clamp(0, 1)
            q = (rgb[:, m].T * 255.0 + 0.5).clamp(0, 255).to(torch.int64)
            return set(((q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]).tolist())
        cp = pack(p, pm)
        cl = pack(l, lm) if lm.any() else set()
        out.append(float(len(cp - cl)))
    return out


def compute_metrics(p, y, x):
    err = p - y
    step = lambda t, d: t.select(d, 0) - t.select(d, -1)
    return {
        "mae": err.abs().mean((1, 2, 3)) * 255,
        "alpha": err[:, 3].abs().mean((1, 2)) * 255,
        "edge": sum(err.diff(dim=d).abs().mean((1, 2, 3)) for d in [2, 3]) * 127.5,
        "detail": (net8.sharpness(p) - net8.sharpness(y)).abs().mean((1, 2, 3)) * 255,
        "seam": sum(step(err, d).abs().mean((1, 2)) for d in [2, 3]) * 127.5,
        "speckle": (net8.speckle_score(p) - net8.speckle_score(y)).clamp_min(0).mean((1, 2)) * 255,
    }


@torch.no_grad()
def evaluate(net, data, route, wrap, blend, device):
    net.eval()
    rows, lo, hi = data
    stats = defaultdict(list)
    for i in range(0, len(rows), CONFIG["batch"]):
        sl = slice(i, i + CONFIG["batch"])
        chunk = rows[sl]
        x, y = lo[sl].to(device), hi[sl].to(device)
        pred, prior = forward_wrap(net, x, chunk, wrap)
        permit = net8.permissions([r["path"] for r in chunk], device)
        move = route.endswith("-item")
        p = render_p6(pred, x, prior, permit, move, blend)
        if not torch.isfinite(p).all():
            raise ArithmeticError("non-finite render")
        for k, v in compute_metrics(p, y, x).items():
            stats[k].extend(v.tolist())
        stats["nearest"].extend(((prior - y).abs().mean((1, 2, 3)) * 255).tolist())
        stats["extra_colors"].extend(extra_colors_count(p, x))

    def avg(ids):
        return {k: sum(v[i] for i in ids) / len(ids) for k, v in stats.items()}

    result = avg(range(len(rows)))
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r["l3"]].append(stats["mae"][i])
    result["family_mae"] = sum(sum(v) / len(v) for v in fam.values()) / len(fam)
    for g in ["A", "B", "tex_tile"]:
        ids = [i for i, r in enumerate(rows) if (r.get("tex_tile") if g == "tex_tile" else r["group"] == g)]
        if ids:
            result[g] = dict(count=len(ids), **avg(ids))
    return result, stats["mae"]


def load_data(pairs_path, route):
    with ZipFile(pairs_path) as z:
        ms = p4_data.manifests()
        train = p4_data.batches(z, ms["train"], route)
        val = p4_data.batches(z, ms["validation"], route)
    for rows, lo, _ in (train, val):
        for r, x in zip(rows, lo):
            r["tex_tile"] = is_textured_tile(r, x)
    return train, val


def sample(data, step, mirror, device):
    rows, low, high = data
    rng = torch.Generator().manual_seed(CONFIG["seed"] + step)
    weights = torch.tensor([float(r["weight"]) for r in rows])
    indices = torch.multinomial(weights, CONFIG["batch"], True, generator=rng)
    items = [rows[i] for i in indices.tolist()]
    x, y = low[indices].to(device), high[indices].to(device)
    if mirror:
        flip = (torch.rand(len(items), generator=rng) < 0.5) & torch.tensor(
            [bool(r.get("tex_tile")) for r in items]
        )
        flip = flip.to(device)[:, None, None, None]
        x, y = [torch.where(flip, t.flip(3), t) for t in (x, y)]
    return items, x, y


def checker(w, h, cell=8):
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.indices((h, w))
    mask = ((yy // cell) + (xx // cell)) % 2 == 0
    bg[mask] = (232, 232, 236)
    bg[~mask] = (204, 204, 212)
    return bg


def premul_to_rgba_u8(t):
    a = t[3:].clamp(0, 1)
    rgb = (t[:3] / a.clamp_min(1e-6)).clamp(0, 1)
    rgb = torch.where(a > 0.001, rgb, torch.zeros_like(rgb))
    rgba = torch.cat([rgb, a], 0).permute(1, 2, 0).cpu().numpy()
    return (rgba * 255.0 + 0.5).astype(np.uint8)


def composite_scale(rgba, scale=5, tile2=False):
    if tile2:
        rgba = np.tile(rgba, (2, 2, 1))
        scale = 3
    im = Image.fromarray(rgba, "RGBA").resize((rgba.shape[1] * scale, rgba.shape[0] * scale), Image.NEAREST)
    bg = Image.fromarray(checker(im.width, im.height, cell=scale * 2), "RGB")
    bg.paste(im, (0, 0), im)
    return bg


@torch.no_grad()
def predict_all(net, data, route, wrap, blend, device):
    net.eval()
    rows, lo, hi = data
    ims, maes = [], []
    for i in range(0, len(rows), CONFIG["batch"]):
        sl = slice(i, i + CONFIG["batch"])
        chunk = rows[sl]
        x, y = lo[sl].to(device), hi[sl].to(device)
        pred, prior = forward_wrap(net, x, chunk, wrap)
        permit = net8.permissions([r["path"] for r in chunk], device)
        move = route.endswith("-item")
        p = render_p6(pred, x, prior, permit, move, blend)
        m = ((p - y).abs().mean((1, 2, 3)) * 255).cpu().tolist()
        for j in range(len(chunk)):
            ims.append(premul_to_rgba_u8(p[j]))
            maes.append(m[j])
    return ims, maes


def draw_sheet(rows, col_names, col_ims, col_maes, title, dest, tile2=False):
    font = ImageFont.load_default()
    scale = 3 if tile2 else 5
    cell = 64 * 3 if tile2 else 32 * 5
    pad = 14
    label_w = 270
    header_h = 56
    row_h = cell + pad + 18
    W = label_w + len(col_names) * (cell + pad) + pad
    H = header_h + len(rows) * row_h + pad
    canvas = Image.new("RGB", (W, H), (28, 30, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), title, fill=(240, 244, 250), font=font)
    for c, lbl in enumerate(col_names):
        draw.text((label_w + c * (cell + pad) + 4, 34), lbl, fill=(190, 200, 218), font=font)
    for idx, (label, im_list, mae_list) in enumerate(zip(rows, col_ims, col_maes)):
        y0 = header_h + idx * row_h
        short = label if len(label) <= 34 else "..." + label[-31:]
        draw.text((pad, y0 + 8), short, fill=(235, 238, 245), font=font)
        base_m = mae_list[1]
        for c, (cname, m) in enumerate(zip(col_names, mae_list)):
            if m is None:
                continue
            delta = "" if c < 2 else f" ({m - base_m:+.2f})"
            color = (190, 200, 215) if c < 2 else ((110, 231, 160) if m < base_m - 0.05 else ((250, 130, 130) if m > base_m + 0.05 else (200, 205, 215)))
            draw.text((pad, y0 + 28 + c * 17), f"{cname[:10]:10s}: {m:5.2f}{delta}", fill=color, font=font)
        for c, rgba in enumerate(im_list):
            canvas.paste(composite_scale(rgba, scale=scale, tile2=tile2), (label_w + c * (cell + pad), y0))
    canvas.save(dest)
    print("SAVED SHEET:", dest, canvas.size, flush=True)


def run_all(pairs_path, out_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU required")
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cache = {}
    best_nets = {}
    summary = {}

    for spec in CONFIG["runs"]:
        name = spec["name"]
        route = spec["route"]
        print(f"\n=== P6 RUN: {name} (route={route}, steps={spec['steps']}, lr={spec['lr']}, blend={spec['blend']}, wrap={spec['wrap']}) ===", flush=True)
        if route not in data_cache:
            data_cache[route] = load_data(pairs_path, route)
        train, val = data_cache[route]
        print(f"  train={len(train[0])}, val={len(val[0])}, tex_tile_train={sum(r['tex_tile'] for r in train[0])}, tex_tile_val={sum(r['tex_tile'] for r in val[0])}", flush=True)

        torch.manual_seed(CONFIG["seed"])
        base = net8.restore(p4_data.record(route), device)
        ref, ref_each = evaluate(base, val, route, False, 0.0, device)
        print(f"  frozen V8.1: fam={ref['family_mae']:.4f}, mae={ref['mae']:.4f}, edge={ref['edge']:.4f}, detail={ref['detail']:.4f}, colors={ref['extra_colors']:.2f}", flush=True)

        if spec["init"] == "v8.1":
            net = net8.restore(p4_data.record(route), device)
        else:
            src_name = spec["init"].split(":", 1)[1]
            net = net8.restore(best_nets[src_name], device)
        del base

        opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=CONFIG["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec["steps"], eta_min=spec["lr"] * 0.1)

        history, best, stale = [], None, 0
        run_dir = out_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        for step in range(1, spec["steps"] + 1):
            net.train()
            rows, x, y = sample(train, step, spec["mirror"], device)
            opt.zero_grad(set_to_none=True)
            pred, _ = forward_wrap(net, x, rows, spec["wrap"])
            loss = p6_loss(pred, x, y, spec["blend"], step / spec["steps"])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), CONFIG["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()

            if step == 1 or step % spec["interval"] == 0 or step == spec["steps"]:
                if step == 1:
                    print(f"  step=1 loss={loss.item():.4f} grad={grad.item():.4f}", flush=True)
                    continue
                score, each = evaluate(net, val, route, spec["wrap"], spec["blend"], device)
                score.update(
                    step=step,
                    lr=sched.get_last_lr()[0],
                    loss=round(loss.item(), 4),
                    elapsed=round(time.monotonic() - t0, 1),
                    better=sum(a < b for a, b in zip(each, ref_each)),
                    worse=sum(a > b for a, b in zip(each, ref_each)),
                )
                history.append(score)
                # Selection metric: family_mae weighted with edge smoothness
                sel_score = score["family_mae"]
                if best is None or sel_score < best["family_mae"]:
                    best = score
                    best_nets[name] = net.record()
                    torch.save(dict(spec=spec, score=score, net=best_nets[name]), run_dir / "best.pt")
                    stale = 0
                else:
                    stale += 1
                print(
                    f"  val@{step:4d}: fam={score['family_mae']:.4f} mae={score['mae']:.4f} "
                    f"edge={score['edge']:.4f} det={score['detail']:.4f} col={score['extra_colors']:.2f} "
                    f"+{score['better']}/-{score['worse']} ({score['elapsed']}s)",
                    flush=True,
                )
                if stale >= spec["patience"]:
                    print(f"  early stop at step {step}", flush=True)
                    break

        report = dict(spec=spec, train=len(train[0]), val=len(val[0]), baseline=ref, best=best, history=history)
        (run_dir / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        summary[name] = {
            "route": route,
            "train": len(train[0]),
            "val": len(val[0]),
            "blend": spec["blend"],
            "wrap": spec["wrap"],
            "base_fam": round(ref["family_mae"], 4),
            "base_mae": round(ref["mae"], 4),
            "base_edge": round(ref["edge"], 4),
            "base_detail": round(ref["detail"], 4),
            "base_speckle": round(ref["speckle"], 4),
            "base_colors": round(ref["extra_colors"], 2),
            "base_A": ref.get("A"),
            "base_B": ref.get("B"),
            "base_tex_tile": ref.get("tex_tile"),
            "best_step": best["step"],
            "best_fam": round(best["family_mae"], 4),
            "best_mae": round(best["mae"], 4),
            "best_edge": round(best["edge"], 4),
            "best_detail": round(best["detail"], 4),
            "best_speckle": round(best["speckle"], 4),
            "best_colors": round(best["extra_colors"], 2),
            "better": best["better"],
            "worse": best["worse"],
            "best_A": best.get("A"),
            "best_B": best.get("B"),
            "best_tex_tile": best.get("tex_tile"),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== GENERATING P6 VISUAL COMPARISON SHEETS ===", flush=True)

    # 1. new-item comparison sheet (fixed tricky items + top improvements)
    _, val_item = data_cache["new-item"]
    vrows_i, lo_i, hi_i = val_item
    base_i = net8.restore(p4_data.record("new-item"), device)
    s_i = net8.restore(best_nets["new-item_strict"], device)
    b_i = net8.restore(best_nets["new-item_blend"], device)
    im_nn = [premul_to_rgba_u8(F.interpolate(x[None], scale_factor=2, mode="nearest")[0]) for x in lo_i]
    im_rf = [premul_to_rgba_u8(y) for y in hi_i]
    mae_nn = [((F.interpolate(x[None], scale_factor=2, mode="nearest")[0] - y).abs().mean() * 255).item() for x, y in zip(lo_i, hi_i)]
    im_base, mae_base = predict_all(base_i, val_item, "new-item", False, 0.0, device)
    im_s, mae_s = predict_all(s_i, val_item, "new-item", False, 0.0, device)
    im_b, mae_b = predict_all(b_i, val_item, "new-item", False, 0.35, device)

    want_keys = ["fruit_potashapple", "elementiumBoots", "itemHeavyDutyAlloyIngotT6", "biomeradar/6.png", "biomeradar/23.png"]
    sel = []
    for kw in want_keys:
        for idx, r in enumerate(vrows_i):
            if kw in r["path"] and idx not in sel:
                sel.append(idx)
                break
    # Add 3 more top improvements excluding biomeradar
    deltas = [(mae_b[idx] - mae_base[idx], idx) for idx, r in enumerate(vrows_i) if "biomeradar" not in r["path"] and idx not in sel]
    for _, idx in sorted(deltas)[:3]:
        sel.append(idx)

    draw_sheet(
        ["/".join(vrows_i[i]["path"].split("/")[-2:]) for i in sel],
        ["Nearest 2x", "Frozen V8.1", "P6 strict", "P6 blend", "Faithful 32x"],
        [[im_nn[i], im_base[i], im_s[i], im_b[i], im_rf[i]] for i in sel],
        [[mae_nn[i], mae_base[i], mae_s[i], mae_b[i], None] for i in sel],
        "PixelLift V9 P6 Compare: new-item (fixed hard/smooth/metal + top 3 non-radar improved)",
        "/content/p6_compare_items.png",
        tile2=False,
    )

    # 2. new-block textured tile comparison sheet (8 textured tileable blocks, 2x2 tiled!)
    _, val_blk = data_cache["new-block"]
    vrows_b, lo_b, hi_b = val_blk
    base_b = net8.restore(p4_data.record("new-block"), device)
    w_b = net8.restore(best_nets["new-block_wrap"], device)
    wb_b = net8.restore(best_nets["new-block_wrap_blend"], device)
    im_nn_b = [premul_to_rgba_u8(F.interpolate(x[None], scale_factor=2, mode="nearest")[0]) for x in lo_b]
    im_rf_b = [premul_to_rgba_u8(y) for y in hi_b]
    mae_nn_b = [((F.interpolate(x[None], scale_factor=2, mode="nearest")[0] - y).abs().mean() * 255).item() for x, y in zip(lo_b, hi_b)]
    im_base_b, mae_base_b = predict_all(base_b, val_blk, "new-block", False, 0.0, device)
    im_w, mae_w = predict_all(w_b, val_blk, "new-block", True, 0.0, device)
    im_wb, mae_wb = predict_all(wb_b, val_blk, "new-block", True, 0.25, device)

    tex_ids = [i for i, r in enumerate(vrows_b) if r["tex_tile"]]
    tex_ids.sort(key=lambda i: mae_wb[i] - mae_base_b[i])
    pick_b = tex_ids[:4] + tex_ids[-2:] if len(tex_ids) >= 6 else tex_ids
    draw_sheet(
        ["/".join(vrows_b[i]["path"].split("/")[-2:]) for i in pick_b],
        ["Nearest 2x", "Frozen V8.1", "P6 wrap", "P6 wrap+bl", "Faithful 32x"],
        [[im_nn_b[i], im_base_b[i], im_w[i], im_wb[i], im_rf_b[i]] for i in pick_b],
        [[mae_nn_b[i], mae_base_b[i], mae_w[i], mae_wb[i], None] for i in pick_b],
        "PixelLift V9 P6 Compare: new-block textured tiles (2x2 tiled for seams & texture)",
        "/content/p6_compare_blocks.png",
        tile2=True,
    )

    print("P6 ALL DONE!", flush=True)


if __name__ == "__main__":
    run_all(pathlib.Path("/content/p4/pairs.zip"), pathlib.Path("/content/p6_results"))
