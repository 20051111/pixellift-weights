"""Static V9 study. Use exactly the same render path for all matched controls."""

import json
from collections import defaultdict
import torch
from torch.nn import functional as F
from p4_data import ROOT, net8, record

CONFIG = json.loads((ROOT / "code/v9/p4.json").read_text())


def model(route, variant, device):
    rec = record(route)
    if variant["init"] == "transfer":
        return net8.restore(rec, device)
    return net8.Artist(*rec["size"]).to(device=device, memory_format=torch.channels_last)


def forward(net, x, rows, variant):
    prior = F.interpolate(x, scale_factor=2, mode="nearest")
    if not variant.get("wrap") or not any(r["tile"] for r in rows):
        return net(x, prior), prior
    # Periodically extend only repeatable blocks. Include the full receptive field
    # (detail, head, residual blocks, prediction heads), then crop the central tile.
    ids = torch.tensor([i for i, r in enumerate(rows) if r["tile"]], device=x.device)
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


def objective(pred, x, y, variant, progress):
    cost = net8.loss(pred, x, y, 0, 0, progress)
    if variant.get("axis"):
        # Penalise departures from reference horizontal/vertical transitions
        # where the reference is flat. Avoid smoothing intentional edges.
        logits, _, _, _, pal, _ = pred
        rgb = (logits.softmax(1)[:, None] * pal[:, :3]).sum(2)
        err = []
        for d in [2, 3]:
            flat = y.diff(dim=d).abs().amax(1, keepdim=True) < 1 / 255
            opaque = (F.interpolate(x[:, 3:], scale_factor=2) > 0.999) & (y[:, 3:] > 0.999)
            mask = flat & (opaque.narrow(d, 0, 31) & opaque.narrow(d, 1, 31))
            err.append(
                (rgb.diff(dim=d).abs().mean(1, keepdim=True) * mask).sum() / mask.sum().clamp_min(1)
            )
        cost = cost + variant["axis"] * sum(err) / 2
    if not torch.isfinite(cost) or cost < 0:
        raise ArithmeticError("invalid loss")
    return cost


def sample(data, step, variant, device):
    rows, low, high = data
    rng = torch.Generator().manual_seed(CONFIG["seed"] + step)
    indices = torch.multinomial(
        torch.tensor([float(r["weight"]) for r in rows]), CONFIG["batch"], True, generator=rng
    )
    items = [rows[i] for i in indices.tolist()]
    x, y = low[indices].to(device), high[indices].to(device)
    if variant.get("mirror"):
        flip = (torch.rand(len(items), generator=rng) < 0.5) & torch.tensor(
            [r["tile"] for r in items]
        )
        flip = flip.to(device)[:, None, None, None]
        x, y = [torch.where(flip, t.flip(3), t) for t in (x, y)]
    return items, x, y


def metrics(p, y):
    err = p - y
    step = lambda t, d: t.select(d, 0) - t.select(d, -1)
    return {
        "mae": err.abs().mean((1, 2, 3)) * 255,
        "alpha": err[:, 3].abs().mean((1, 2)) * 255,
        "edge": sum(err.diff(dim=d).abs().mean((1, 2, 3)) for d in [2, 3]) * 127.5,
        "seam": sum(step(err, d).abs().mean((1, 2)) for d in [2, 3]) * 127.5,
        "speckle": (net8.speckle_score(p) - net8.speckle_score(y)).clamp_min(0).mean((1, 2)) * 255,
    }


@torch.no_grad()
def evaluate(net, data, route, variant, device):
    net.eval()
    rows, lo, hi = data
    stats = defaultdict(list)
    for i in range(0, len(rows), CONFIG["batch"]):
        sl = slice(i, i + CONFIG["batch"])
        chunk = rows[sl]
        x, y = lo[sl].to(device), hi[sl].to(device)
        pred, prior = forward(net, x, chunk, variant)
        permit = net8.permissions([r["path"] for r in chunk], device)
        move = route.endswith("-item")
        p = net8.render(pred, x, prior, permit, move)
        if not torch.isfinite(p).all() or not torch.isfinite(pred[0].amax(1)).all():
            raise ArithmeticError("render")
        if ((p[:, 3:] != prior[:, 3:]) & ~(permit & move)).any():
            raise ArithmeticError("locked alpha")
        for k, v in metrics(p, y).items():
            stats[k].extend(v.tolist())
        stats["nearest"].extend(((prior - y).abs().mean((1, 2, 3)) * 255).tolist())

    def avg(ids):
        return {k: sum(v[i] for i in ids) / len(ids) for k, v in stats.items()}

    result = avg(range(len(rows)))
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r["l3"]].append(stats["mae"][i])
    result["family_mae"] = sum(sum(v) / len(v) for v in fam.values()) / len(fam)
    for g in ["A", "B", "tile"]:
        ids = [i for i, r in enumerate(rows) if (r["tile"] if g == "tile" else r["group"] == g)]
        if ids:
            result[g] = dict(count=len(ids), **avg(ids))
    return result, stats["mae"]
