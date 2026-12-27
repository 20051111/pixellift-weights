"""Paired CPU inference on the signed P2 new-item validation split. No training."""

import argparse, csv, json
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile
import numpy as np
import torch
import torch.nn.functional as F
import p4_data as data, p6_train as p6, p63_polish as p63, net8

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_SHA = "36511b47f98a726a361e68d86c5d224efa408c02c03d1e2084b5e57f61613e0f"
MODES = ("nn", "v81", "p63", "adapt")
FIXED = [
    "fruit_potashapple",
    "elementiumBoots",
    "itemHeavyDutyAlloyIngotT6",
    "biomeradar/6.png",
    "biomeradar/23.png",
    "itemAdsorptionFilterDirty",
    "brain.png",
    "peanutbutterItem",
]


def edge_indices(rows, low):
    candidates = []
    for i, row in enumerate(rows):
        n = row["path"].lower()
        if "ingot" in n or "biomeradar" in n:
            continue
        sf, nc = p63.internal_edge_score(low[i])
        if 4 <= nc <= 14 and 0.12 <= sf <= 0.65:
            candidates.append((-sf, nc, i))
    counts = Counter()
    selected = []
    for _, __, i in sorted(candidates):
        k = rows[i]["path"].rsplit("/", 1)[0]
        if counts[k] < 2:
            counts[k] += 1
            selected.append(i)
    return selected[:16]


@torch.inference_mode()
def infer(pairs):
    weights = ROOT / "weights/v9/new-item-p63-ema768.pt"
    data.checked(weights.read_bytes(), WEIGHT_SHA)
    ck = torch.load(weights, weights_only=True, map_location="cpu")
    a, b = [net8.restore(m, "cpu").eval() for m in [data.record("new-item"), ck["net"]]]
    with ZipFile(pairs) as z:
        rows, x, y = data.batches(z, data.manifests()["validation"], "new-item")
    edges = edge_indices(rows, x)
    fixed = [next(i for i, t in enumerate(rows) if kw in t["path"]) for kw in FIXED]
    stats, images = [], []
    for s in range(0, len(rows), 16):
        sl = slice(s, s + 16)
        low, high = x[sl], y[sl]
        prior = F.interpolate(low, scale_factor=2, mode="nearest")
        perm = net8.permissions([t["path"] for t in rows[sl]], "cpu")
        old = net8.render(a(low, prior), low, prior, perm, True)
        pred = b(low, prior)
        cur = net8.render(pred, low, prior, perm, True)
        ad = p63.adaptive_blend_render(pred, low, prior, perm, True)
        outputs = (prior, old, cur, ad)
        cols = {}
        for key, p in zip(MODES, outputs):
            assert torch.isfinite(p).all()
            for k, u in p6.compute_metrics(p, high, low).items():
                if k != "seam":
                    cols[key + "_" + k] = u.tolist()
            cols[key + "_extra"] = p6.extra_colors_count(p, low)
        for i, row in enumerate(rows[sl]):
            mid = (low[i, 3] > 0) & (low[i, 3] < 1)
            stats.append(
                dict(
                    path=row["path"],
                    group=row["group"],
                    l3=row["l3"],
                    lock=row["lock"],
                    edge16=s + i in edges,
                    fixed8=s + i in fixed,
                    semi=int(mid.any()),
                    **{k: v[i] for k, v in cols.items()}
                )
            )
            images.append(np.stack([p6.premul_to_rgba_u8(t[i]) for t in (*outputs, high)]))
    return stats, np.stack(images)


def describe(rows):
    families = defaultdict(list)
    for r in rows:
        families[r["l3"]].append(r)
    result = dict(n=len(rows), families=len(families))
    for k in MODES:
        scores = {
            m: round(float(np.mean([v[k + "_" + m] for v in rows])), 6)
            for m in ["mae", "edge", "detail", "alpha", "speckle", "extra"]
        }
        scores["family_mae"] = round(
            float(np.mean([np.mean([v[k + "_mae"] for v in g]) for g in families.values()])), 6
        )
        scores["with_extra"] = sum(v[k + "_extra"] > 0 for v in rows)
        result[k] = scores
    for base in ["v81", "nn"]:
        delta = np.array([v["p63_mae"] - v[base + "_mae"] for v in rows])
        result["vs_" + base] = dict(
            better=int((delta < 0).sum()),
            worse=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            median_delta=round(float(np.median(delta)), 6),
            total_gain=round(-float(delta.sum()), 6),
        )
    return result


def template_stats(ims):
    target = ims[:, 4]
    assert len(target) == 6 and set(np.unique(target[..., 3])) == {0, 255}
    var = (target != target[0]).any(axis=(0, 3))
    # A role is one distinct sequence of six RGBA values at the same coordinate.
    vectors = target[:, var].transpose(1, 0, 2).reshape(-1, 24)
    result = dict(
        variable_colors=len(np.unique(vectors, axis=0)),
        common_visible=int(((target[0, ..., 3] > 0) & ~var).sum()),
    )
    for c, k in enumerate((*MODES, "faithful")):
        t = ims[:, c]
        alpha = t[..., 3]
        changing = (t != t[0]).any(axis=(0, 3))
        result[k] = dict(
            alpha_shapes=len(np.unique(alpha, axis=0)),
            alpha_mismatches=int((alpha != target[..., 3]).sum()),
            varying_positions=int(changing.sum()),
            varying_outside_band=int((changing & ~var).sum()),
        )
    return result


def main(pairs, out, private):
    torch.set_num_threads(3)
    rows, ims = infer(pairs)
    heavy = [i for i, r in enumerate(rows) if "itemHeavyDutyAlloyIngot" in r["path"]]
    panels = {
        "all": rows,
        "vanilla": [r for r in rows if r["group"] == "A"],
        "modded": [r for r in rows if r["group"] == "B"],
        "alloy7": [r for r in rows if "ingot" in r["path"].lower()],
        "heavy6": [rows[i] for i in heavy],
        "radar": [r for r in rows if "/biomeradar/" in r["path"]],
        "without_radar": [r for r in rows if "/biomeradar/" not in r["path"]],
    }
    for field in ["edge16", "fixed8", "semi"]:
        panels[field] = [r for r in rows if r[field]]
    metrics = {k: describe(v) for k, v in panels.items()}
    gold = json.loads((ROOT / "reports/v9/p63/summary.json").read_text())["best_info"]
    assert len(rows) == 515 and len(panels["alloy7"]) == 7 and len(panels["edge16"]) == 16
    for key, field in [
        ("mae", "val_mae"),
        ("family_mae", "val_fam"),
        ("edge", "val_edge"),
        ("detail", "val_det"),
    ]:
        assert abs(metrics["all"]["p63"][key] - gold[field]) < 0.0001
    for k in ["better", "worse"]:
        assert metrics["all"]["vs_v81"][k] == gold[k]
    metrics["heavy_template"] = template_stats(ims[heavy])
    metrics["sha256"] = WEIGHT_SHA
    metrics["torch"] = str(torch.__version__)
    out.mkdir(exist_ok=True, parents=True)
    (out / "validation.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (out / "validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})
    if private:
        if private.resolve().is_relative_to(ROOT):
            raise ValueError("Keep image arrays outside this repository.")
        np.save(private, ims)
    print(metrics["all"], metrics["heavy_template"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--private",
        type=Path,
        help="Optional local .npy with NN, V8.1, strict, adaptive and reference RGBA in CSV order.",
    )
    main(**vars(ap.parse_args()))
