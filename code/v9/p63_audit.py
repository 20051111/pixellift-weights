"""Reconstruct panel membership and CPU sampling, without fitting or scoring held-out data."""

import argparse, csv, gzip, json, tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import torch
import p4_data as data, p6_train as p6, p61_series as p61, p62_bronze as p62, p63_polish as p63

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/v9"


def key(r):
    return r["group"], r["path"]


def route(path):
    if data.export8.policy(path) != "model":
        return "bypass"
    return data.export8.route(path).replace("java-", "new-")


def panels(src, bronze):
    seen = set()
    ingots = []
    for g, (lo, hi) in data.SOURCES.items():
        with ZipFile(src / lo) as zl, ZipFile(src / hi) as zh:
            for path in sorted(set(zl.namelist()) & set(zh.namelist())):
                low = path.lower()
                if (
                    not low.endswith(".png")
                    or "ingot" not in low
                    or "/item" not in low
                    or any(w in low for w in ("overlay", "mold", "cast", "frame", "gui"))
                ):
                    continue
                _, hl, e1 = p62.load_png_rgba(zl, path, 16)
                _, hh, e2 = p62.load_png_rgba(zh, path, 32)
                if e1 or e2 or (hl, hh) in seen:
                    continue
                seen.add((hl, hh))
                ingots.append((g, path))

    def order(b):
        p = b[1].lower()
        for idx, kw in enumerate(
            [
                "ingot",
                "plate",
                "gear",
                "dust",
                "nugget",
                "stick",
                "rod",
                "sword",
                "pickaxe",
                "axe",
                "chest",
                "casing",
                "frame",
            ]
        ):
            if kw in p:
                return idx, len(p), p
        return 99, len(p), p

    bronze12 = []
    for part, n in [("/item", 10), ("/block", 2)]:
        bronze12.extend(
            b[:2] for b in sorted([b for b in bronze if part in b[1].lower()], key=order)[:n]
        )
    return ingots, bronze12


def audit(src, pairs, out):
    torch.set_num_threads(2)
    ms = data.manifests()
    with gzip.open(REPORT / "p2/decisions.csv.gz", "rt") as f:
        decisions = {key(r): r for r in csv.DictReader(f)}
    with tempfile.TemporaryDirectory() as tmp:
        cleaned = Path(tmp) / "clean.csv"
        _, extra, bronze, _ = p62.clean_material_csv(
            REPORT / "material_series.csv", src, cleaned, ms["train"], ms["validation"]
        )
        assert (
            cleaned.read_text().splitlines()
            == (REPORT / "material_series_clean.csv").read_text().splitlines()
        )
    with ZipFile(pairs) as z:
        rows, lo, hi = data.batches(z, ms["train"], "new-item")
    base = {key(r) for r in rows}
    added = {key(t[0]) for t in extra}
    assert len(base) == 4421 and len(added) == len(extra) == 568 and not base & added
    val = [r for r in ms["validation"] if r["route"] == "new-item"]
    aux = [decisions[k] for k in sorted(added)]
    per_ex = 0.30 * sum(float(r["weight"]) for r in rows) / len(extra)
    for r, _, _ in extra:
        r["weight"] = per_ex
        rows.append(r)
    lo = torch.cat([lo, torch.stack([e[1] for e in extra])])
    hi = torch.cat([hi, torch.stack([e[2] for e in extra])])
    crisp = 0
    for r, x in zip(rows, lo):
        sf, nc = p63.internal_edge_score(x)
        if 4 <= nc <= 14 and 0.12 <= sf <= 0.65:
            r["weight"] = float(r["weight"]) * 1.8
            crisp += 1
    groups = p61.build_same_shape_pairs((rows, lo, hi))
    ids = torch.arange(len(rows))
    main, pair = Counter(), Counter()
    for step in range(1, 769):
        batch, _, _ = p6.sample((rows, ids, ids), step, False, "cpu")
        main.update(key(r) for r in batch)
        picked = p61.sample_pairs((rows, ids, ids), groups, step, "cpu")
        if picked:
            pair.update(key(rows[i]) for i in torch.cat(picked).tolist())

    def pool(k):
        return "base" if k in base else "extra" if k in added else "outside"

    def check(keys):
        return dict(
            count=len(keys),
            p2=Counter(decisions.get(k, {}).get("split", "unknown") for k in keys),
            route=Counter(route(k[1]) for k in keys),
            train_pool=Counter(pool(k) for k in keys),
            main_drawn=sum(k in main for k in keys),
            any_drawn=sum(k in main or k in pair for k in keys),
        )

    ingots, bronze12 = panels(src, bronze)
    assert len(ingots) == 118 and len(bronze12) == 12
    result = dict(
        torch=str(torch.__version__),
        steps=768,
        batch=p6.CONFIG["batch"],
        seed=p6.CONFIG["seed"],
        crisp=crisp,
        pair_groups=len(groups),
        extra=check(sorted(added)),
        p0_match=sum(int(r["p0_match"] or 0) for r in aux),
        near_p0=sum(int(r["near_p0"] or 0) for r in aux),
        extra_draws_by_split={},
        shared_val={},
        ingots=check(ingots),
        bronze=check(bronze12),
    )
    for split in sorted({r["split"] for r in aux}):
        keys = [key(r) for r in aux if r["split"] == split]
        result["extra_draws_by_split"][split] = dict(
            n=len(keys),
            main_unique=sum(k in main for k in keys),
            main_draws=sum(main[k] for k in keys),
            any_unique=sum(k in main or k in pair for k in keys),
        )
    for field in ["path", "lock", "l3"]:
        s = {r[field] for r in aux if r[field]}
        result["shared_val"][field] = sum(r[field] in s for r in val)
    print(json.dumps(result, indent=2))
    out.mkdir(exist_ok=True, parents=True)
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "membership.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "group",
                "path",
                "route",
                "p2",
                "p2_reason",
                "near_p0",
                "p0_match",
                "pool",
                "ingot118",
                "bronze12",
                "cpu_main_draws",
                "cpu_pair_draws",
            ]
        )
        for k in sorted(added | set(ingots) | set(bronze12)):
            d = decisions.get(k, {})
            writer.writerow(
                [
                    *k,
                    route(k[1]),
                    d.get("split"),
                    d.get("reason"),
                    d.get("near_p0"),
                    d.get("p0_match"),
                    pool(k),
                    int(k in ingots),
                    int(k in bronze12),
                    main[k],
                    pair[k],
                ]
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["src", "pairs", "out"]:
        ap.add_argument("--" + name, required=True, type=Path)
    audit(**vars(ap.parse_args()))
