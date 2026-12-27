"""Check exported manifests, all inferred similarity links and GregTech face sharing."""

import sys, csv, gzip, io, json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from zipfile import ZipFile
import numpy as np
from PIL import Image
from p1_sources import write, FB, digest
from p2_match import records
from p2_dataset import table, group
from p2_prepare import readrows


def check(value, label):
    if not value:
        raise ValueError(label)


def readgz(p):
    return list(csv.DictReader(io.StringIO(gzip.decompress(p.read_bytes()).decode())))


def gt(home, out):
    machines = readrows(out / "gt-machines.csv")
    tiers = [r for r in machines if r["machine"] == "tier_face"]
    families = defaultdict(dict)
    for r in tiers:
        _, tier, face = Path(r["path"]).stem.split("_")
        families[tier][face] = r["path"]
    report = []
    with ZipFile(home / "mods.zip") as a, ZipFile(home / FB) as b:
        for k, faces in sorted(families.items()):
            check(set(faces) == {"SIDE", "TOP", "BOTTOM"}, k)
            row = {"tier": k}
            for z, label in ((a, "lr"), (b, "hr")):
                values = set()
                for part, n in sorted(faces.items()):
                    if n not in z.NameToInfo:
                        continue
                    with Image.open(io.BytesIO(z.read(n))) as im:
                        pixels = im.convert("RGBA").tobytes()
                        h = digest(pixels)
                        row[label + "_" + part.lower()] = h
                        values.add((im.size, h))
                row[label + "_distinct"] = len(values)
            report.append(row)
    table(
        out,
        "gt-tier-faces.csv",
        report,
        "tier lr_distinct hr_distinct lr_side lr_top lr_bottom hr_side hr_top hr_bottom",
    )
    return dict(
        paths=len(tiers),
        tiers=len(report),
        shared_inputs=sum(r["lr_distinct"] == 1 for r in report),
        shared_targets=sum(r["hr_distinct"] == 1 for r in report),
    )


def verify(home, out):
    cache = home / "p2"
    src = records()
    rows = readgz(out / "decisions.csv.gz")
    key = lambda r: (r["group"], r["path"])
    check(list(map(key, src)) == list(map(key, rows)), "path order")
    check(len(set(map(key, rows))) == len(rows), "unique keys")
    static = [dict(s, **r) for s, r in zip(src, rows) if r["status"] == "static_16"]
    meta = readrows(cache / "features.csv")
    by_key = {key(r): r for r in static}
    used = set()
    splits = {}
    for split in ("train", "validation", "test"):
        sets = readgz(out / (split + ".csv.gz"))
        for s in sets:
            r = by_key[key(s)]
            check(key(s) not in used and r["split"] == split and r["p0_match"] == "0", key(s))
            check(all(s[k] == r[k] for k in ["lr", "hr", "group", "lock", "l3", "weight"]), key(s))
            used.add(key(s))
        splits[split] = len(sets)
    check(len(used) == sum(r["split"] in splits for r in static), "completeness")
    for r, m in zip(static, meta, strict=True):
        check(r["lock"] == m["lock"], "lock")
        r.update(low=m["low"], high=m["high"])
        if m["near_p0"] == "1" or r["p0_match"] == "1":
            check(r["split"] == "p0_holdout", key(r))
    live = [r for r in static if key(r) in used]
    for field in ("family", "hr_partition", "lock", "l1", "l2", "l3", "low", "high"):
        for k, g in group(static, field).items():
            tags = {r["split"] for r in g if r["split"] in splits or r["split"] == "p0_holdout"}
            check(len(tags) <= 1, field + ":" + k)
    check(len(set(r["low"] for r in live)) == len(live), "duplicate input")
    for g in group([r for r in live if r["split"] == "train"], "l3").values():
        check(abs(sum(float(r["weight"]) for r in g) - 1) < 1e-8, "training weight")
    edges = {(i, j): k for i, j, k in json.loads((cache / "edges.json").read_text())}
    for i, j in edges:
        check(static[i]["lock"] == static[j]["lock"], "matched locks")
    for l in (1, 2, 3):
        groups = defaultdict(list)
        for i, r in enumerate(static):
            groups[r["l" + str(l)]].append(i)
        for ids in groups.values():
            for i, j in combinations(ids, 2):
                check(edges.get((i, j), 4) <= l, "non-clique")
    # Re-read a deterministic sample from both source archives per split.
    checked = Counter()
    with ZipFile(home / "26.4.jar") as a, ZipFile(home / "mods.zip") as b, ZipFile(
        home / FB
    ) as bh, ZipFile(home / "Faithful.32x.-.26.4.zip") as ah:
        for s in splits:
            for cat in ("block", "item"):
                for scope, z, h in [("A", a, ah), ("B", b, bh)]:
                    sub = [
                        r
                        for r in live
                        if r["split"] == s and r["group"] == scope and r["category"] == cat
                    ]
                    for r in sorted(sub, key=lambda r: digest(r["path"].encode()))[:16]:
                        for ar, k, raw in [(z, "low", "lr"), (h, "high", "hr")]:
                            buf = ar.read(r["path"])
                            check(digest(buf) == r[raw], raw)
                            x = np.array(Image.open(io.BytesIO(buf)).convert("RGBA"))
                            x[x[:, :, 3] == 0] = 0
                            check(digest(x.tobytes()) == r[k], k)
                        checked[s] += 1
    summary = json.loads((out / "summary.json").read_text())
    check(summary["usable"] == sum(splits.values()) and len(src) == summary["p1_rows"], "report")
    report = dict(
        splits=splits,
        sample=dict(checked),
        matches=len(edges),
        known_split_collisions=0,
        gt=gt(home, out),
    )
    write(out / "verification.json", report)
    print(report)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
