"""Create reversible P2 decisions, split indices and template catalogues."""

import csv, gzip, io, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from p1_sources import REF, write, digest
from p2_prepare import readrows
from p2_match import records
from p2_roles import reserved, role, machine, sibling


def table(dest, name, rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(
        out, fieldnames=fields.split(), lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(rows)
    buf = out.getvalue().encode()
    if name.endswith(".gz"):
        buf = gzip.compress(buf, compresslevel=7, mtime=0)
    (dest / name).write_bytes(buf)


def group(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return d


def catalogue(rows):
    out = {}
    for level in ["l1", "l2", "l3"]:
        sets = list(group(rows, level).values())
        many = [g for g in sets if len(g) > 1]
        variants = [g for g in many if len({r["low"] for r in g}) > 1]
        out[level] = dict(
            shared_groups=len(many),
            shared_paths=sum(map(len, many)),
            variant_groups=len(variants),
            variant_paths=sum(map(len, variants)),
        )
    return out


def decisions(rows):
    # Reserve full leakage components, including benchmarks from a different pack.
    reserved_siblings = {sibling(r["path"]) for r in readrows(REF.parent / "p0/cases.csv")}
    banned = set()
    for r in rows:
        if (
            r["p0_match"] == "1"
            or r["near_p0"] == "1"
            or reserved(r["path"])
            or sibling(r["path"]) in reserved_siblings
        ):
            banned.add(r["lock"])
    targets = defaultdict(set)
    for r in rows:
        targets[r["low"]].add(r["high"])
    seen = set()
    for r in rows:
        why = []
        if r["lock"] in banned:
            why.append("p0_holdout")
        if len(targets[r["low"]]) > 1:
            why.append("multiple_targets")
        if r["nearest"] == "1" or r["low"] == r["high"]:
            why.append("nearest")
        if float(r["overlap"]) < 0.65:
            why.append("alpha_review")
        if float(r["color"]) > 0.18:
            why.append("color_review")
        if float(r["corr"]) < 0.40 and float(r["contrast"]) > 0.015:
            why.append("layout_review")
        if float(r["contrast"]) <= 0.015 and float(r["color"]) > 0.09:
            why.append("weak_signal")
        pair = (r["low"], r["high"])
        if not why:
            if pair in seen:
                why.append("duplicate")
            seen.add(pair)
        r["reason"] = "|".join(why) or "pass"
        r["split"] = (
            why[0]
            if why and why[0] in ("p0_holdout", "duplicate")
            else "review" if why else "pending"
        )
        r["weight"] = "0"
    eligible = [r for r in rows if r["split"] == "pending"]
    # Greedy balancing uses counts only, never performance. Preserve entire components.
    strata = Counter((r["group"], r["category"]) for r in eligible)
    targets = {
        k: {t: v * f for t, v in strata.items()}
        for k, f in [("train", 0.8), ("validation", 0.1), ("test", 0.1)]
    }
    placed = {k: Counter() for k in targets}
    packs = group(eligible, "lock")
    for key in sorted(packs, key=lambda k: (-len(packs[k]), digest(("pixel-v9:" + k).encode()))):
        g = packs[key]
        counts = Counter((r["group"], r["category"]) for r in g)

        def cost(split):
            return sum(
                (
                    (placed[split][t] + v - targets[split][t]) ** 2
                    - (placed[split][t] - targets[split][t]) ** 2
                )
                / max(1, targets[split][t])
                for t, v in counts.items()
            )

        tag = min(targets, key=cost)
        placed[tag].update(counts)
        for r in g:
            r["split"] = tag
    sizes = Counter(r["l3"] for r in eligible if r["split"] == "train")
    for r in eligible:
        if r["split"] == "train":
            r["weight"] = f"{1/sizes[r['l3']]:.12g}"
    return eligible


def build(cache, out):
    out.mkdir(exist_ok=True, parents=True)
    allrows = records()
    rows = [r for r in allrows if r["status"] == "static_16"]
    features = readrows(cache / "features.csv")
    for i, (r, f) in enumerate(zip(rows, features, strict=True)):
        if i != int(f["i"]):
            raise ValueError(i)
        r.update(f, role=role(r), machine=machine(r["path"]))
    eligible = decisions(rows)
    add = {(a, n): v for a, n, v in json.loads((cache / "extra.json").read_text())}
    for r in allrows:
        if r["status"] == "static_16":
            continue
        r.update(
            reason=add.get((r["group"], r["path"]), r["status"]),
            split="separate" if r["status"] in ("gui_2x", "animation") else "excluded",
            weight="0",
        )
        if r["p0_match"] == "1":
            r["split"] = "p0_holdout"
    fields = "group path category status split reason weight lock l1 l2 l3 role machine overlap color corr contrast p0_match near_p0"
    table(out, "decisions.csv.gz", allrows, fields)
    for split in ("train", "validation", "test"):
        table(
            out,
            split + ".csv.gz",
            [r for r in rows if r["split"] == split],
            "group path category lock l3 weight lr hr",
        )
    machines = [r for r in allrows if machine(r["path"])]
    for r in machines:
        r["machine"] = machine(r["path"])
    table(
        out,
        "gt-machines.csv",
        sorted(machines, key=lambda r: (r["machine"], r.get("l3", ""), r["path"])),
        fields + " low high",
    )
    gs = group(machines, "machine")
    gt = {
        m: dict(
            status=Counter(x["status"] for x in g),
            templates=catalogue([r for r in g if r["status"] == "static_16"]),
        )
        for m, g in gs.items()
    }
    write(out / "gt-summary.json", gt)
    for cat in ("block", "item"):
        sub = [r for r in rows if r["category"] == cat]
        candidates = [
            r for g in group(sub, "l3").values() if len({t["low"] for t in g}) > 1 for r in g
        ]
        table(
            out,
            cat + "-families.csv.gz",
            sorted(candidates, key=lambda r: (int(r["l3"]), int(r["l2"]), int(r["l1"]), r["path"])),
            fields + " low high",
        )
    summary = dict(
        static=len(rows),
        status=Counter(r["split"] for r in rows),
        all_reasons=Counter(s for r in rows for s in r["reason"].split("|")),
        by_type={k: catalogue([r for r in rows if r["category"] == k]) for k in ("item", "block")},
        split_totals={
            k: Counter(x["group"] + "_" + x["category"] for x in g)
            for k, g in group(eligible, "split").items()
        },
        largest_holdout=max(
            len(g) for g in group([r for r in rows if r["split"] == "p0_holdout"], "lock").values()
        ),
        usable=len(eligible),
        usable_locks=len(group(eligible, "lock")),
        train_templates=len({r["l3"] for r in eligible if r["split"] == "train"}),
        checks=Counter(add.values()),
        p1_rows=len(allrows),
        machine_paths=len(machines),
        machine_static=sum(r["status"] == "static_16" for r in machines),
    )
    write(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
