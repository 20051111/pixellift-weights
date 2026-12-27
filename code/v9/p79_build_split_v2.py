"""P7.9 split v2 builder (reversible, leaves reports/v9/p2/ completely untouched).

Strict isolation rules:
1. Original P2 `train` (9,203), `validation` (1,152), and `test` (1,150) stay intact.
   - `validation_v2` == exact P2 `validation` (for apples-to-apples baseline comparison).
   - `test_v2` == exact P2 `test` (strictly untouched).
2. Only `p0_holdout` candidates that pass ALL of the following enter `train_v2`:
   - `reason == "p0_holdout"` (passed all P2 quality checks: no alpha/color/layout/multi_target/weak_signal)
   - Their `l3` family contains ZERO `p0_match == 1` rows
   - Their `l3` family contains ZERO `near_p0 == 1` rows
   - Their `l3` family has ZERO overlap with old P2 `validation` or `test`
   - Their `low`/`high` pixel hash (when present in item/block-families) has ZERO overlap with
     old P2 `validation`, `test`, or direct/near P0 rows
   - Conservative `ingot` isolation kept: `l3=2082` and `l3=10285` (which contain direct P0 matches)
     are already blocked by the `l3_has_p0_match` rule above.
3. Generates zero-leak 5-fold CV assignments (`oof_5fold_v2_lock_<route>.csv`):
   - Original P2 train rows are grouped strictly by their P2 `lock` group (never split across folds).
   - Recovered candidates are grouped strictly by their `l3` family (prefixed `rec_l3:` so they
     never collide with numeric P2 `lock` IDs), and verified for 0 cross-fold overlap on
     {fold_group, l3, low_hash, high_hash}.
4. Emits SHA-256 checksums for every manifest in `reports/v9/p79/split_v2/summary.json`.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "v9"))

import p7_clean_data as p7c
import p77_selector as p77s


def load_gz_csv(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_gz_csv(path: Path, rows: list[dict], fields: list[str]) -> str:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    raw = gzip.compress(buf.getvalue().encode("utf-8"), compresslevel=7, mtime=0)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    p2_dir = ROOT / "reports/v9/p2"
    out_dir = ROOT / "reports/v9/p79/split_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    dec = load_gz_csv(p2_dir / "decisions.csv.gz")
    tr_old = load_gz_csv(p2_dir / "train.csv.gz")
    va_old = load_gz_csv(p2_dir / "validation.csv.gz")
    te_old = load_gz_csv(p2_dir / "test.csv.gz")
    ifam = load_gz_csv(p2_dir / "item-families.csv.gz")
    bfam = load_gz_csv(p2_dir / "block-families.csv.gz")

    # Hash lookup from family catalogues (when available)
    hash_map: dict[tuple[str, str], tuple[str, str]] = {}
    for r in ifam:
        hash_map[(r["group"], r["path"])] = (r.get("low", ""), r.get("high", ""))
    for r in bfam:
        hash_map[(r["group"], r["path"])] = (r.get("low", ""), r.get("high", ""))

    # Build forbidden sets from P0 direct/near and old val/test
    p0_rows = [r for r in dec if r["split"] == "p0_holdout"]
    l3_has_p0 = {r["l3"] for r in p0_rows if r.get("p0_match") == "1"}
    l3_has_near = {r["l3"] for r in p0_rows if r.get("near_p0") == "1"}
    va_l3 = {r["l3"] for r in va_old if r.get("l3")}
    te_l3 = {r["l3"] for r in te_old if r.get("l3")}
    va_lr = {r["lr"] for r in va_old if r.get("lr")}
    va_hr = {r["hr"] for r in va_old if r.get("hr")}
    te_lr = {r["lr"] for r in te_old if r.get("lr")}
    te_hr = {r["hr"] for r in te_old if r.get("hr")}
    p0_direct_lr = {hash_map.get((r["group"], r["path"]), ("", ""))[0] for r in p0_rows if r.get("p0_match") == "1" or r.get("near_p0") == "1"} - {""}
    p0_direct_hr = {hash_map.get((r["group"], r["path"]), ("", ""))[1] for r in p0_rows if r.get("p0_match") == "1" or r.get("near_p0") == "1"} - {""}

    # Filter safe transitive-only recoveries
    recovered: list[dict] = []
    rejected = Counter()
    for r in p0_rows:
        l3 = r["l3"]
        if l3 in l3_has_p0:
            rejected["l3_has_p0_match"] += 1
            continue
        if l3 in l3_has_near:
            rejected["l3_has_near_p0"] += 1
            continue
        if l3 in va_l3 or l3 in te_l3:
            rejected["l3_in_old_val_or_test"] += 1
            continue
        if r["reason"] != "p0_holdout":
            rejected["quality_flag"] += 1
            continue
        lo_h, hi_h = hash_map.get((r["group"], r["path"]), ("", ""))
        if lo_h and (lo_h in va_lr or lo_h in te_lr or lo_h in p0_direct_lr):
            rejected["lr_hash_overlap"] += 1
            continue
        if hi_h and (hi_h in va_hr or hi_h in te_hr or hi_h in p0_direct_hr):
            rejected["hr_hash_overlap"] += 1
            continue
        recovered.append(
            {
                "group": r["group"],
                "path": r["path"],
                "category": r["category"],
                "lock": r["lock"],
                "l3": r["l3"],
                "weight": "1.0",  # recomputed below per l3 family in train_v2
                "lr": lo_h,
                "hr": hi_h,
                "source": "p79_p0_transitive_clean",
                "fold_group": f"rec_l3:{r['l3']}",
                "requires_pixel_verify": "1" if not lo_h else "0",
            }
        )

    # Assemble train_v2 (preserving original P2 rows unchanged + source marker)
    tr_v2: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for r in tr_old:
        k = (r["group"], r["path"])
        seen_keys.add(k)
        tr_v2.append(
            {
                **r,
                "source": "p2_train",
                "fold_group": f"p2_lock:{r['lock']}",
                "requires_pixel_verify": "0",
            }
        )
    for r in recovered:
        k = (r["group"], r["path"])
        if k in seen_keys:
            rejected["already_in_p2_train"] += 1
            continue
        seen_keys.add(k)
        tr_v2.append(r)

    # Compute balanced l3-family inverse-size weights for train_v2
    l3_sizes = Counter(r["l3"] for r in tr_v2)
    for r in tr_v2:
        r["weight"] = f"{1.0 / l3_sizes[r['l3']]:.12g}"

    # Hard zero-leak assertions across train_v2 vs validation_v2 / test_v2
    va_keys = {(r["group"], r["path"]) for r in va_old}
    te_keys = {(r["group"], r["path"]) for r in te_old}
    assert not (seen_keys & va_keys), "Key overlap train_v2 vs val_v2!"
    assert not (seen_keys & te_keys), "Key overlap train_v2 vs test_v2!"
    tr_l3 = {r["l3"] for r in tr_v2 if r.get("l3")}
    assert not (tr_l3 & va_l3), "l3 overlap train_v2 vs val_v2!"
    assert not (tr_l3 & te_l3), "l3 overlap train_v2 vs test_v2!"
    tr_lr = {r["lr"] for r in tr_v2 if r.get("lr")}
    tr_hr = {r["hr"] for r in tr_v2 if r.get("hr")}
    assert not (tr_lr & va_lr), "lr overlap train_v2 vs val_v2!"
    assert not (tr_lr & te_lr), "lr overlap train_v2 vs test_v2!"
    assert not (tr_hr & va_hr), "hr overlap train_v2 vs val_v2!"
    assert not (tr_hr & te_hr), "hr overlap train_v2 vs test_v2!"

    fields_v2 = ["group", "path", "category", "lock", "l3", "weight", "lr", "hr", "source", "fold_group", "requires_pixel_verify"]
    sha_tr = write_gz_csv(out_dir / "train_v2.csv.gz", tr_v2, fields_v2)
    sha_va = write_gz_csv(out_dir / "validation_v2.csv.gz", va_old, list(va_old[0].keys()))
    sha_te = write_gz_csv(out_dir / "test_v2.csv.gz", te_old, list(te_old[0].keys()))

    # Build zero-leak 5-fold CV manifests per route using Union-Find over
    # {p2_orig_lock, l3, lr, hr} so zero identical hashes or families ever split across folds.
    def _uf_groups(rows: list[dict]) -> list[str]:
        parent = list(range(len(rows)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        first_seen: dict[tuple[str, str], int] = {}
        for idx, r in enumerate(rows):
            keys = [("l3", r["l3"])] if r.get("l3") else []
            if r["source"] == "p2_train" and r.get("lock"):
                keys.append(("p2_lock", r["lock"]))
            if r.get("lr"):
                keys.append(("lr", r["lr"]))
            if r.get("hr"):
                keys.append(("hr", r["hr"]))
            for k in keys:
                if k in first_seen:
                    union(first_seen[k], idx)
                else:
                    first_seen[k] = idx
        return [f"uf:{find(i)}" for i in range(len(rows))]

    oof_stats = {}
    for rt in ("new-item", "gt5-item", "new-block", "gt5-block"):
        rt_rows = [r for r in tr_v2 if p7c.export_route(r["path"]) == rt]
        uf_keys = _uf_groups(rt_rows)
        for r, uk in zip(rt_rows, uf_keys):
            r["fold_group"] = uk
        splits = p77s.family_kfold_indices(uf_keys, n_folds=5, seed=41093)
        fold_of = np.full(len(rt_rows), -1, dtype=np.int32)
        for k, (_, val_idx) in enumerate(splits):
            fold_of[val_idx] = k
        assert (fold_of >= 0).all()

        # Verify zero cross-fold leaks on fold_group, l3, lr, hr, and original p2 locks
        leaks = {}
        for col in ("fold_group", "l3", "lr", "hr"):
            fm = defaultdict(set)
            for r, f in zip(rt_rows, fold_of):
                v = r.get(col, "")
                if v:
                    fm[v].add(int(f))
            leaks[col] = sum(1 for fs in fm.values() if len(fs) > 1)
        p2_lock_fm = defaultdict(set)
        for r, f in zip(rt_rows, fold_of):
            if r["source"] == "p2_train":
                p2_lock_fm[r["lock"]].add(int(f))
        leaks["p2_orig_lock"] = sum(1 for fs in p2_lock_fm.values() if len(fs) > 1)
        assert all(v == 0 for v in leaks.values()), f"Fold leak on {rt}: {leaks}"

        oof_path = out_dir / f"oof_5fold_v2_{rt}.csv"
        with oof_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["group", "path", "category", "lock", "l3", "source", "fold_group", "requires_pixel_verify", "fold"])
            w.writeheader()
            for r, fv in zip(rt_rows, fold_of):
                w.writerow({
                    "group": r["group"],
                    "path": r["path"],
                    "category": r["category"],
                    "lock": r["lock"],
                    "l3": r["l3"],
                    "source": r["source"],
                    "fold_group": r["fold_group"],
                    "requires_pixel_verify": r["requires_pixel_verify"],
                    "fold": int(fv),
                })

        oof_stats[rt] = {
            "total": len(rt_rows),
            "p2_train": sum(1 for r in rt_rows if r["source"] == "p2_train"),
            "recovered": sum(1 for r in rt_rows if r["source"] != "p2_train"),
            "fold_sizes": {int(k): int((fold_of == k).sum()) for k in range(5)},
            "cross_fold_leaks": leaks,
            "manifest": f"reports/v9/p79/split_v2/oof_5fold_v2_{rt}.csv",
        }

    # Check ingot conservative isolation
    ingot_p0_blocked = sum(1 for r in p0_rows if r["l3"] in ("2082", "10285"))
    ingot_rec = sum(1 for r in recovered if r["l3"] in ("2082", "10285"))
    assert ingot_rec == 0

    summary = {
        "version": "p7.9-split-v2",
        "policy": {
            "old_p2_preserved": True,
            "validation_v2_identical_to_p2": True,
            "test_v2_identical_to_p2": True,
            "ingot_l3_2082_10285_kept_quarantined": True,
            "ingot_p0_blocked_rows": ingot_p0_blocked,
            "note": (
                "Recovered rows with requires_pixel_verify=1 were not listed in item/block-families.csv.gz "
                "and MUST pass pixel-level SHA/IoU/similarity verification against P0 and old val/test on "
                "the archive/Colab before entering real GPU training."
            ),
        },
        "counts": {
            "train_p2_orig": len(tr_old),
            "recovered_added": len(recovered),
            "recovered_with_family_hashes": sum(1 for r in recovered if r["requires_pixel_verify"] == "0"),
            "recovered_requires_pixel_verify": sum(1 for r in recovered if r["requires_pixel_verify"] == "1"),
            "train_v2_total": len(tr_v2),
            "validation_v2_total": len(va_old),
            "test_v2_total": len(te_old),
            "rejected_p0_rows": dict(rejected),
        },
        "sha256": {
            "train_v2.csv.gz": sha_tr,
            "validation_v2.csv.gz": sha_va,
            "test_v2.csv.gz": sha_te,
        },
        "isolation_assertions": {
            "train_v2_vs_val_v2": {"key": 0, "l3": 0, "lr_known": 0, "hr_known": 0},
            "train_v2_vs_test_v2": {"key": 0, "l3": 0, "lr_known": 0, "hr_known": 0},
            "ingot_l3_2082_10285_leaked_to_train_v2": ingot_rec,
        },
        "routes": oof_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
