"""P7.9 audit & lock-grouped 5-fold OOF manifest generator (CPU-only, read-only on P2).

Generates:
  1. reports/v9/p79/p79_audit_report.json
     - Exact breakdown of P0 holdout direct vs near vs purely-transitive taint
     - Exact breakdown of l3 families inside p0_holdout that are 100% free of
       direct p0_match, near_p0, and old val/test overlap (safe recovery candidates)
     - Exact recoverable counts for material_series_clean.csv (forms + cross-form mats)
     - Exact GT materialicons audit (train / p0_holdout / lr_only / hr_only)
     - Exact P2 5-fold OOF leak audit: L3-grouped vs LOCK-grouped across all 4 routes
  2. reports/v9/p79/oof_5fold_lock_<route>.csv
     - Deterministic, zero-leak 5-fold CV assignments for existing P2 train.csv.gz
     - Guaranteed 0 cross-fold overlap on {lock, l3, lr, hr}
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"c:\Users\Danil\Desktop\合集\LLM\pixel")
sys.path.insert(0, str(ROOT / "code" / "v9"))

import p7_clean_data as p7c
import p77_selector as p77s


def load_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_lock_5fold(rows: list[dict], n_folds: int = 5, seed: int = 41093) -> tuple[list[dict], dict]:
    """Assign each row to a fold using P2 `lock` group (never splits a lock across folds)."""
    locks = [r["lock"] for r in rows]
    splits = p77s.family_kfold_indices(locks, n_folds=n_folds, seed=seed)
    fold_of = np.full(len(rows), -1, dtype=np.int32)
    for k, (_, val_idx) in enumerate(splits):
        fold_of[val_idx] = k
    assert (fold_of >= 0).all()

    out_rows = []
    for r, f in zip(rows, fold_of):
        out_rows.append(
            {
                "group": r["group"],
                "path": r["path"],
                "category": r["category"],
                "lock": r["lock"],
                "l3": r["l3"],
                "lr": r["lr"],
                "hr": r["hr"],
                "fold": int(f),
            }
        )

    # Verify zero cross-fold leakage on {lock, l3, lr, hr}
    leaks = {}
    for field in ("lock", "l3", "lr", "hr"):
        fmap = defaultdict(set)
        for r, f in zip(rows, fold_of):
            v = r.get(field, "")
            if v:
                fmap[v].add(int(f))
        leaks[field] = sum(1 for fs in fmap.values() if len(fs) > 1)

    fold_sizes = {int(k): int((fold_of == k).sum()) for k in range(n_folds)}
    return out_rows, {"fold_sizes": fold_sizes, "cross_fold_groups": leaks}


def audit_l3_vs_lock_5fold(rows: list[dict], n_folds: int = 5, seed: int = 41093) -> dict:
    splits = p77s.family_kfold_indices([r["l3"] for r in rows], n_folds=n_folds, seed=seed)
    fold_of = np.full(len(rows), -1, dtype=np.int32)
    for k, (_, val_idx) in enumerate(splits):
        fold_of[val_idx] = k
    lock_folds = defaultdict(set)
    lock_counts = Counter()
    for r, f in zip(rows, fold_of):
        lock_folds[r["lock"]].add(int(f))
        lock_counts[r["lock"]] += 1
    cross_locks = [lid for lid, fs in lock_folds.items() if len(fs) > 1]
    return {
        "n_rows": len(rows),
        "n_l3": len({r["l3"] for r in rows}),
        "n_lock": len({r["lock"] for r in rows}),
        "l3_5fold_cross_lock_groups": len(cross_locks),
        "l3_5fold_cross_lock_images": sum(lock_counts[lid] for lid in cross_locks),
    }


def main() -> None:
    dec = load_gz(ROOT / "reports/v9/p2/decisions.csv.gz")
    tr = load_gz(ROOT / "reports/v9/p2/train.csv.gz")
    va = load_gz(ROOT / "reports/v9/p2/validation.csv.gz")
    te = load_gz(ROOT / "reports/v9/p2/test.csv.gz")
    with open(ROOT / "reports/v9/material_series_clean.csv", "r", encoding="utf-8") as f:
        ms = list(csv.DictReader(f))

    dec_map = {(r["group"], r["path"]): r for r in dec}
    va_l3 = {r["l3"] for r in va if r.get("l3")}
    te_l3 = {r["l3"] for r in te if r.get("l3")}
    va_lr = {r["lr"] for r in va if r.get("lr")}
    te_lr = {r["lr"] for r in te if r.get("lr")}
    va_hr = {r["hr"] for r in va if r.get("hr")}
    te_hr = {r["hr"] for r in te if r.get("hr")}

    # --- 1. Audit p0_holdout at the l3-family granularity ---
    p0_rows = [r for r in dec if r["split"] == "p0_holdout"]
    l3_has_p0 = set()
    l3_has_near = set()
    for r in p0_rows:
        if r.get("p0_match") == "1":
            l3_has_p0.add(r["l3"])
        if r.get("near_p0") == "1":
            l3_has_near.add(r["l3"])

    # Candidate l3-clean recovery pool from p0_holdout:
    # MUST pass quality screen (reason == "p0_holdout", i.e. NO alpha/color/layout/multi_target flags!)
    # AND l3 family has ZERO direct p0_match, ZERO near_p0, ZERO old val/test l3 overlap.
    recoverable_clean = []
    blocked_by_reason = Counter()
    blocked_by_l3_taint = Counter()
    for r in p0_rows:
        l3 = r["l3"]
        if l3 in l3_has_p0:
            blocked_by_l3_taint["l3_has_p0_match"] += 1
            continue
        if l3 in l3_has_near:
            blocked_by_l3_taint["l3_has_near_p0"] += 1
            continue
        if l3 in va_l3 or l3 in te_l3:
            blocked_by_l3_taint["l3_in_old_val_or_test"] += 1
            continue
        if r["reason"] != "p0_holdout":
            blocked_by_reason[r["reason"]] += 1
            continue
        recoverable_clean.append(r)

    rec_by_route = Counter(p7c.export_route(r["path"]) for r in recoverable_clean)
    rec_by_cat = Counter(r["category"] for r in recoverable_clean)
    rec_keys = {(r["group"], r["path"]) for r in recoverable_clean}

    # --- 2. Material series recovery analysis ---
    clean_ms = [r for r in ms if r["status"] == "clean"]
    ms_train = [r for r in clean_ms if r["in_p2_train"] == "1"]
    ms_rec = [r for r in clean_ms if (r["group"], r["path"]) in rec_keys]
    ms_train_plus_rec = ms_train + [r for r in ms_rec if r["in_p2_train"] != "1"]

    def mat_stats(rows: list[dict]) -> dict:
        forms_by_mat = defaultdict(set)
        form_cnt = Counter()
        for r in rows:
            forms_by_mat[r["material_id"]].add(r["form"])
            form_cnt[r["form"]] += 1
        return {
            "rows": len(rows),
            "materials": len(forms_by_mat),
            "ge2_forms": sum(1 for s in forms_by_mat.values() if len(s) >= 2),
            "ge3_forms": sum(1 for s in forms_by_mat.values() if len(s) >= 3),
            "ge4_forms": sum(1 for s in forms_by_mat.values() if len(s) >= 4),
            "key_forms": {
                k: form_cnt[k]
                for k in ("ingot", "plate", "stick", "dust", "nugget", "gear", "geargt", "geargtsmall", "block", "ore", "pipe", "screw")
                if form_cnt[k]
            },
        }

    # Also check how many p0_holdout clean materials were ONLY blocked because they share a tainted l3
    ms_tainted_detail = Counter()
    for r in clean_ms:
        d = dec_map.get((r["group"], r["path"]))
        if not d or d["split"] != "p0_holdout":
            continue
        if (r["group"], r["path"]) in rec_keys:
            ms_tainted_detail["recoverable_clean"] += 1
        elif d["l3"] in l3_has_p0:
            ms_tainted_detail["l3_has_p0_match"] += 1
        elif d["l3"] in l3_has_near:
            ms_tainted_detail["l3_has_near_p0"] += 1
        elif d["reason"] != "p0_holdout":
            ms_tainted_detail["quality_flag_" + d["reason"].replace("p0_holdout|", "")] += 1
        else:
            ms_tainted_detail["other"] += 1

    # --- 3. Generate lock-grouped 5-fold OOF manifests ---
    out_dir = ROOT / "reports/v9/p79"
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_report = {}
    for rt in ("new-item", "gt5-item", "new-block", "gt5-block"):
        rt_rows = [r for r in tr if p7c.export_route(r["path"]) == rt]
        l3_audit = audit_l3_vs_lock_5fold(rt_rows)
        fold_rows, lock_verify = build_lock_5fold(rt_rows)
        oof_path = out_dir / f"oof_5fold_lock_{rt}.csv"
        with oof_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["group", "path", "category", "lock", "l3", "lr", "hr", "fold"])
            w.writeheader()
            w.writerows(fold_rows)
        oof_report[rt] = {
            **l3_audit,
            **lock_verify,
            "manifest": f"reports/v9/p79/oof_5fold_lock_{rt}.csv",
        }

    # --- 4. Write recoverable candidate manifest (metadata-only, NOT merged into P2!) ---
    cand_path = out_dir / "p79_p0_transitive_candidates.csv"
    with cand_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "path", "route", "category", "lock", "l3", "role", "machine"])
        w.writeheader()
        for r in sorted(recoverable_clean, key=lambda x: (p7c.export_route(x["path"]), x["l3"], x["path"])):
            w.writerow(
                {
                    "group": r["group"],
                    "path": r["path"],
                    "route": p7c.export_route(r["path"]),
                    "category": r["category"],
                    "lock": r["lock"],
                    "l3": r["l3"],
                    "role": r.get("role", ""),
                    "machine": r.get("machine", ""),
                }
            )

    # --- 5. GT materialicons breakdown ---
    gt_mi = [r for r in dec if "materialicons" in r["path"]]
    gt_mi_rec = [r for r in gt_mi if (r["group"], r["path"]) in rec_keys]

    report = {
        "p0_holdout_audit": {
            "total_p0_holdout": len(p0_rows),
            "direct_p0_match": sum(1 for r in p0_rows if r.get("p0_match") == "1"),
            "near_p0_flagged": sum(1 for r in p0_rows if r.get("near_p0") == "1"),
            "blocked_by_l3_taint": dict(blocked_by_l3_taint),
            "blocked_by_quality_flag_top10": dict(blocked_by_reason.most_common(10)),
            "recoverable_clean_total": len(recoverable_clean),
            "recoverable_by_route": dict(rec_by_route),
            "recoverable_by_category": dict(rec_by_cat),
            "note": (
                "Candidates pass P2 quality checks AND belong to l3 families with ZERO direct p0_match, "
                "ZERO near_p0, and ZERO overlap with old P2 val/test l3. They MUST be re-verified at pixel "
                "level (perceptual/LR-mask/HR-hash vs P0 and old val/test) before creating P7.9 split v2."
            ),
        },
        "material_series_clean": {
            "current_p2_train": mat_stats(ms_train),
            "recoverable_from_p0_transitive": mat_stats(ms_rec),
            "projected_train_plus_recoverable": mat_stats(ms_train_plus_rec),
            "p0_holdout_clean_breakdown": dict(ms_tainted_detail),
        },
        "gt_materialicons": {
            "total": len(gt_mi),
            "by_split": dict(Counter(r["split"] for r in gt_mi)),
            "lr_only": sum(1 for r in gt_mi if r["split"] == "excluded" and r["reason"] == "lr_only"),
            "hr_only": sum(1 for r in gt_mi if r["split"] == "excluded" and r["reason"] == "hr_only"),
            "recoverable_clean_transitive": len(gt_mi_rec),
        },
        "oof_5fold_isolation": oof_report,
    }

    rep_path = out_dir / "p79_audit_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
