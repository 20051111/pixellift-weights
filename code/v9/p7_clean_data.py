"""P7 strict data isolation and route-separated manifest loader.

Replaces the unguarded `p62_bronze.clean_material_csv` extra-pool path which
accidentally admitted 568 items outside the P2 train allowlist (including 7 P2
test items, 459 p0_holdout items, and 525 gt5-item items into new-item).

Hard guarantees:
1. Training items MUST exist in P2 `train.csv.gz` (verified SHA-256).
2. Validation items MUST exist in P2 `validation.csv.gz` (verified SHA-256).
3. If `decisions.csv.gz` is present, any entry with split != "train" is rejected
   from training (blocks test, p0_holdout, excluded, separate, review, duplicate).
4. Zero overlap across {lock, l3, lr, hr, path} between train and validation.
5. Strict 4-route separation: new-item, gt5-item, new-block, gt5-block.
6. No val/test HR targets are ever exposed to template fitting or selection.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
P2_DIR = ROOT / "reports/v9/p2"
ROUTES = ("new-item", "gt5-item", "new-block", "gt5-block")
SPLIT_SHA256 = {
    "train": "6fa9518cf2e50e149187d2964f5ec87327170c8ac9e468f57641bf858cef656c",
    "validation": "db64970435b2422a5568158a3d7d01c3068c75877bee58336faa25e94eab85c4",
}
LEAK_FIELDS = ("lock", "l3", "lr", "hr", "path")
GT5_NS = frozenset(
    {
        "gregtech",
        "bartworks",
        "miscutils",
        "goodgenerator",
        "tectech",
        "ggfab",
        "kekztech",
        "gtnhlanth",
    }
)
ITEM_DIRS = frozenset({"items", "item", "armor", "armour", "tools", "icons"})


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verify_bytes(raw: bytes, expected_sha256: str) -> bytes:
    actual = sha256_bytes(raw)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return raw


def export_route(path: str) -> str:
    """Return canonical export route matching `code/v8.1/export8.py` without importing torch."""
    parts = path.lower().split("/")
    ns = parts[1] if len(parts) > 2 else ""
    kind = "item" if any(k in ITEM_DIRS for k in parts[2:-1]) else "block"
    prefix = "new" if ns == "minecraft" else ("gt5" if ns in GT5_NS else "new")
    return f"{prefix}-{kind}"


def item_key(row: dict) -> tuple[str, str]:
    return (row["group"], row["path"])


def _read_gzip_csv(path: Path, expected_sha256: str | None = None) -> list[dict]:
    raw = path.read_bytes()
    if expected_sha256 is not None:
        verify_bytes(raw, expected_sha256)
    text = gzip.decompress(raw).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def load_clean_manifests(p2_dir: Path = P2_DIR, verify_decisions: bool = True) -> dict[str, list[dict]]:
    """Load verified P2 train & validation manifests with full isolation checks."""
    data: dict[str, list[dict]] = {}
    for split, digest in SPLIT_SHA256.items():
        rows = _read_gzip_csv(p2_dir / f"{split}.csv.gz", digest)
        keys = [item_key(r) for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate (group, path) in {split}")
        for r in rows:
            r["route"] = export_route(r["path"])
        data[split] = rows

    # Strict cross-split zero-leak assertions
    for field in LEAK_FIELDS:
        tr_vals = {r[field] for r in data["train"] if r.get(field)}
        va_vals = {r[field] for r in data["validation"] if r.get(field)}
        overlap = tr_vals & va_vals
        if overlap:
            raise ValueError(f"Split leak on field '{field}': {len(overlap)} overlapping values")

    # Optional double-check against full P2 decisions table
    decisions_path = p2_dir / "decisions.csv.gz"
    if verify_decisions and decisions_path.is_file():
        decisions = {item_key(r): r for r in _read_gzip_csv(decisions_path)}
        for split in ("train", "validation"):
            for r in data[split]:
                dec = decisions.get(item_key(r))
                if dec is None:
                    raise ValueError(f"Missing in decisions.csv.gz: {item_key(r)}")
                if dec["split"] != split:
                    raise ValueError(
                        f"Split mismatch for {item_key(r)}: manifest={split}, decision={dec['split']}"
                    )
    return data


def filter_allowlisted_extra(
    candidates: Iterable[dict],
    target_route: str,
    train_rows: Iterable[dict],
    val_rows: Iterable[dict],
    decisions: dict[tuple[str, str], dict] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Filter any external/extra pool strictly to P2-train allowlist & matching route.

    Unlike P6.2's `clean_material_csv`, this rejects:
    - anything not explicitly in `train_rows`
    - anything matching validation {path, lock, l3, lr, hr}
    - anything with decision split != "train" (when `decisions` is provided)
    - anything whose export route != `target_route`
    """
    if target_route not in ROUTES:
        raise ValueError(f"Unknown route: {target_route!r}; expected one of {ROUTES}")

    train_keys = {item_key(r) for r in train_rows}
    val_sets = {f: {r[f] for r in val_rows if r.get(f)} for f in LEAK_FIELDS}

    kept: list[dict] = []
    rejected: Counter[str] = Counter()

    for r in candidates:
        k = item_key(r)
        if decisions is not None:
            dec = decisions.get(k)
            if dec is None:
                rejected["missing_decision"] += 1
                continue
            if dec["split"] != "train":
                rejected[f"split_{dec['split']}"] += 1
                continue
        if k not in train_keys:
            rejected["not_in_p2_train"] += 1
            continue
        if any(r.get(f) and r[f] in val_sets[f] for f in LEAK_FIELDS):
            rejected["val_overlap"] += 1
            continue
        route = export_route(r["path"])
        if route != target_route:
            rejected[f"route_{route}"] += 1
            continue
        kept.append(r)

    return kept, dict(rejected)


def split_by_route(rows: Iterable[dict]) -> dict[str, list[dict]]:
    """Partition rows cleanly into the 4 canonical export routes."""
    out: dict[str, list[dict]] = {rt: [] for rt in ROUTES}
    for r in rows:
        rt = r.get("route") or export_route(r["path"])
        if rt in out:
            out[rt].append(r)
    return out


def audit_membership_csv(membership_csv: Path) -> dict:
    """Summarize contamination in an archived audit `membership.csv` (e.g. P6.3 review)."""
    with membership_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    extra = [r for r in rows if r["pool"] == "extra"]
    ingots = [r for r in rows if r.get("ingot118") == "1"]
    bronze = [r for r in rows if r.get("bronze12") == "1"]
    return {
        "extra_total": len(extra),
        "extra_by_p2": dict(Counter(r["p2"] for r in extra)),
        "extra_by_route": dict(Counter(r["route"] for r in extra)),
        "extra_leaked_test_or_holdout": sum(r["p2"] in ("test", "p0_holdout") for r in extra),
        "ingot118_in_train_pool": sum(r["pool"] in ("base", "extra") for r in ingots),
        "ingot118_by_pool": dict(Counter(r["pool"] for r in ingots)),
        "bronze12_in_train_pool": sum(r["pool"] in ("base", "extra") for r in bronze),
    }


def main() -> None:
    ms = load_clean_manifests(verify_decisions=True)
    summary = {
        split: {
            "total": len(rows),
            "routes": {rt: len(v) for rt, v in split_by_route(rows).items()},
        }
        for split, rows in ms.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
