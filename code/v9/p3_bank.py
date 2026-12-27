"""Signpost each local selector after checking it against its audited output."""

import csv, gzip, json, sys
from pathlib import Path
import numpy as np
from p3_reuse import sha, Template
from p1_sources import write
from p2_dataset import table


def index(report, work):
    catalog = []
    with gzip.open(report / "routes.csv.gz", "rt") as f:
        routes = [r for r in csv.DictReader(f) if r["scope"] == "train"]
    results = json.loads((report / "summary.json").read_text())
    for policy in ["strict", "extended"]:
        folder = work / policy
        entries = {}
        rows = [r for r in routes if r["policy"] == policy]
        for r in rows:
            n = r["path"]
            if n != r["anchor"] or not r["selector_sha256"]:
                continue
            file = folder / (sha(n.encode()) + ".npz")
            with np.load(file, allow_pickle=False) as z:
                t = Template(z["indices"], z["alpha"])
                if sha(z["low"].tobytes()) != r["source_sha256"]:
                    raise ValueError(n)
                if sha(t.index.tobytes() + t.mask.tobytes()) != r["selector_sha256"]:
                    raise ValueError(n)
                if sha(t.apply(z["low"]).tobytes()) != r["output_sha256"]:
                    raise ValueError(n)
            entries[n] = sha(file.read_bytes())
            catalog.append(
                dict(
                    policy=policy,
                    anchor=n,
                    role=r["role"],
                    selector=r["selector_sha256"],
                    variants=sum(
                        x["anchor"] == n and x["method"] in ("palette", "local") for x in rows
                    ),
                )
            )
        if len(entries) != results["scopes"]["train_" + policy]["selectors"]:
            raise ValueError("count")
        assignments = {
            r["path"]: [r["source_sha256"], r["anchor"]]
            for r in rows
            if r["anchor"] in entries and r["method"] in ("anchor", "palette", "identity")
        }
        write(
            folder / "index.json",
            dict(templates=entries, weights=results["weights"], assignments=assignments),
        )
    table(report, "library.csv", catalog, "policy role anchor variants selector")
    print("verified", len(catalog))


if __name__ == "__main__":
    index(*map(Path, sys.argv[1:]))
