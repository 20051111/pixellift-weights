"""Replay the default machine export and both local banks against recorded hashes."""

import csv
import gzip
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile
from p3_run import load
from p3_pack import export, from_library
from p3_reuse import sha
from p3_cpu import Frozen
from p1_sources import write


def verify(home, report, work):
    engine = Frozen()
    with (report / "machine-cache.csv").open() as f:
        records = {r["path"]: r for r in csv.DictReader(f)}
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "src.zip"
        dest = Path(folder) / "output"
        with ZipFile(source, "x") as z, ZipFile(home / "mods.zip") as orig:
            for n in records:
                z.writestr(n, orig.read(n))
        export(source, dest, "identity", engine)
        with (dest / "routes.csv").open() as f:
            audit = list(csv.DictReader(f))
        if {r["path"]: r["rgba"] for r in audit} != {
            n: r["output_sha256"] for n, r in records.items()
        }:
            raise ValueError("machine export differs")
        if (
            engine.calls != 122
            or len(records) != 173
            or any(int(r["changed_vs_control"]) for r in records.values())
        ):
            raise ValueError("unexpected machine coverage or difference")
        checks = {
            "default_machine_zip": {"matched": len(records), "inference_inputs": engine.calls}
        }
    images, _ = load(home, "train")
    for policy in ["strict", "extended"]:
        with gzip.open(report / "routes.csv.gz", "rt") as f:
            refs = {
                r["path"]: r
                for r in csv.DictReader(f)
                if r["scope"] == "train"
                and r["policy"] == policy
                and r["method"] in ("anchor", "palette", "identity")
                and r["selector_sha256"]
            }
        before = engine.calls
        out, _, _ = from_library(work / policy, {n: images[n] for n in refs}, engine)
        if (
            not refs
            or set(out) != set(refs)
            or any(sha(v.tobytes()) != refs[n]["output_sha256"] for n, v in out.items())
            or engine.calls != before
        ):
            raise ValueError("template replay differs: " + policy)
        checks[policy + "_exact_replay"] = {
            "matched": len(refs),
            "inference_inputs": engine.calls - before,
        }
    print(checks)
    write(report / "verification.json", checks)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
