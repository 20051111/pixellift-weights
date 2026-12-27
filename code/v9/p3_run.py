"""Build local templates and benchmark shared versus per-file CPU inference."""

import csv, gzip, io, sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from p1_sources import FA, FB, REF, digest, write
from p2_dataset import table
from p3_reuse import classify, canonical, reuse, sha, nn
from p3_cpu import Frozen


def read(z, name, check=None):
    raw = z.read(name)
    if check and digest(raw) != check:
        raise ValueError("Digest mismatch " + name)
    with Image.open(io.BytesIO(raw)) as im:
        return canonical(np.array(im.convert("RGBA")))


def loss(x, y):
    def premul(a):
        v = a.astype("float64")
        v[:, :, :3] *= v[:, :, 3:] / 255.0
        return v

    return round(float(np.abs(premul(x) - premul(y)).mean()), 5)


def load(home, scope):
    p2 = REF.parent / "p2"
    rows = {}
    images = {}
    if scope == "machine_check":
        subset = list(csv.DictReader((p2 / "gt-machines.csv").open()))
        with ZipFile(home / "mods.zip") as z:
            for r in subset:
                if r["machine"] != "tier_face" and not (
                    r["machine"] == "basic_overlay" and r["status"] == "static_16"
                ):
                    continue
                if r["split"] in ("p0_holdout", "test"):
                    continue
                n = r["path"]
                if n + ".mcmeta" in z.NameToInfo:
                    continue
                x = read(z, n)
                if x.shape != (16, 16, 4) or not x[:, :, 3].any():
                    continue
                if r["low"] and sha(x.tobytes()) != r["low"]:
                    raise ValueError(n)
                images[n] = x
        return images, rows
    with gzip.open(p2 / (scope + ".csv.gz"), "rt") as f, ZipFile(home / "26.4.jar") as a, ZipFile(
        home / "mods.zip"
    ) as b:
        for r in csv.DictReader(f):
            n = r["path"]
            if not classify(n):
                continue
            if n in rows:
                raise ValueError("duplicate " + n)
            z = a if r["group"] == "A" else b
            images[n] = read(z, n, r["lr"])
            rows[n] = r
    return images, rows


def write_library(dest, lib, images):
    dest.mkdir(exist_ok=True, parents=True)
    for n, t in lib.items():
        key = sha(n.encode())
        np.savez_compressed(dest / (key + ".npz"), indices=t.index, alpha=t.mask, low=images[n])


def aggregate(rows):
    c = Counter(r["method"] for r in rows)
    d = dict(paths=len(rows), method=c, saved=sum(c[m] for m in ("identity", "palette", "local")))
    rated = [r for r in rows if "independent_mae" in r]
    if rated:
        d["mae"] = {
            key: round(float(np.mean([r[key + "_mae"] for r in rated])), 4)
            for key in ("nn", "independent", "shared")
        }
        d["vs_independent"] = Counter(r["comparison"] for r in rated)
    return d


def run(home, out, work):
    out.mkdir(exist_ok=True, parents=True)
    work.mkdir(exist_ok=True, parents=True)
    engine = Frozen()
    summary = {"weights": engine.weights, "scopes": {}}
    allrows = []
    for scope in ("train", "validation", "machine_check"):
        images, metadata = load(home, scope)
        print("LR only", scope, len(images), flush=True)
        control = engine(images)
        variants = {}
        for name, allow in [("strict", False), ("extended", True)]:
            before = engine.calls
            y, rec, lib = reuse(images, engine.mode, engine, allow)
            if scope == "train":
                write_library(work / name, lib, images)
            variants[name] = (y, rec, lib, engine.calls - before)
        # References first become available after the two sets of predictions.
        refs = {}
        if scope == "validation":
            with ZipFile(home / FA) as a, ZipFile(home / FB) as b:
                for n, r in metadata.items():
                    refs[n] = read(a if r["group"] == "A" else b, n, r["hr"])
        for name, (y, rec, lib, calls) in variants.items():
            rows = []
            for n in sorted(images):
                anchor, method, reason = rec[n]
                pred = y[n]
                x = images[n]
                if pred.shape != (32, 32, 4) or pred.dtype != np.uint8:
                    raise ValueError(n)

                def colors(a):
                    return set(map(bytes, a[a[:, :, 3] > 0]))

                if method in ("local", "palette", "identity"):
                    if not colors(pred) <= colors(x):
                        raise ValueError("palette drift " + n)
                    if not np.array_equal(pred[:, :, 3], y[anchor][:, :, 3]):
                        raise ValueError("shape drift " + n)
                form = classify(n)
                if method == "identity" and not np.array_equal(control[n], pred):
                    raise ValueError("non-equivalent cache " + n)
                if not form.startswith("form:") and not np.array_equal(
                    pred[:, :, 3], nn(x)[:, :, 3]
                ):
                    raise ValueError("layer alpha " + n)
                row = dict(
                    scope=scope,
                    policy=name,
                    path=n,
                    role=form,
                    anchor=anchor,
                    method=method,
                    reason=reason,
                    source_sha256=sha(x.tobytes()),
                    output_sha256=sha(pred.tobytes()),
                    colors=len(colors(x)),
                    changed_vs_control=int((control[n] != pred).any(2).sum()),
                    selector_sha256=(
                        sha(lib[anchor].index.tobytes() + lib[anchor].mask.tobytes())
                        if anchor in lib
                        else ""
                    ),
                )
                if refs:
                    for k, img in [("nn", nn(x)), ("independent", control[n]), ("shared", pred)]:
                        row[k + "_mae"] = loss(img, refs[n])
                    delta = row["shared_mae"] - row["independent_mae"]
                    row["comparison"] = (
                        "better" if delta < 0 else ("worse" if delta > 0 else "equal")
                    )
                rows.append(row)
            stats = aggregate(rows)
            if stats["saved"] + calls != len(rows):
                raise ValueError("call count")
            stats.update(
                inference_inputs=calls,
                selectors=len(lib),
                exceptions=Counter(r["reason"] for r in rows if r["reason"]),
            )
            stats["changed_paths"] = sum(r["changed_vs_control"] > 0 for r in rows)
            stats["by_method"] = {
                k: aggregate([r for r in rows if r["method"] == k]) for k in sorted(stats["method"])
            }
            if scope == "machine_check":
                stats["tier"] = aggregate(
                    [r for r in rows if r["role"].startswith("machine:body:")]
                )
                stats["overlays"] = aggregate(
                    [r for r in rows if r["role"].startswith("machine:basic_overlay:")]
                )
            print(scope, name, stats["method"], stats.get("mae"), flush=True)
            summary["scopes"][scope + "_" + name] = stats
            allrows.extend(rows)
    fields = "scope policy path role method anchor reason colors changed_vs_control source_sha256 output_sha256 selector_sha256 nn_mae independent_mae shared_mae comparison"
    table(out, "routes.csv.gz", allrows, fields)
    table(out, "validation.csv", [r for r in allrows if r["scope"] == "validation"], fields)
    table(
        out,
        "exceptions.csv",
        [r for r in allrows if r["method"] in ("individual", "single")],
        fields,
    )
    table(
        out,
        "machine-cache.csv",
        [r for r in allrows if r["scope"] == "machine_check" and r["policy"] == "strict"],
        fields,
    )
    write(out / "summary.json", summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
