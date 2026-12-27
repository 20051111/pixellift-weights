"""Produce a local partial overlay of supported static sprites, never edit the input."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image
from p3_reuse import classify, canonical, reuse, sha, Template, compare
from p2_dataset import table


def identity(images, engine):
    # Bucket independently of the optional approximation policies.
    by_key = {}
    records = {}
    unique = {}
    for n, x in sorted(images.items()):
        key = (classify(n), n.split("/")[1], engine.mode(n), sha(x.tobytes()))
        a = by_key.setdefault(key, n)
        if a == n:
            unique[n] = x
        records[n] = (a, "single" if a == n else "identity", "")
    y = engine(unique)
    return {n: y[a].copy() for n, (a, _, _) in records.items()}, records, {}


def from_library(folder, images, engine):
    # A local bank is usable on another pack only for the same role, namespace,
    # route, model and exact colour partition. Never relax to silhouette alone.
    candidates = {}
    index = json.loads((folder / "index.json").read_text())
    if index["weights"] != engine.weights:
        raise ValueError("model version")
    for name, checksum in sorted(index["templates"].items()):
        buf = (folder / (sha(name.encode()) + ".npz")).read_bytes()
        if sha(buf) != checksum:
            raise ValueError("template checksum")
        with np.load(io.BytesIO(buf), allow_pickle=False) as f:
            item = (name, f["low"], Template(f["indices"], f["alpha"]))
        candidates.setdefault((classify(name), name.split("/")[1], engine.mode(name)), []).append(
            item
        )
    out = {}
    routes = {}
    fallback = {}
    for n, x in sorted(images.items()):
        role = classify(n)
        options = candidates.get((role, n.split("/")[1], engine.mode(n)), [])
        matches = []
        for a, low, t in options:
            method = compare(low, x, role)
            if method in ("identity", "palette"):
                matches.append((a, t, method))
        expected, anchor = index["assignments"].get(n, (None, None))
        if expected == sha(x.tobytes()):
            matches = [m for m in matches if m[0] == anchor]
        elif any(m[2] == "identity" for m in matches):
            matches = [m for m in matches if m[2] == "identity"]
        if len(matches) != 1:
            fallback[n] = x
            continue
        a, t, method = matches[0]
        out[n] = t.apply(x)
        routes[n] = (a, "library_" + method, "")
    y, rec, _ = identity(fallback, engine)
    out.update(y)
    routes.update(rec)
    return out, routes, {}


def collect(z):
    if len(z.infolist()) != len(z.NameToInfo):
        raise ValueError("duplicate path")
    images = {}
    skipped = {}
    for n in sorted(z.namelist()):
        if not n.startswith("assets/") or not n.endswith(".png"):
            continue
        parts = n.split("/")
        if any(k in ("", "..", ".") for k in parts) or ":" in n or chr(92) in n:
            raise ValueError("invalid path")
        if (
            len(parts) < 5
            or parts[2] != "textures"
            or parts[3] not in ("blocks", "block", "item", "items")
        ):
            continue
        if {"gui", "ctm", "connected", "optifine", "mcpatcher"}.intersection(n.lower().split("/")):
            continue
        if not classify(n):
            continue
        if n + ".mcmeta" in z.NameToInfo:
            skipped[n] = "metadata_or_animation"
            continue
        if z.getinfo(n).file_size > 1024 * 1024:
            skipped[n] = "oversized"
            continue
        try:
            with Image.open(io.BytesIO(z.read(n))) as im:
                if im.format != "PNG" or im.size != (16, 16) or getattr(im, "n_frames", 1) != 1:
                    skipped[n] = "not_static_16"
                    continue
                x = canonical(np.array(im.convert("RGBA")))
        except (OSError, ValueError, Image.DecompressionBombError):
            skipped[n] = "decode"
            continue
        if not x[:, :, 3].any() or not np.isin(x[:, :, 3], [0, 255]).all():
            skipped[n] = "transparent_or_fractional"
            continue
        images[n] = x
    return images, skipped


def export(source, dest, policy, engine, bank=None):
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(source) as z:
        images, skipped = collect(z)
    if not images:
        raise ValueError("no eligible sprites")
    before = engine.calls
    if bank is not None:
        if policy != "identity":
            raise ValueError("choose either --bank or a recolour policy")
        y, rec, _ = from_library(bank, images, engine)
    elif policy == "identity":
        y, rec, _ = identity(images, engine)
    else:
        y, rec, _ = reuse(images, engine.mode, engine, policy == "extended")
    if set(images) != set(y):
        raise ValueError("output paths")
    dest.mkdir(parents=True)
    audit = []
    with ZipFile(dest / "sprites.zip", "x", compression=ZIP_DEFLATED) as z:
        for n, img in sorted(y.items()):
            if img.shape != (32, 32, 4) or img.dtype != np.uint8:
                raise ValueError(n)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            z.writestr(n, buf.getvalue())
            a, m, r = rec[n]
            audit.append(dict(path=n, anchor=a, method=m, reason=r, rgba=sha(img.tobytes())))
    with ZipFile(dest / "sprites.zip") as z:
        if z.testzip() or set(z.namelist()) != set(images):
            raise ValueError("output ZIP")
        for r in audit:
            with Image.open(io.BytesIO(z.read(r["path"]))) as im:
                if sha(im.tobytes()) != r["rgba"]:
                    raise ValueError("PNG roundtrip")
    audit.extend(dict(path=n, method="skip", reason=r) for n, r in skipped.items())
    table(dest, "routes.csv", audit, "path method reason anchor rgba")
    print(dict(outputs=len(y), skipped=len(skipped), inference_inputs=engine.calls - before))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--policy", choices=["identity", "strict", "extended"], default="identity")
    p.add_argument("--bank", type=Path, help="Optional experimental exact-partition bank")
    args = p.parse_args()
    from p3_cpu import Frozen

    export(args.source, args.dest, args.policy, Frozen(), args.bank)
