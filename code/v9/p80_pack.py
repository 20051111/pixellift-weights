"""Construct the Beta1 archive from verified P0 paths and fresh, route-tagged FP32 renders."""

import argparse, csv, gzip, io, json, re, time, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import label
from p80_render import (
    load_inputs,
    sha,
    filehash,
    eligible,
    source,
    route,
    BASE,
    MODELS,
    HASHES,
    MAIN,
    OLD,
    EXTRA,
)

NAME = "Modernity-GTNH-PixelLift-V9-Beta1-2x.zip"
TAG = "v9-beta1"
PIPE = re.compile(r"pipe|cable|conduit|wire|trunk|busbar", re.I)
MULTI = re.compile(r"pipe(?:quadruple|nonuple|double|triple|six|nine|quad|[249]x)", re.I)
STRUCT = re.compile(
    r"pipe|cable|conduit|wire|machine|overlay|iconsets|hatch|casing|rail|frame|panel|screen|gauge|meter|radar|grid|_glow|coil|controller|filter|terminal|mesh|grate|tank|circuit|ladder|border|sensor",
    re.I,
)
CTM = re.compile(r"/(ctm|connected|mcpatcher|optifine|chisel/ctm)/", re.I)


def encode(a):
    f = io.BytesIO()
    Image.fromarray(a).save(f, format="PNG", compress_level=3)
    return f.getvalue()


def decode(b):
    with Image.open(io.BytesIO(b)) as im:
        x = np.array(im.convert("RGBA"))
        x[x[:, :, 3] == 0] = 0
    return x


def premul(a):
    x = a.astype("f")
    x[:, :, :3] *= x[:, :, 3:4] / 255
    return x


def topology(a):
    m = a[:, :, 3] > 0
    return label(m)[1], label(~np.pad(m, 1))[1] - 1


def runs(a):
    # Full-length straight steps at a fixed position, on both axes.
    v = a.mean(2)
    return np.r_[np.abs(np.diff(v, axis=0)).mean(1), np.abs(np.diff(v, axis=1)).mean(0)]


def seam(a, b):
    e = a - b
    return float((np.abs(e[:, 0] - e[:, -1]).mean() + np.abs(e[0] - e[-1]).mean()) / 2)


def choose(n, rt, x, prev, pred):
    nn = x.repeat(2, 0).repeat(2, 1)
    changed = int(np.any(pred != prev, axis=2).sum())
    ref = premul(nn)
    structural = bool(STRUCT.search(n) or CTM.search(n))
    d = premul(pred)
    old = premul(prev)

    def distance(y):
        return float(np.abs(y - ref).mean())

    drift = distance(d)
    od = distance(old)
    edge = seam(d, ref)
    oe = seam(old, ref)
    stats = dict(
        delta_px=changed,
        drift=round(drift, 3),
        edge_delta=round(edge, 3),
        old_drift=round(od, 3),
        risk=int(structural),
    )

    def fall(reason, force_nn=False):
        if force_nn or not np.array_equal(prev[:, :, 3], nn[:, :, 3]) or not prev[:, :, 3].any():
            return nn, "nearest", reason, stats
        return prev, "legacy", reason, stats

    if not pred[:, :, 3].any():
        return fall("lost_visibility", True)
    if not np.array_equal(pred[:, :, 3], nn[:, :, 3]):
        if structural or not rt.endswith("item") or topology(pred) != topology(nn):
            return fall("silhouette", True)
    if MULTI.search(n):
        return fall("multi_channel_grid", True)
    if CTM.search(n):
        return fall("connected_texture")
    if PIPE.search(n) and rt.endswith("block"):
        if drift > od + 0.7 or edge > oe + 2.0 or rt == "gt5-block":
            return fall("pipe_guard")
    if structural:
        a = runs(ref)
        strong = a > 30
        loss = float(np.maximum(a - runs(d), 0)[strong].sum())
        oldloss = float(np.maximum(a - runs(old), 0)[strong].sum())
        if loss > oldloss + 25 and loss > 40:
            return fall("line_loss", oldloss > 40)
        if drift > max(od * 1.4, od + 2.0):
            return fall("structure_drift")
        if edge > max(oe * 1.5, oe + 5):
            return fall("border_drift")
    if rt.endswith("block") and edge > oe + 10 and edge > 15:
        return fall("seam_guard")
    if np.any(x[:, :, :3]) and not np.any(pred[:, :, :3]):
        return fall("lost_colour", True)
    return pred, "model", "", stats


def prepare(src, work, rows, wait):
    zs = {"GTNH": zipfile.ZipFile(src / EXTRA), "Modernity": zipfile.ZipFile(src / MAIN)}
    with zipfile.ZipFile(src / OLD) as old:
        for rt, fn in MODELS.items():
            cache = work / (rt + ".npz")
            until = time.monotonic() + wait
            while not cache.is_file() or not zipfile.is_zipfile(cache):
                if time.monotonic() > until:
                    raise TimeoutError(cache)
                time.sleep(4)
            with np.load(cache) as data:
                paths = data["paths"].tolist()
                ids = data["ids"]
                images = data["images"]
                assert str(data["model"]) == HASHES["weights/" + fn]
            rr = [r for r in rows if eligible(r) and route(r) == rt]
            assert paths == [r["path"] for r in rr]
            choices = Counter()
            first = np.maximum.accumulate(ids)
            with zipfile.ZipFile(work / (rt + ".zip"), "w") as spool:
                for r, i in zip(rr, ids):
                    n = r["path"]
                    x = source(zs, r)
                    ob = old.read(n)
                    if sha(ob) != r["output_sha256"]:
                        raise ValueError(n)
                    y, kind, reason, st = choose(n, rt, x, decode(ob), images[i])
                    if y.shape != (32, 32, 4):
                        raise ValueError(n)
                    choices[kind] += 1
                    raw = ob if kind == "legacy" else encode(y)
                    if kind == "nearest":
                        assert np.array_equal(y, x.repeat(2, 0).repeat(2, 1))
                    r.update(
                        st,
                        method=kind,
                        reason=reason,
                        chosen=(
                            fn
                            if kind == "model"
                            else ("NN2" if kind == "nearest" else "old/" + r["inferred"])
                        ),
                        result_sha=sha(raw),
                        anchor=(paths[int(np.searchsorted(first, i))] if kind == "model" else ""),
                    )
                    spool.writestr(n, raw)
            print(rt, len(rr), choices, flush=True)
    for z in zs.values():
        z.close()


# ProjectRed uses numbered surface bitmaps as 32x32 logic masks.
# The unnumbered base and wirematte sprites are ordinary artwork.
MASK = re.compile(
    r"assets/projectred/textures/blocks/(integration|fabrication)/surface/(?:[^/]+/)?[^/]+-[0-9]+[.]png"
)


def pack(src, work, out, wait):
    rows = load_inputs(src)
    out.mkdir(exist_ok=True, parents=True)
    prepare(src, work, rows, wait)
    meta = {r["path"]: r for r in rows}
    tmp = work / (NAME + ".part")
    parts = {rt: zipfile.ZipFile(work / (rt + ".zip")) for rt in MODELS}
    with zipfile.ZipFile(src / EXTRA) as original, zipfile.ZipFile(
        src / OLD
    ) as old, zipfile.ZipFile(tmp, "w", allowZip64=True) as dest:
        for n in old.namelist():
            r = meta.get(n)
            if MASK.fullmatch(n):
                raw = original.read(n)
                if (
                    r["source"] != "GTNH"
                    or sha(raw) != r["input_sha256"]
                    or decode(raw).shape != (32, 32, 4)
                ):
                    raise ValueError(n)
                r.update(
                    method="original",
                    reason="projectred_mask32",
                    chosen="GTNH",
                    result_sha=sha(raw),
                )
            elif r and eligible(r):
                raw = parts[route(r)].read(n)
            else:
                raw = old.read(n)
                if r:
                    if sha(raw) != r["output_sha256"]:
                        raise ValueError(n)
                    r.update(
                        method="carry",
                        reason=(
                            r["action"]
                            if r["action"] != "model"
                            else ("animation" if r["animated"] == "1" else "non16")
                        ),
                        chosen="old/" + r["inferred"],
                        result_sha=sha(raw),
                    )
                elif n == "pack.mcmeta":
                    m = json.loads(raw.decode("utf-8-sig"))
                    m["pack"]["description"] = "§bModernity-GTNH §f· PixelLift V9 §aBeta 1 §7[32x]"
                    raw = json.dumps(m, ensure_ascii=False, indent=2).encode()
            item = zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            dest.writestr(
                item, raw, compress_type=zipfile.ZIP_STORED if r else zipfile.ZIP_DEFLATED
            )
    for z in parts.values():
        z.close()
    keys = "path source route method chosen reason anchor input_sha256 output_sha256 result_sha width height animated frames family risk delta_px drift old_drift edge_delta".split()
    with gzip.open(work / "routes.csv.gz", "wt", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow(dict(r, route=route(r)))
    if (out / NAME).exists():
        raise FileExistsError(out / NAME)
    tmp.rename(out / NAME)
    print(NAME, filehash(out / NAME), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ["src", "work", "out"]:
        ap.add_argument(key, type=Path)
    ap.add_argument("--wait", type=int, default=0)
    pack(**vars(ap.parse_args()))
