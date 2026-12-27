"""Read only the two signed-off P2 manifests, with byte checks before decoding."""

import csv, gzip, io, hashlib, re, sys, json
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v8.1"))
import export8
import net8

SPLITS = {
    "train": "6fa9518cf2e50e149187d2964f5ec87327170c8ac9e468f57641bf858cef656c",
    "validation": "db64970435b2422a5568158a3d7d01c3068c75877bee58336faa25e94eab85c4",
}
SOURCES = {
    "A": ("26.4.jar", "Faithful.32x.-.26.4.zip"),
    "B": ("mods.zip", "GTNH-Faithful-x32.v2.2.1.zip"),
}
ROUTES = ["gt5-block", "gt5-item", "new-block", "new-item"]
WEIGHTS = {
    s.split("/")[-1].split(".")[0]: s.split()[0]
    for s in (ROOT / "weights/SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    if "weights/v8.1/" in s
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(raw, h):
    if sha(raw) != h:
        raise ValueError("SHA-256 mismatch " + h)
    return raw


def record(route):
    raw = checked((ROOT / "weights/v8.1" / (route + ".pt")).read_bytes(), WEIGHTS[route])
    return torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")


def manifests():
    data = {}
    for s, h in SPLITS.items():
        buf = checked((ROOT / "reports/v9/p2" / (s + ".csv.gz")).read_bytes(), h)
        rows = list(csv.DictReader(io.StringIO(gzip.decompress(buf).decode())))
        if len({(r["group"], r["path"]) for r in rows}) != len(rows):
            raise ValueError("path conflict")
        size = Counter(r["l3"] for r in rows)
        for r in rows:
            n = r["path"]
            k = export8.route(n).replace("java-", "new-")
            if not k.endswith("-" + r["category"]):
                raise ValueError(n)
            if s == "train" and abs(float(r["weight"]) * size[r["l3"]] - 1) > 1e-8:
                raise ValueError("weight")
            r["route"] = k if export8.policy(n) == "model" else "bypass"
        data[s] = rows
    for field in ["lock", "l3", "lr", "hr", "path"]:
        if {r[field] for r in data["train"]} & {r[field] for r in data["validation"]}:
            raise ValueError("leak " + field)
    return data


def decode(raw, h, size):
    with Image.open(io.BytesIO(checked(raw, h))) as im:
        if im.format != "PNG" or im.size != (size, size) or getattr(im, "n_frames", 1) != 1:
            raise ValueError(h)
        return np.array(im.convert("RGBA"))


def prepare(home, dest):
    if dest.resolve().is_relative_to(ROOT):
        raise ValueError("keep data outside git")
    data = manifests()
    seen = set()
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as out:
        for g, (lo, hi) in SOURCES.items():
            with ZipFile(home / lo) as a, ZipFile(home / hi) as b:
                for rows in data.values():
                    for r in rows:
                        if r["group"] != g or r["route"] == "bypass":
                            continue
                        for z, field, d in [(a, "lr", 16), (b, "hr", 32)]:
                            h = r[field]
                            raw = z.read(r["path"])
                            decode(raw, h, d)
                            if h not in seen:
                                out.writestr(h, raw)
                                seen.add(h)
    print(len(seen), "unique PNGs")


def tile(path):
    return bool(
        re.fullmatch(
            r"assets/minecraft/textures/block/(?:[a-z_]+_)?(?:stone|bricks|wool|planks|terracotta|concrete|cobblestone|sand|dirt|gravel)\.png",
            path,
        )
    )


def batches(z, rows, route):
    subset = [r for r in rows if r["route"] == route]

    def tensor(field, d):
        a = np.stack([decode(z.read(r[field]), r[field], d) for r in subset])
        t = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255
        t[:, :3] *= t[:, 3:]
        return t

    x = tensor("lr", 16)
    y = tensor("hr", 32)
    for r, solid in zip(subset, (x[:, 3] == 1).all((1, 2)).tolist()):
        r["tile"] = solid and tile(r["path"])
    return subset, x, y


def material_counts(rows):
    groups = defaultdict(set)
    for r in rows:
        m = re.fullmatch(
            "assets/gregtech/textures/items/materialicons/(.+)/(ingot|plate|stick|dust)[.]png",
            r["path"],
        )
        if m:
            groups[m[1]].add(m[2])
    return dict(Counter(len(v) for v in groups.values()))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
