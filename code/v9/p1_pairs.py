"""Exact-path screening. Outputs are inventories, not approved training lists."""

import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops

from p1_sources import FA, FB, digest

GUI = set(
    "gui guis gui2 ui hud interface nei inventory container containers buttons widgets modularui screens screen menu menus".split()
)


def kind(n):
    dirs = n.lower().split("/")[2:-1]
    if set(dirs) & GUI:
        return "gui"
    for d in dirs:
        if d in ("blocks", "block", "items", "item"):
            return d.rstrip("s")
    return "other"


def pngs(z, scope):
    prefix = "assets/minecraft/textures/" if scope == "A" else "assets/"
    return {n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(".png")}


def get(z, n):
    data = z.read(n)
    with Image.open(io.BytesIO(data)) as x:
        if x.format != "PNG" or getattr(x, "n_frames", 1) != 1:
            raise ValueError("nonstandard")
        im = x.convert("RGBA")
    key = n + ".mcmeta"
    side = z.read(key) if key in z.NameToInfo else None
    meta = json.loads(side.decode("utf-8-sig")) if side is not None else {}
    if not isinstance(meta, dict):
        raise ValueError("metadata")
    return im, digest(data), digest(side) if side is not None else "", "animation" in meta


def family(im):
    # Match P0: RGB under zero alpha is ignored, fractional alpha is preserved.
    data = im.tobytes()
    labels = {}
    seq = bytearray()
    for i in range(0, len(data), 4):
        px = data[i : i + 4] if data[i + 3] else b""
        seq.append(labels.setdefault(px, len(labels)))
    return digest(seq + data[3::4])


def scan(r, a, b):
    n = r["path"]
    x, r["lr"], r["low_meta"], ax = get(a, n)
    y, r["hr"], r["high_meta"], ay = get(b, n)
    r.update(w=x.width, h=x.height, W=y.width, H=y.height, animated=int(ax) + 2 * int(ay))
    if y.size != (2 * x.width, 2 * x.height):
        return "size_review"
    if not x.getbbox() or not y.getbbox():
        return "transparent"
    if ax or ay:
        return "animation" if ax and ay else "animation_review"
    if r["category"] != "gui" and (r["category"] == "other" or x.size != (16, 16)):
        return "other_2x"
    nn = x.resize(y.size, Image.Resampling.NEAREST)
    diff = ImageChops.difference(nn, y)
    r["nearest"] = int(diff.getbbox(alpha_only=False) is None)
    r["alpha_change"] = int(diff.getchannel("A").getbbox() is not None)
    r["rgba"] = digest(x.tobytes())
    if r["category"] == "gui":
        r["layout"] = "sprites" if "/sprites/" in n else "sheet_or_icon"
        return "gui_2x"
    colors = [c for _, c in x.getcolors(256) if c[3]]
    if len(colors) == 1 and x.getchannel("A").getextrema() == (255, 255):
        return "solid"
    r.update(
        family=family(x),
        gray=int(all(i == j == k for i, j, k, _ in colors)),
        overlay=int("overlay" in n.lower()),
    )
    return "static_16"


def main(home):
    origins = json.loads((home / "origins.json").read_text())
    conflicts = set(json.loads((home / "sources-audit.json").read_text())["conflicts"])
    fields = (
        "group path category jar status w h W H animated lr hr low_meta high_meta "
        "rgba family gray overlay nearest alpha_change layout"
    ).split()
    with (home / "pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for scope, lo, hi in [("A", "26.4.jar", FA), ("B", "mods.zip", FB)]:
            with ZipFile(home / lo) as a, ZipFile(home / hi) as b:
                low, high = pngs(a, scope), pngs(b, scope)
                counts = Counter()
                for n in sorted(low | high):
                    r = dict(
                        group=scope,
                        path=n,
                        category=kind(n),
                        jar="|".join(origins.get(n, [])) if scope == "B" else "",
                    )
                    if n not in low:
                        status = "hr_only"
                    elif n not in high:
                        status = "lr_only"
                    elif scope == "B" and (n in conflicts or n + ".mcmeta" in conflicts):
                        status = "conflict"
                    else:
                        try:
                            status = scan(r, a, b)
                        except (UnicodeError, json.JSONDecodeError):
                            status = "metadata_review"
                        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                            status = "decode_review"
                    counts[status] += 1
                    writer.writerow(dict(r, status=status))
                print(scope, len(low), len(high), counts, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
