"""Independent checks on serialized results. Compare masks, not image exports."""

import csv
import gzip
import io
import json
import sys
import zlib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops

from p1_sources import FA, FB, digest, sha, write


def check(test, message):
    if not test:
        raise ValueError(message)


def crc_issue(b):
    if not b.startswith(b"\x89PNG\r\n\x1a\n"):
        return "header"
    i = 8
    while i < len(b):
        size = int.from_bytes(b[i : i + 4], "big")
        end = i + 8 + size
        if end + 4 > len(b):
            return "length"
        if zlib.crc32(b[i + 4 : end]) != int.from_bytes(b[end : end + 4], "big"):
            return b[i + 4 : i + 8].decode("ascii", "replace")
        i = end + 4
    return "other"


def main(home):
    manifest = home / "manifest.csv"
    summary = json.loads((home / "summary.json").read_text())
    check(sha(manifest) == summary["manifest_sha256"], "manifest checksum")
    rows = list(csv.DictReader(io.StringIO(manifest.read_text(encoding="utf-8"))))
    check(len(rows) == len({(r["group"], r["path"]) for r in rows}), "duplicate key")
    locked = {r["family"] for r in rows if r["family"] and r["p0_match"] == "1"}
    free = {r["family"] for r in rows if r["family"] and r["p0_match"] == "0"}
    check(not locked & free, "holdout contamination")
    info = dict(rows=len(rows), p0_families=len(locked), unique_free=len(free))
    for scope, lo, hi in [("A", "26.4.jar", FA), ("B", "mods.zip", FB)]:
        group = [r for r in rows if r["group"] == scope]
        stats = summary[scope]
        check(Counter(r["status"] for r in group) == stats["status"], "counts")
        with ZipFile(home / lo) as a, ZipFile(home / hi) as b:
            check(a.testzip() is None and b.testzip() is None, "ZIP CRC")
            errors = Counter()
            sample = Counter()
            for r in group:
                if r["status"] == "decode_review":
                    errors[crc_issue(b.read(r["path"]))] += 1
            for kind in ("static_16", "gui_2x", "animation"):
                subset = sorted(
                    (r for r in group if r["status"] == kind),
                    key=lambda x: digest(x["path"].encode()),
                )[:32]
                for r in subset:
                    for z, k, m in ((a, "lr", 1), (b, "hr", 2)):
                        raw = z.read(r["path"])
                        check(digest(raw) == r[k], r["path"])
                        with Image.open(io.BytesIO(raw)) as im:
                            im.load()
                            check(im.size == (m * int(r["w"]), m * int(r["h"])), r["path"])
                    sample[kind] += 1
            info[scope] = dict(sampled=sample, first_bad_chunk=errors)
            if scope == "A":
                masks = []
                for name in ["inventory", "crafting_table", "furnace"]:
                    n = "assets/minecraft/textures/gui/container/" + name + ".png"
                    x = Image.open(io.BytesIO(a.read(n))).convert("RGBA")
                    y = Image.open(io.BytesIO(b.read(n))).convert("RGBA")
                    nn = x.resize(y.size, Image.Resampling.NEAREST)
                    delta = ImageChops.difference(nn.getchannel("A"), y.getchannel("A"))
                    masks.append(digest(delta.tobytes()))
                info["container_alpha_delta_identical"] = len(set(masks)) == 1
    compressed = gzip.compress(manifest.read_bytes(), compresslevel=9, mtime=0)
    check(gzip.decompress(compressed) == manifest.read_bytes(), "gzip")
    (home / "manifest.csv.gz").write_bytes(compressed)
    write(home / "verification.json", info)
    print(info)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
