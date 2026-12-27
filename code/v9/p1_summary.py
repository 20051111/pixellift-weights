"""Summarize P1, without selecting model inputs or training on P0 cases."""

import csv
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops

from p1_sources import FA, FB, REF, digest, write, sha


def pixels(z, path):
    with Image.open(io.BytesIO(z.read(path))) as x:
        return x.convert("RGBA")


def partition(x):
    labels = {}
    data = x.tobytes()
    seq = [
        labels.setdefault(data[i : i + 4] if data[i + 3] else b"", len(labels))
        for i in range(0, len(data), 4)
    ]
    return digest(json.dumps(seq).encode() + data[3::4])


def gui(rows, a, b):
    seen = defaultdict(Counter)
    examples = {}
    for r in rows:
        if r["status"] != "gui_2x":
            continue
        path = r["path"]
        x, y = pixels(a, path), pixels(b, path)
        nn = x.resize(y.size, Image.Resampling.NEAREST)
        diff = ImageChops.difference(nn.convert("RGBa"), y.convert("RGBa"))
        visible = int(diff.getbbox(alpha_only=False) is not None)
        for label in ("all", r["layout"]):
            c = seen[label]
            c["n"] += 1
            c["visible_or_alpha_changed"] += visible
            c["alpha_changed"] += int(r["alpha_change"])
            c["exact_nn"] += int(r["nearest"])
            c["metadata_present"] += int(bool(r["low_meta"] or r["high_meta"]))
        if path in [
            "assets/minecraft/textures/gui/" + n + ".png"
            for n in (
                "container/inventory",
                "container/crafting_table",
                "container/furnace",
                "sprites/container/slot",
                "sprites/widget/button",
                "sprites/container/furnace/lit_progress",
            )
        ]:
            # Geometry only. A pixel changing its opacity is not necessarily a layout error.
            examples[path] = dict(
                lr=x.size,
                hr=y.size,
                low_bbox=x.getbbox(),
                high_bbox=y.getbbox(),
                alpha_delta=y.width * y.height - diff.getchannel("a").histogram()[0],
            )
    return dict(stats=seen, examples=examples)


def material(rows, a, b):
    groups = defaultdict(dict)
    for r in rows:
        if r["status"] != "static_16":
            continue
        m = re.fullmatch(
            r"assets/gregtech/textures/items/materialicons/(.+)/(ingot|plate|stick|dust)[.]png",
            r["path"],
        )
        if m:
            groups[m[1]][m[2]] = r["path"]
    result = {}
    for k, v in groups.items():
        if len(v) != 4:
            continue
        result[k] = {}
        for scale, z in [("lr", a), ("hr", b)]:
            pals = {
                t: {c[:3] for _, c in pixels(z, n).getcolors(1024) if c[3]} for t, n in v.items()
            }
            union = set.union(*pals.values())
            result[k][scale] = dict(
                shared=len(set.intersection(*pals.values())),
                union=len(union),
                gray=all(u == v == w for u, v, w in union),
                colors={t: len(p) for t, p in pals.items()},
            )
    return result


def clusters(rows):
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["family"]].append(r)
    variants = [v for v in by_id.values() if len({r["rgba"] for r in v}) > 1]
    return dict(
        paths=len(rows),
        distinct_rgba=len({r["rgba"] for r in rows}),
        families=len(by_id),
        multi_path=sum(len(v) > 1 for v in by_id.values()),
        multi_path_coverage=sum(len(v) for v in by_id.values() if len(v) > 1),
        variant_groups=len(variants),
        variant_paths=sum(map(len, variants)),
        gray=sum(int(r["gray"]) for r in rows),
        overlay=sum(int(r["overlay"]) for r in rows),
        exact_nn=sum(int(r["nearest"]) for r in rows),
    )


def main(home):
    with (home / "pairs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (REF.parent / "p0/cases.csv").open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    locked = {r["family"] for r in cases if r["family"]}
    paths = {r["path"] for r in cases}
    raw = {r["input_sha256"] for r in cases}
    rgba = {r["input_rgba"] for r in cases}
    statics = [r for r in rows if r["status"] == "static_16"]
    for r in rows:
        r["p0_match"] = int(
            r["family"] in locked or r["path"] in paths or r["lr"] in raw or r["rgba"] in rgba
        )
    locked.update(r["family"] for r in statics if r["p0_match"])
    for r in statics:
        r["p0_match"] = int(r["family"] in locked)
    summary = {}
    guis = {}
    for key, lo, hi in [("A", "26.4.jar", FA), ("B", "mods.zip", FB)]:
        sub = [r for r in rows if r["group"] == key]
        static = [r for r in statics if r["group"] == key]
        counts = Counter(r["status"] for r in sub)
        gui_rows = [r for r in sub if r["category"] == "gui"]
        with ZipFile(home / lo) as a, ZipFile(home / hi) as b:
            guis[key] = gui(gui_rows, a, b)
            if key == "B":
                write(home / "materials.json", material(static, a, b))
            for r in static:
                r["hr_partition"] = partition(pixels(b, r["path"]))
        summary[key] = dict(
            status=counts,
            low=len(sub) - counts["hr_only"],
            high=len(sub) - counts["lr_only"],
            matched=len(sub) - counts["hr_only"] - counts["lr_only"],
            static=clusters(static),
            gui_status=Counter(r["status"] for r in gui_rows),
            p0_static=sum(r["p0_match"] for r in static),
            by_category={
                c: clusters([r for r in static if r["category"] == c]) for c in ("block", "item")
            },
        )
    families = defaultdict(list)
    for r in statics:
        families[r["family"]].append(r)
    variants = [v for v in families.values() if len({r["rgba"] for r in v}) > 1]
    stable = [v for v in variants if len({r["hr_partition"] for r in v}) == 1]
    free = [r for r in statics if not r["p0_match"]]
    summary["combined"] = dict(
        static=clusters(statics),
        after_p0_screen=clusters(free),
        common_families=sum(len({r["group"] for r in v}) > 1 for v in families.values()),
        consistent_hr_variant_groups=len(stable),
        consistent_hr_variant_paths=sum(map(len, stable)),
    )
    with (home / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]) + (["hr_partition"] if "hr_partition" not in rows[0] else []),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    summary["manifest_sha256"] = sha(home / "manifest.csv")
    write(home / "summary.json", summary)
    write(home / "gui.json", guis)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
