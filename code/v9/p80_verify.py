"""Read the completed archive independently, including all decompressed CRCs."""

import argparse, csv, gzip, json, io, zipfile
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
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
    ROOT,
)
from p80_pack import MASK, NAME, TAG, MULTI, decode, topology


def check(ok, n):
    if not ok:
        raise ValueError(n)


def verify(src, archive, routes, out):
    rows = load_inputs(src)
    with gzip.open(routes, "rt") as f:
        log = list(csv.DictReader(f))
    check(len(rows) == len(log) == BASE["png"], "row count")
    report = dict(
        version=TAG,
        pack=archive.name,
        sha256=filehash(archive),
        routes_sha256=filehash(routes),
        bytes=archive.stat().st_size,
        source_sha256=BASE["sha256"],
        models={k: HASHES["weights/" + v] for k, v in MODELS.items()},
        in_game_tested=False,
    )
    count = Counter()
    methods = Counter()
    reasons = Counter()
    models = Counter()
    diffs = Counter()
    with zipfile.ZipFile(archive) as pack, zipfile.ZipFile(src / OLD) as old, zipfile.ZipFile(
        src / EXTRA
    ) as extra, zipfile.ZipFile(src / MAIN) as main:
        sources = {"GTNH": extra, "Modernity": main}
        names = pack.namelist()
        check(
            names == old.namelist() and len(set(names)) == len(names) == BASE["entries"],
            "entry list",
        )
        check({"pack.mcmeta", "pack.png"} <= set(names), "header")
        indexed = {r["path"] for r in rows}
        for n in names:
            if n in indexed:
                continue
            data = pack.read(n)
            if n == "pack.mcmeta":
                m = json.loads(data)
                m0 = json.loads(old.read(n))
                check(m["pack"]["pack_format"] == 1 and "V9" in m["pack"]["description"], n)
                m["pack"]["description"] = m0["pack"]["description"]
                check(m == m0, n)
            else:
                check(data == old.read(n), n)
                count["other_identical"] += 1
                if n.endswith(".png.mcmeta"):
                    count["sidecars_identical"] += 1
        for i, (r, l) in enumerate(zip(rows, log)):
            if i % 10000 == 0:
                print(i, flush=True)
            n = r["path"]
            data = pack.read(n)
            method = l["method"]
            check(
                all(
                    l[k] == r[k]
                    for k in (
                        "path",
                        "source",
                        "input_sha256",
                        "output_sha256",
                        "family",
                        "animated",
                        "width",
                        "height",
                    )
                ),
                n,
            )
            check(l["route"] == route(r) and sha(data) == l["result_sha"], n)
            methods[method] += 1
            if l["reason"]:
                reasons[l["reason"]] += 1
            if method in ("carry", "legacy"):
                check(l["result_sha"] == r["output_sha256"], n)
            if r["action"].startswith("keep"):
                check(sha(data) == r["input_sha256"], n)
                count["protected"] += 1
            if n in BASE["unreadable"]:
                check(method == "carry", n)
                count["non_png_protected"] += 1
                continue
            match = MASK.fullmatch(n)
            if match:
                check(
                    method == "original"
                    and data == extra.read(n)
                    and r["width"] == r["height"] == "32",
                    n,
                )
                count["mask32_" + match[1]] += 1
                if "/TIME-" in n:
                    count["timer_mask32"] += 1
            mult = 1 if match or r["action"].startswith("keep") else 2
            with Image.open(io.BytesIO(data)) as im:
                check(
                    im.format == "PNG"
                    and im.size == (mult * int(r["width"]), mult * int(r["height"])),
                    n,
                )
                im.load()
                count["decoded"] += 1
                if mult == 2:
                    count["doubled"] += 1
            if r["animated"] == "1":
                count["animations_carried"] += 1
            if not eligible(r):
                check(method == ("original" if match else "carry"), n)
                continue
            check(method in ("model", "legacy", "nearest"), n)
            count["static16"] += 1
            x = source(sources, r)
            nn = x.repeat(2, 0).repeat(2, 1)
            y = decode(data)
            check(y[:, :, 3].any() and (not x[:, :, :3].any() or y[:, :, :3].any()), n)
            if method == "model":
                check(l["chosen"] == MODELS[route(r)], n)
                models[route(r)] += 1
            if method == "nearest":
                check(np.array_equal(nn, y), n)
            if MULTI.search(n):
                check(method == "nearest", n)
                count["multi_channel_nn"] += 1
            if not np.array_equal(y[:, :, 3], nn[:, :, 3]):
                check(
                    route(r).endswith("item") and l["risk"] == "0" and topology(nn) == topology(y),
                    n,
                )
                count["permitted_alpha_changes"] += 1
            if not np.array_equal(y, decode(old.read(n))):
                diffs[route(r)] += 1
        check(
            count["static16"] == sum(BASE["static16_model"].values())
            and count["animations_carried"] == BASE["metadata_animation"]
            and count["mask32_integration"] == 120
            and count["mask32_fabrication"] == 90
            and count["timer_mask32"] == 6
            and count["doubled"] + 210 == BASE["size"]["double"],
            "coverage",
        )
        report.update(
            entries=len(names),
            png_paths=len(rows),
            checks=count,
            method=methods,
            reason=reasons,
            model_by_route=models,
            changed_pixels_by_path_count=diffs,
            protected_exceptions=BASE["unreadable"],
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "archive", "routes", "out"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
