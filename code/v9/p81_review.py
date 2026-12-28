"""Build a portable, private review page from the exact verified archive."""

import argparse, base64, csv, gzip, json, zipfile, random, re
from pathlib import Path
from p80_render import ROOT, MAIN, EXTRA, OLD, filehash, sha


def b64(b):
    return base64.b64encode(b).decode("ascii")


def sample(records):
    rng = random.Random(904)
    order = list(records)
    rng.shuffle(order)
    picked = {}

    def take(label, k, test):
        if k <= 0:
            return
        for n in order:
            if n not in picked and test(n, records[n]):
                picked[n] = label
                k -= 1
                if not k:
                    return

    take("计时门", 1, lambda n, r: n.endswith("integration/surface/TIME-0.png"))
    take("多孔管", 2, lambda n, r: "pipeQuadruple" in n and "gregtech/" in n)
    take("金属锭", 6, lambda n, r: "/ic2/" in n and "itemIngot" in n)
    for form in ("ingot", "plate", "stick", "dust", "wireFine"):
        n = f"assets/gregtech/textures/items/materialicons/METALLIC/{form}.png"
        if n in records:
            picked[n] = "GT 金属系列"
    take(
        "机器面板",
        5,
        lambda n, r: "gregtech/" in n and "OVERLAY_FRONT" in n and r["method"] == "model",
    )
    take("外壳", 4, lambda n, r: "MACHINE_CASING" in n and r["method"] == "model")
    take(
        "管线",
        4,
        lambda n, r: re.search("cable|pipe", n, re.I) and r["method"] in ("legacy", "nearest"),
    )
    take("矿石", 5, lambda n, r: re.search("/ore", n, re.I) and r["method"] == "model")
    take(
        "界面",
        3,
        lambda n, r: r["reason"] == "ui_2x"
        and 90 <= int(r["width"]) <= 256
        and 90 <= int(r["height"]) <= 256,
    )
    take(
        "动画",
        3,
        lambda n, r: r["animated"] == "1"
        and r["width"] == "16"
        and 2 <= int(r["frames"]) <= 24
        and int(r["height"]) == 16 * int(r["frames"])
        and r["reason"] == "animation",
    )
    with gzip.open(ROOT / "reports/v9/p2/train.csv.gz", "rt") as f:
        train = {r["path"]: r["lr"] for r in csv.DictReader(f)}
    for rt in ("new-item", "new-block", "gt5-item", "gt5-block"):
        ok = lambda n, r: r["method"] == "model" and r["route"] == rt and int(r["delta_px"]) >= 10
        take("常规抽查", 7, lambda n, r: ok(n, r) and train.get(n) == r["input_sha256"])
        take("差异抽查", 3, ok)
    take(
        "随机抽查", 80 - len(picked), lambda n, r: r["method"] == "model" and int(r["delta_px"]) > 0
    )
    return picked


def build(src, archive, routes, summary, out):
    q = json.loads(summary.read_text())
    if filehash(archive) != q["sha256"] or filehash(routes) != q["routes_sha256"]:
        raise ValueError("wrong QA record")
    with gzip.open(routes, "rt") as f:
        records = {r["path"]: r for r in csv.DictReader(f)}
    picked = sample(records)
    images = {}
    index = []
    families = {}
    with zipfile.ZipFile(src / MAIN) as main, zipfile.ZipFile(
        src / EXTRA
    ) as extra, zipfile.ZipFile(src / OLD) as old, zipfile.ZipFile(archive) as beta:
        for n, r in records.items():
            hashes = [r[k] for k in ("input_sha256", "output_sha256", "result_sha")]
            idx = families.setdefault(r["family"], len(families) + 1) if r["family"] else 0
            index.append(
                [
                    n,
                    r["route"],
                    r["chosen"],
                    r["method"],
                    idx,
                    r["animated"] == "1",
                    r["source"],
                    *hashes,
                ]
            )
            if n not in picked:
                continue
            raw = [z.read(n) for z in ((main if r["source"] == "Modernity" else extra), old, beta)]
            if list(map(sha, raw)) != hashes:
                raise ValueError(n)
            anim = {}
            if r["animated"] == "1" and n + ".mcmeta" in beta.NameToInfo:
                anim = json.loads(beta.read(n + ".mcmeta"))["animation"]
            images[n] = [list(map(b64, raw)), anim]
    info = dict(pack=q["sha256"], picks=picked, images=images)
    blob = b64(
        gzip.compress(
            json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode(),
            compresslevel=2,
            mtime=0,
        )
    )
    html = (
        Path(__file__)
        .with_name("p81_review.html")
        .read_text()
        .replace("__INDEX__", blob)
        .replace("__CONFIG__", json.dumps(info, ensure_ascii=False).replace("<", r"\u003c"))
    )
    out.write_text(html)
    print(out, len(picked), len(images), len(index), out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["src", "archive", "routes", "summary", "out"]:
        p.add_argument(n, type=Path)
    build(**vars(p.parse_args()))
