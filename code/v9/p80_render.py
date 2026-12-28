"""Offline FP32 inference. Input directory contains P0 sources and audit/index.csv."""

import argparse, csv, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = json.loads((ROOT / "reports/v9/p0/baseline.json").read_text())
MAIN, OLD, EXTRA = BASE["sha256"]
MODELS = {
    "new-item": "v9/new-item-p72-clean.pt",
    "new-block": "v9/new-block-p7-clean.pt",
    "gt5-block": "v8.1/gt5-block.pt",
    "gt5-item": "v8.1/gt5-item.pt",
}
HASHES = {
    l.split()[-1]: l.split()[0]
    for l in (ROOT / "weights/SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    if l.strip()
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def filehash(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_inputs(src):
    for name, h in BASE["sha256"].items():
        if filehash(src / name) != h:
            raise ValueError(name)
    index = src / "audit/index.csv"
    if filehash(index) != BASE["index_sha256"]:
        raise ValueError(index)
    with index.open() as f:
        return list(csv.DictReader(f))


def route(r):
    return r["route"].replace("java-", "new-")


def eligible(r):
    return r["animated"] == "0" and r["width"] == r["height"] == "16" and r["action"] == "model"


def source(z, r):
    raw = z[r["source"]].read(r["path"])
    if sha(raw) != r["input_sha256"]:
        raise ValueError(r["path"])
    with Image.open(io.BytesIO(raw)) as im:
        a = np.array(im.convert("RGBA"))
        a[a[:, :, 3] == 0] = 0
    return a


def engine(src, dest, batch, threads):
    import torch
    from torch.nn import functional as F
    import p4_data, net8
    from p6_train import premul_to_rgba_u8

    torch.set_num_threads(threads)
    rows = load_inputs(src)
    dest.mkdir(parents=True, exist_ok=True)
    z = {"Modernity": zipfile.ZipFile(src / MAIN), "GTNH": zipfile.ZipFile(src / EXTRA)}
    t = time.monotonic()
    with torch.inference_mode():
        for rt, fn in MODELS.items():
            name = "weights/" + fn
            if filehash(ROOT / name) != HASHES[name]:
                raise ValueError(name)
            rec = torch.load(ROOT / name, weights_only=True, map_location="cpu")
            net = net8.restore(rec.get("net", rec), "cpu").eval()
            items = [r for r in rows if eligible(r) and route(r) == rt]
            perms = net8.permissions([r["path"] for r in items], "cpu").flatten().tolist()
            uniq = {}
            keys = []
            for r, ok in zip(items, perms):
                key = r["input_rgba"] + str(int(ok and rt.endswith("item")))
                uniq.setdefault(key, r)
                keys.append(key)
            ids = list(uniq.values())
            out = np.empty((len(ids), 32, 32, 4), np.uint8)
            print(rt, len(items), len(ids), flush=True)
            for i in range(0, len(ids), batch):
                rr = ids[i : i + batch]
                x = (
                    torch.from_numpy(np.stack([source(z, r) for r in rr]))
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255
                )
                x[:, :3] *= x[:, 3:]
                prior = F.interpolate(x, scale_factor=2, mode="nearest")
                permit = net8.permissions([r["path"] for r in rr], "cpu")
                candidate = net8.render(net(x, prior), x, prior, permit, rt.endswith("item"))
                if not torch.isfinite(candidate).all():
                    raise ValueError("non-finite")
                out[i : i + len(rr)] = np.stack([premul_to_rgba_u8(a) for a in candidate])
                if i % (batch * 16) == 0:
                    print(rt, i, round(time.monotonic() - t, 2), flush=True)
            lookup = {k: i for i, k in enumerate(uniq)}
            np.savez(
                dest / (rt + ".npz"),
                paths=[r["path"] for r in items],
                images=out,
                ids=[lookup[k] for k in keys],
                model=HASHES[name],
            )
            print("saved", rt, round(time.monotonic() - t, 2), flush=True)
    for f in z.values():
        f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    engine(**vars(p.parse_args()))
