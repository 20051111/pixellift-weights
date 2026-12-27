"""Revalidate P1 records and cache verified pixels outside the repository."""

import csv, gzip, io, json, sys, zlib
from pathlib import Path
from contextlib import ExitStack
from zipfile import ZipFile
import numpy as np
from PIL import Image
from p1_sources import FA, FB, REF, digest, write


def readrows(file):
    return list(csv.DictReader(io.StringIO(file.read_bytes().decode("utf8"))))


def unpack(b):
    with Image.open(io.BytesIO(b)) as im:
        im.load()
        return np.array(im.convert("RGBA"))


def profile_check(b):
    """Do not reinterpret colour. Test a disposable stream without bad ancillary iCCP."""
    i = 8
    parts = [b[:8]]
    dropped = 0
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        return "header"
    while i < len(b):
        j = i + 8 + int.from_bytes(b[i : i + 4], "big")
        if j + 4 > len(b):
            return "truncated"
        if zlib.crc32(b[i + 4 : j]) != int.from_bytes(b[j : j + 4], "big"):
            if b[i + 4 : i + 8] != b"iCCP":
                return "another_bad_chunk"
            dropped += 1
        else:
            parts.append(b[i : j + 4])
        i = j + 4
    if dropped != 1:
        return "profile_count"
    clean = b"".join(parts)
    try:
        with Image.open(io.BytesIO(clean)) as im:
            im.verify()
        a = unpack(clean)
    except Exception:
        return "decode"
    return "readable_without_profile" if a.shape == (32, 32, 4) else "size_review"


def sequence(side, size):
    a = json.loads(side.decode("utf-8-sig"))["animation"]
    w, h = size
    if not isinstance(a, dict) or "height" in a or "width" in a or h % w:
        return None
    count = h // w
    base = a.get("frametime", 1)
    frames = a.get("frames") or list(range(count))
    if not isinstance(frames, list) or type(base) != int or base < 1:
        return None
    out = []
    for f in frames:
        idx, duration = (f, base) if type(f) == int else (f.get("index"), f.get("time", base))
        if type(idx) != int or type(duration) != int or not 0 <= idx < count or duration <= 0:
            return None
        out.append((idx, duration))
    return (count, bool(a.get("interpolate", False)), out)


def run(home, p0):
    dest = home / "p2"
    dest.mkdir(exist_ok=True)
    data = gzip.decompress((REF / "manifest.csv.gz").read_bytes())
    if digest(data) != json.loads((REF / "summary.json").read_text())["manifest_sha256"]:
        raise ValueError("P1")
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    pts = readrows(REF.parent / "p0/cases.csv")
    low = []
    high = []
    test = []
    extras = []
    with ExitStack() as stack:

        def archive(p):
            return stack.enter_context(ZipFile(p))

        z = {
            "A": (archive(home / "26.4.jar"), archive(home / FA)),
            "B": (archive(home / "mods.zip"), archive(home / FB)),
        }
        raw = {
            "GTNH": archive(p0 / "PixelLift-GTNH-input.zip"),
            "Modernity": archive(p0 / "Modernity-29x-2d265ed.zip"),
        }
        for r in pts:
            if r["width"] == r["height"] == "16" and r["family"]:
                b = raw[r["source"]].read(r["path"])
                if digest(b) != r["input_sha256"]:
                    raise ValueError(r["case"])
                test.append(unpack(b))
        for r in rows:
            n = r["path"]
            a, b = z[r["group"]]
            s = r["status"]
            if s == "static_16":
                for x, k, arr, dim in ((a, "lr", low, 16), (b, "hr", high, 32)):
                    buf = x.read(n)
                    if digest(buf) != r[k]:
                        raise ValueError(n)
                    pix = unpack(buf)
                    if pix.shape != (dim, dim, 4):
                        raise ValueError(n)
                    pix[pix[:, :, 3] == 0] = 0
                    arr.append(pix)
            elif s in ("decode_review", "animation", "gui_2x"):
                reason = "component_review"
                if s == "decode_review":
                    reason = profile_check(b.read(n))
                else:
                    for zf, key in [(a, "lr"), (b, "hr")]:
                        if digest(zf.read(n)) != r[key]:
                            raise ValueError(n)
                        if r["low_meta" if key == "lr" else "high_meta"] != (
                            digest(zf.read(n + ".mcmeta")) if n + ".mcmeta" in zf.NameToInfo else ""
                        ):
                            raise ValueError(n)
                if s == "animation":
                    try:
                        f = sequence(a.read(n + ".mcmeta"), (int(r["w"]), int(r["h"])))
                        g = sequence(b.read(n + ".mcmeta"), (int(r["W"]), int(r["H"])))
                        reason = "matching_timeline" if f and f == g else "check_timeline"
                    except (ValueError, TypeError, KeyError, AttributeError):
                        reason = "check_timeline"
                if s == "gui_2x" and (r["low_meta"] or r["high_meta"]):
                    reason = "check_gui_metadata"
                extras.append([r["group"], n, reason])
    np.savez(dest / "pixels.npz", low=np.stack(low), high=np.stack(high), test=np.stack(test))
    write(dest / "extra.json", extras)
    print(len(low), len(test), len(extras))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
