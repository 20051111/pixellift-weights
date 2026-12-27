"""Pin archives, validate versions and inventory GTNH assets. Never run mod code."""

import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from audit_gtnh import sha

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "reports/v9/p1"
JARS = ["26.4.jar", "26.4.1.jar"]
FA = "Faithful.32x.-.26.4.zip"
FB = "GTNH-Faithful-x32.v2.2.1.zip"


def write(p, obj):
    p.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def digest(b):
    return hashlib.sha256(b).hexdigest()


def assets(z):
    return {
        n
        for n in z.namelist()
        if n.startswith("assets/minecraft/textures/") and n.lower().endswith((".png", ".mcmeta"))
    }


def prepare(home):
    lock = json.loads((REF / "sources.json").read_text())
    for name, spec in lock.items():
        if sha(home / name) != spec["sha256"]:
            raise ValueError(name)
    with ZipFile(home / JARS[0]) as a, ZipFile(home / JARS[1]) as b, ZipFile(home / FA) as f:
        for z in (a, b):
            v = json.loads(z.read("version.json"))
            pack = json.loads(f.read("pack.mcmeta"))["pack"]
            if (
                not v["stable"]
                or not pack["min_format"]
                <= v["pack_version"]["resource_major"]
                <= pack["max_format"]
            ):
                raise ValueError(v["id"])
        paths = assets(a)
        if paths != assets(b) or any(a.read(n) != b.read(n) for n in paths):
            raise ValueError("Patch is not identical")
    with ZipFile(home / FB) as f:
        meta = json.loads(f.read("pack.mcmeta"))["gtnh_resource_pack_updater"]
        if (meta["pack_version"], meta["pack_game_version"]) != ("2.2.1", "2.9.X"):
            raise ValueError(meta)
    origins, hashes, conflict = {}, {}, set()
    with ZipFile(home / "gtnh.zip") as z, ZipFile(home / "mods.zip", "w") as dest:
        jars = sorted(
            n
            for n in z.namelist()
            if n.startswith("GT New Horizons 2.9.3/.minecraft/mods/") and n.endswith(".jar")
        )
        for jar in jars:
            with ZipFile(io.BytesIO(z.read(jar))) as mod:
                for entry in mod.infolist():
                    n = entry.filename
                    if not n.startswith("assets/") or not n.lower().endswith(
                        (".png", ".png.mcmeta")
                    ):
                        continue
                    if ".." in n.split("/") or "\\" in n:
                        raise ValueError(n)
                    raw = mod.read(entry)
                    origins.setdefault(n, []).append(jar.split("/")[-1])
                    h = digest(raw)
                    if n not in hashes:
                        hashes[n] = h
                        dest.writestr(n, raw)
                    elif hashes[n] != h:
                        conflict.add(n)
    write(home / "origins.json", origins)
    stats = dict(
        patch_identical_paths=len(paths),
        mod_jars=len(jars),
        duplicate_entries=sum(len(t) - 1 for t in origins.values()),
        conflicts=sorted(conflict),
        matching_scope="exact asset path",
    )
    write(home / "sources-audit.json", stats)
    print(len(paths), len(jars), len(origins), len(conflict))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
