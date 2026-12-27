"""Routing boundaries. Results are template candidates, not material or recipe IDs."""

import re
from pathlib import PurePosixPath

GT = "assets/gregtech/textures/blocks/"
TIERS = "ulv|lv|mv|hv|ev|iv|luv|zpm|uv|uhv|uev|uiv|umv|uxv|opv|max"


def machine(path):
    if not path.startswith(GT):
        return ""
    f = PurePosixPath(path)
    name = f.stem.lower()
    if "basicmachines" in f.parts:
        return "basic_overlay"
    if re.fullmatch("machine_(" + TIERS + ")_(top|bottom|side)", name):
        return "tier_face"
    if "coil" in name:
        return "coil"
    if "hatch" in name:
        return "hatch"
    if "casing" in name:
        return "casing"
    if name.startswith("machine_"):
        return "other_machine"
    if name.startswith(("overlay_front", "overlay_side", "overlay_top", "overlay_bottom")):
        return "other_overlay"
    return ""


def role(r):
    path = r["path"]
    m = machine(path)
    n = PurePosixPath(path).stem.lower()
    if m:
        if m in ("basic_overlay", "other_overlay", "hatch"):
            face = re.search("front|side|top|bottom|back", n)
            return ":".join((m, face[0] if face else "other", "glow" if "glow" in n else "surface"))
        if m == "coil":
            return "coil:" + next((s for s in ["foreground", "background"] if s in n), "body")
        if m == "tier_face":
            return m + ":" + n.split("_")[-1]
        return m
    if "/materialicons/" in path:
        return r["category"] + ":materialicons:" + n
    if "overlay" in n:
        return r["category"] + ":overlay"
    if r["category"] == "item":
        for key in (
            "ingot",
            "nugget",
            "dust",
            "plate",
            "rod",
            "stick",
            "gear",
            "screw",
            "bolt",
            "ring",
            "wire",
            "cable",
            "pickaxe",
            "sword",
            "shovel",
            "helmet",
            "chestplate",
            "leggings",
            "boots",
        ):
            if key in n:
                return "item:" + key
    return r["category"]


def sibling(path):
    # Keep states of an identified machine together even when their masks differ.
    f = PurePosixPath(path)
    if machine(path) == "basic_overlay":
        return str(f.parent)
    s = re.sub(
        r"(_active|_inactive|_glow|_overlay|_powered|_unpowered|_on|_off)+$", "", f.stem.lower()
    )
    if machine(path) == "tier_face":
        s = s.rsplit("_", 1)[0]
    return str(f.parent / s)


def reserved(path):
    n = path.lower()
    if "/gregtech/" in n and "/materialicons/" in n:
        part = n.split("/materialicons/")[1].split("/")[:-1]
        return "/".join(part) in {
            "custom/crystallinepinkslime",
            "custom/awakeneddraconium",
            "custom/crudesteel",
            "gem_horizontal",
            "magnetic",
            "shards",
            "custom/draconium",
            "custom/magmatter",
        }
    if "/ic2/" in n and "/items/" in n:
        return bool(re.search("bronze|tin(?!g)|silver", n.split("/")[-1]))
    if "/galaxyspace/" in n:
        return bool(re.search("cobaltum|magnesium", n))
    return "/projectred/" in n and "copper" in n
