"""P3: stateless 16x16 input routing, local pixel selectors and safe fallback.

A caller supplies an independent 2x renderer for individual images. This module
never needs a paired target or a training split. Scope: static RGBA sprites only.
"""

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

import numpy as np
from p2_roles import machine

OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
FORMS = re.compile(
    r"gear|ingot|plate|dust|stick|rod|screw|rotor|foil|bolt|wire|cable|nugget|spring"
)
SKIP = re.compile(
    r"chestplate|template|armor|armour|pattern|shape|cast|mold|mould|fishing|electrode|wand|glow|overlay|mask|broken|plated|potion|powdered|wireless|byproduct|sticky|_on_a_stick|screwdriver|screwgun|staff_rod|_bolt_(effect|head|fletching)"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(x):
    x = x.copy()
    x[x[:, :, 3] == 0] = 0
    return x


def classify(name):
    """Only allow listed forms. Cache keys always include semantic roles."""
    p = PurePosixPath(name)
    n = p.stem.lower()
    m = machine(name)
    if m == "tier_face":
        return "machine:body:" + n.split("_")[1]
    if m in ("basic_overlay", "other_overlay", "hatch"):
        # Identical pixels can still mean different states. Preserve state, face,
        # lighting channel, and exact filename, even for duplicate masks.
        return "machine:" + m + ":" + n
    if m == "coil":
        layer = "background" if "background" in n else "foreground" if "foreground" in n else "full"
        return "machine:coil:" + layer
    if m == "casing":
        part = re.fullmatch(
            "machine_casing_(gearbox|firebox|pipe)_(bronze|steel|titanium|tungstensteel)", n
        )
        return "casing:" + part[1] if part else "machine:casing:" + n
    if m:
        return "machine:" + m + ":" + n
    if {"block", "blocks"}.intersection(p.parts):
        named = re.fullmatch(
            r"(?:white|orange|magenta|light_blue|yellow|lime|pink|gray|light_gray|cyan|purple|blue|brown|green|red|black)_(wool|stained_glass|terracotta|bed_(?:foot|head)_\w+)",
            n,
        )
        if named:
            return "block:" + named[1]
        if n.startswith("corrupt_brick_"):
            return "block:corrupt_brick"
    if not {"item", "items"}.intersection(p.parts) or SKIP.search(n):
        return ""
    if p.parts[1] == "tinker":
        component = re.fullmatch(
            r"[^_]*_(axe_head|sword_blade|battlesign_handle|cutlass_handle|pickaxe_head|hammer_head|shovel_head|tool_rod|largeplate)",
            n,
        )
        if component:
            return "form:tool:" + component[1]
    key = FORMS.search(n)
    if not key:
        return ""
    form = key[0]
    if "materialicons" in p.parts:
        return "form:gt:" + n
    if n.startswith(("gt.rod", "gt.depletedrod")):
        suffix = re.search(r"\d+$", n)
        return (
            "form:fuel:"
            + ("spent" if "depleted" in n else "full")
            + ":"
            + (suffix[0] if suffix else "1")
        )
    if form == "rod" and p.parts[1] == "tinker" and not n.endswith(("_rod", "_toughrod")):
        return ""
    if form == "rod" and "tough" in n:
        form = "toughrod"
    if form == "plate" and "dense" in n:
        form = "denseplate"
    if form == "dust" and "small" in n:
        form = "smalldust"
    return "form:" + form


def nn(x):
    return x.repeat(2, axis=0).repeat(2, axis=1)


def neighbourhood(x):
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return np.stack([nn(padded[1 + i : 17 + i, 1 + j : 17 + j]) for i, j in OFFSETS], axis=2)


@dataclass
class Template:
    index: np.ndarray
    mask: np.ndarray

    @classmethod
    def extract(cls, low, rendered):
        """Encode each output pixel as a local source position, never a donor colour."""
        if low.shape != (16, 16, 4) or rendered.shape != (32, 32, 4):
            raise ValueError("size")
        match = (neighbourhood(low) == rendered[:, :, None, :]).all(axis=-1)
        visible = rendered[:, :, 3] > 0
        if not match.any(axis=2)[visible].all():
            raise ValueError("outside_local_palette")
        return cls(match.argmax(axis=2).astype("uint8"), rendered[:, :, 3].copy())

    def apply(self, other):
        y, x = np.indices(self.index.shape)
        scaled = neighbourhood(other)[y, x, self.index]
        scaled[self.mask == 0] = 0
        if not np.array_equal(scaled[:, :, 3], self.mask):
            raise ValueError("alpha_mismatch")
        return scaled


def normalized(x):
    v = x[:, :, 3] > 0
    a = x[:, :, :3] @ np.array([0.299, 0.587, 0.114])
    result = np.zeros_like(a)
    result[v] = a[v] - a[v].mean()
    return result / max(np.linalg.norm(result), 1e-8)


def partition(x):
    labels = {}
    return tuple(labels.setdefault(bytes(pixel), len(labels)) for pixel in x.reshape(-1, 4))


def compare(a, b, role):
    if not np.array_equal(a[:, :, 3], b[:, :, 3]):
        return None
    if np.array_equal(a, b):
        return "identity"
    if role.startswith("machine:"):
        return None
    if not np.isin(a[:, :, 3], [0, 255]).all():
        return None
    if partition(a) == partition(b):
        return "palette"
    if role.startswith("block:"):
        return None
    corr = (normalized(a) * normalized(b)).sum()
    if corr < (0.88 if role.startswith("casing:") else 0.8):
        return None
    if role.startswith("casing:"):
        mid = (normalized(a[2:-2, 2:-2]) * normalized(b[2:-2, 2:-2])).sum()
        if mid < 0.80:
            return None
    return "local"


def key_for(name, x, mode):
    form = classify(name)
    namespace = name.split("/")[1]
    if form.startswith("machine:"):
        mask = sha(x.tobytes())
    else:
        mask = sha(x[:, :, 3].tobytes())
    return (form, namespace, mode, mask)


def plan(images, mode):
    """Deterministic complete-link matching from LR only, with a central representative."""
    keys = defaultdict(list)
    for n, x in images.items():
        if x.shape != (16, 16, 4) or x.dtype != np.uint8 or not x[:, :, 3].any():
            raise ValueError("Expected nonempty 16x16 RGBA byte input: " + n)
        key = key_for(n, x, mode(n))
        if not key[0]:
            raise ValueError("Unsupported category: " + n)
        keys[key].append(n)
    groups = []
    for key, members in sorted(keys.items()):
        clusters = []
        for n in sorted(members):
            for g in clusters:
                if all(compare(images[n], images[j], key[0]) for j in g):
                    g.append(n)
                    break
            else:
                clusters.append([n])
        for g in clusters:
            profiles = [normalized(images[n]) for n in g]
            center = np.mean(profiles, axis=0)
            anchor = g[int(np.argmax([(p * center).sum() for p in profiles]))]
            groups.append((anchor, g))
    return groups


def reuse(images, mode, render, allow_local=False):
    """render(mapping) returns {name: 32x32 RGBA}. Failed templates render individually."""
    groups = plan(images, mode)
    anchor_inputs = {a: images[a] for a, _ in groups}
    outputs = render(anchor_inputs)
    records = {}
    library = {}
    retry = {}
    for anchor, members in groups:
        seed = images[anchor]
        form = classify(anchor)
        prototype = outputs[anchor]
        records[anchor] = (anchor, "anchor" if len(members) > 1 else "single", "")
        selector = None
        for name in members:
            if name == anchor:
                continue
            x = images[name]
            method = compare(seed, x, form)
            if method == "identity":
                outputs[name] = prototype.copy()
                records[name] = (anchor, method, "")
                continue
            if method == "local" and not allow_local:
                retry[name] = x
                records[name] = (anchor, "individual", "local_disabled")
                continue
            try:
                if selector is None:
                    selector = Template.extract(seed, prototype)
                    if not np.array_equal(selector.apply(seed), canonical(prototype)):
                        raise ValueError("round_trip")
                y = selector.apply(x)
                # Exact palette transfers must preserve all equality classes.
                if method == "palette" and partition(y) != partition(canonical(prototype)):
                    raise ValueError("partition_change")
                if method == "local":
                    # Avoid moving colour across a boundary absent in the donor.
                    delta = (y != nn(x)).any(2)
                    ref = (canonical(prototype) != nn(seed)).any(2)
                    if (delta != ref).mean() > 0.06:
                        raise ValueError("layout_drift")
                outputs[name] = y
                library[anchor] = selector
                records[name] = (anchor, method, "")
            except ValueError as exc:
                retry[name] = x
                records[name] = (anchor, "individual", str(exc))
    if retry:
        outputs.update(render(retry))
    if set(outputs) != set(images):
        raise ValueError("output paths")
    return outputs, records, library
