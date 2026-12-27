"""P7.6 GT machine layer separation & runtime-tint-safe caching prototype.

Extends `code/v9/p2_roles.py` and `code/v9/p3_reuse.py` for GregTech machines:
1. Separates every machine texture strictly into one of:
   - `chassis` (voltage tier TOP/SIDE/BOTTOM — identical faces share 1 rendered plate,
     all 3 original resource paths are preserved on export)
   - `overlay` (basic/other machine overlays & hatches — NEVER baked into chassis,
     keeps exact alpha mask for in-game runtime layering)
   - `glow` (emissive overlays ending/containing `_glow` — preserved separately)
   - `coil` (`foreground`, `background`, or `full` coil layer)
   - `casing` (firebox, gearbox, pipe, or other machine casings)
2. Preserves exact original resource paths & runtime tinting semantics.
3. Deduplicates identical LR RGBA payloads within the same semantic layer & route
   so redundant GT faces/overlays are rendered only once.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Callable

import numpy as np

GT_PREFIX = "assets/gregtech/textures/blocks/"
TIERS = r"ulv|lv|mv|hv|ev|iv|luv|zpm|uv|uhv|uev|uiv|umv|uxv|opv|max"


def classify_machine_layer(path: str) -> dict[str, str]:
    """Classify a GregTech block texture into semantic layer + cache key."""
    norm = path.replace("\\", "/")
    if not norm.startswith(GT_PREFIX):
        return {"layer": "non_gt", "cache_key": ""}

    p = PurePosixPath(norm)
    stem = p.stem.lower()
    is_glow = "glow" in stem or stem.endswith("_emissive")

    m_tier = re.fullmatch(rf"machine_({TIERS})_(top|bottom|side)", stem)
    if m_tier:
        tier, face = m_tier.group(1), m_tier.group(2)
        return {"layer": "chassis", "tier": tier, "face": face, "cache_key": f"chassis:{tier}"}

    if is_glow:
        return {"layer": "glow", "cache_key": f"glow:{stem}"}

    if "basicmachines" in p.parts:
        return {"layer": "overlay", "cache_key": f"basic_overlay:{stem}"}

    if stem.startswith(("overlay_front", "overlay_side", "overlay_top", "overlay_bottom")) or "hatch" in stem:
        return {"layer": "overlay", "cache_key": f"overlay:{stem}"}

    if "coil" in stem:
        sub = "foreground" if "foreground" in stem else ("background" if "background" in stem else "full")
        return {"layer": "coil", "sub": sub, "cache_key": f"coil:{sub}"}

    if "casing" in stem:
        return {"layer": "casing", "cache_key": f"casing:{stem}"}

    return {"layer": "other_gt", "cache_key": f"other_gt:{stem}"}


def _rgba_sha(arr: np.ndarray) -> str:
    clean = np.asarray(arr, dtype=np.uint8).copy()
    clean[clean[:, :, 3] == 0] = 0
    return hashlib.sha256(clean.tobytes()).hexdigest()


@dataclass
class MachineLayerResult:
    outputs: dict[str, np.ndarray]
    rendered_count: int
    reused_count: int
    layer_counts: dict[str, int]


def process_machine_textures(
    lr_images: dict[str, np.ndarray],
    render_fn: Callable[[np.ndarray, str, str], np.ndarray],
) -> MachineLayerResult:
    """Process GT machine textures with layer separation and exact-pixel dedup.

    `render_fn(lr_rgba, path, layer)` returns a 32x32 RGBA numpy array.
    Guarantees:
    - Original resource paths are ALL preserved in `outputs`.
    - Overlay and glow layers preserve exact 2x nearest alpha (never corrupted or baked).
    - Identical pixels inside the same semantic layer share exactly one render call.
    """
    cache: dict[tuple[str, str], np.ndarray] = {}
    outputs: dict[str, np.ndarray] = {}
    layer_counts: dict[str, int] = defaultdict(int)
    rendered = 0
    reused = 0

    for path in sorted(lr_images):
        arr = np.asarray(lr_images[path], dtype=np.uint8)
        info = classify_machine_layer(path)
        layer = info["layer"]
        layer_counts[layer] += 1

        ckey = (info["cache_key"], _rgba_sha(arr))
        if info["cache_key"] and ckey in cache:
            outputs[path] = cache[ckey].copy()
            reused += 1
            continue

        out = np.asarray(render_fn(arr, path, layer), dtype=np.uint8).copy()
        # Hard safety gate: overlays and glow layers MUST keep exact upscaled alpha
        if layer in ("overlay", "glow"):
            nn_alpha = arr[:, :, 3].repeat(2, axis=0).repeat(2, axis=1)
            out[:, :, 3] = nn_alpha
            out[nn_alpha == 0] = 0

        if info["cache_key"]:
            cache[ckey] = out
        outputs[path] = out.copy()
        rendered += 1

    return MachineLayerResult(
        outputs=outputs,
        rendered_count=rendered,
        reused_count=reused,
        layer_counts=dict(layer_counts),
    )
