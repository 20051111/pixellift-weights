"""P7.1 inference-time unknown-series LR template reuse & auto-recolor.

Solves the limitation observed in P7 (where train-only LayeredTemplate had 0 hits on
held-out GTNH families like Dreamcraft heavy-duty alloy ingots T4-T9 because P2
isolated the entire family together into validation).

Design guarantees:
- ZERO hardcoded filenames
- ZERO validation/test Faithful 32x32 target access
- Clusters unknown same-shape families strictly from 16x16 LR inputs
- Renders only the single central anchor via the clean neural model (1x inference)
- Separates fixed invariant LR pixels vs variable color-role LR coordinates purely
  from the LR series, locks the 32x32 silhouette & fixed structural regions across
  the whole series, and recolors only the variable pixels from each member's LR input
- Guarantees `alpha_shapes == 1` and `varying_outside_detected_band == 0` within a series
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

import p7_template as pt


def _local_lr_roles(lr_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """From N same-alpha 16x16 LR images, separate fixed vs variable role pixels.

    Returns:
        lr_alpha: (16, 16) uint8 shared alpha mask
        fixed_lr: (16, 16) bool invariant visible LR pixels
        role_map_16: (16, 16) int32 (-1 for bg/fixed, 0..R-1 for variable role ID)
        role_coords: list[(y, x)] representative LR coord per variable role
    """
    lrs = [pt.canonical_rgba(x) for x in lr_list]
    lr_alpha = lrs[0][:, :, 3]
    stack = np.stack(lrs, axis=0)  # (N, 16, 16, 4)
    vis = lr_alpha > 0
    varying = np.any(stack != stack[0:1], axis=(0, 3)) & vis
    fixed_lr = vis & ~varying

    role_map_16 = np.full((16, 16), -1, dtype=np.int32)
    role_coords: list[tuple[int, int]] = []
    if varying.any():
        ys, xs = np.where(varying)
        traj = stack[:, ys, xs, :].transpose(1, 0, 2).reshape(len(ys), -1)
        unique_traj, inv = np.unique(traj, axis=0, return_inverse=True)
        role_map_16[ys, xs] = inv.astype(np.int32)
        for rid in range(len(unique_traj)):
            idx = int(np.where(inv == rid)[0][0])
            role_coords.append((int(ys[idx]), int(xs[idx])))
    return lr_alpha, fixed_lr, role_map_16, role_coords


def _extract_anchor_32_role_map(
    anchor_lr: np.ndarray,
    anchor_hr: np.ndarray,
    role_map_16: np.ndarray,
    num_roles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map every visible 32x32 pixel of the anchor render to fixed (-1) or a role ID (0..R-1).

    For each 32x32 pixel, finds which pixel in the local 3x3 LR neighbourhood matches
    the anchor render's exact RGB colour (since strict `net8.render` always picks from
    the local 3x3 palette!). If that source LR pixel belongs to a variable role, the
    32x32 output pixel inherits that role ID; otherwise it is locked as fixed geometry.
    """
    a_lr = pt.canonical_rgba(anchor_lr)
    a_hr = pt.canonical_rgba(anchor_hr)
    vis32 = a_hr[:, :, 3] > 0

    nb_rgba = pt.neighbourhood_3x3(a_lr)  # (32, 32, 9, 4)
    role_padded = np.pad(role_map_16, 1, mode="edge")
    nb_role = np.stack(
        [
            role_padded[1 + dy : 17 + dy, 1 + dx : 17 + dx].repeat(2, axis=0).repeat(2, axis=1)
            for dy, dx in pt.OFFSETS
        ],
        axis=2,
    )  # (32, 32, 9)

    exact_match = (nb_rgba[:, :, :, :3] == a_hr[:, :, None, :3]).all(axis=-1) & (nb_rgba[:, :, :, 3] > 0)
    # Prefer assigning to center pixel (index 0) or first exact match; if multiple matches exist
    # and ANY matching source pixel is in a variable role, prefer the closest matching source pixel
    # whose role matches — avoiding bleeding fixed metallic pixels into variable bands.
    role_map_32 = np.full((32, 32), -1, dtype=np.int32)
    ys, xs = np.where(vis32)
    for y, x in zip(ys, xs):
        matches = np.where(exact_match[y, x])[0]
        if matches.size == 0:
            # Fallback to parent 2x2 block role if color was blended
            role_map_32[y, x] = int(role_map_16[y // 2, x // 2])
            continue
        # If the direct parent LR pixel matches and has a valid color, trust it first!
        if 0 in matches:
            role_map_32[y, x] = int(nb_role[y, x, 0])
        else:
            role_map_32[y, x] = int(nb_role[y, x, matches[0]])

    # Safety: ensure role IDs are bounded
    if num_roles == 0:
        role_map_32[:] = -1
    return role_map_32, a_hr[:, :, 3].copy()


def lr_cycle_error(lr16: np.ndarray, hr32: np.ndarray) -> float:
    """Compute exact 2x2 downsample cycle consistency error (LR-only, zero HR target needed!)."""
    a = pt.canonical_rgba(lr16).astype(np.float32)
    b = pt.canonical_rgba(hr32).astype(np.float32)
    b_down = b.reshape(16, 2, 16, 2, 4).mean(axis=(1, 3))
    return float(np.abs(a - b_down).mean())


@dataclass
class InferenceSeriesResult:
    outputs: dict[str, np.ndarray]
    modes: dict[str, str]
    series_count: int
    reused_count: int
    series_meta: list[dict]
    member_to_anchor: dict[str, str]


def render_with_lr_series_templates(
    lr_images: dict[str, np.ndarray],
    render_single: Callable[[np.ndarray, str], np.ndarray],
    corr_threshold: float = 0.85,
    min_shared_frac: float = 0.55,
    min_fixed_frac: float = 0.55,
    max_roles: int = 24,
) -> InferenceSeriesResult:
    """Apply unknown-series template synthesis strictly from LR inputs (no HR leakage!).

    Uses conservative structural gates so only high-confidence shared-body series
    (e.g. heavy-duty alloy ingots with invariant body & small variable color belt)
    reuse the anchor's 32x32 geometry; loosely matched sprites fall back to neural.
    """
    canon = {k: pt.canonical_rgba(v) for k, v in lr_images.items()}
    by_alpha: dict[bytes, list[str]] = defaultdict(list)
    for name in sorted(canon):
        arr = canon[name]
        if arr.shape == (16, 16, 4) and (arr[:, :, 3] > 0).any():
            by_alpha[arr[:, :, 3].tobytes()].append(name)

    outputs: dict[str, np.ndarray] = {}
    modes: dict[str, str] = {}
    series_meta: list[dict] = []
    member_to_anchor: dict[str, str] = {}
    series_count = 0
    reused_count = 0

    for names in by_alpha.values():
        if len(names) < 2:
            for n in names:
                outputs[n] = pt.canonical_rgba(render_single(canon[n], n))
                modes[n] = "neural:singleton"
            continue

        clusters: list[list[str]] = []
        norms = {n: pt.normalized_lum(canon[n]) for n in names}
        vis_count = max(int((canon[names[0]][:, :, 3] > 0).sum()), 1)

        def compatible(a: str, b: str) -> bool:
            ia, ib = canon[a], canon[b]
            same_rgb = (ia[:, :, :3] == ib[:, :, :3]).all(axis=-1) & (ia[:, :, 3] > 0)
            shared_frac = float(same_rgb.sum()) / vis_count
            corr = float((norms[a] * norms[b]).sum())
            return shared_frac >= min_shared_frac or corr >= corr_threshold

        for n in names:
            for g in clusters:
                if all(compatible(n, j) for j in g):
                    g.append(n)
                    break
            else:
                clusters.append([n])

        for g in clusters:
            if len(g) < 2:
                n = g[0]
                outputs[n] = pt.canonical_rgba(render_single(canon[n], n))
                modes[n] = "neural:singleton"
                continue

            lrs = [canon[n] for n in g]
            lr_alpha, fixed_lr, role_map_16, role_coords = _local_lr_roles(lrs)

            # Reject loosely matched clusters — keep `member_to_anchor` for grid-gate voting!
            profiles = [norms[n] for n in g]
            center = np.mean(profiles, axis=0)
            anchor_idx = int(np.argmax([float((p * center).sum()) for p in profiles]))
            anchor_name = g[anchor_idx]
            for n in g:
                member_to_anchor[n] = anchor_name

            vis_n = max(int((lr_alpha > 0).sum()), 1)
            fixed_frac = float(fixed_lr.sum()) / vis_n
            if fixed_frac < min_fixed_frac or len(role_coords) > max_roles:
                for n in g:
                    outputs[n] = pt.canonical_rgba(render_single(canon[n], n))
                    modes[n] = "neural:low_fixed_frac"
                continue
            anchor_lr = canon[anchor_name]

            # Render ONLY the anchor once with the neural model
            anchor_hr = pt.canonical_rgba(render_single(anchor_lr, anchor_name))
            if anchor_hr.shape != (32, 32, 4):
                for n in g:
                    outputs[n] = pt.canonical_rgba(render_single(canon[n], n))
                    modes[n] = "neural:bad_anchor_shape"
                continue

            role_map_32, locked_alpha_32 = _extract_anchor_32_role_map(
                anchor_lr, anchor_hr, role_map_16, len(role_coords)
            )
            fixed_mask_32 = (locked_alpha_32 > 0) & (role_map_32 < 0)
            series_count += 1
            series_meta.append(
                {
                    "anchor": anchor_name,
                    "size": len(g),
                    "fixed_lr_frac": round(fixed_frac, 4),
                    "num_roles": len(role_coords),
                    "fixed_px_32": int(fixed_mask_32.sum()),
                    "var_px_32": int((role_map_32 >= 0).sum()),
                }
            )

            outputs[anchor_name] = anchor_hr
            modes[anchor_name] = "series_anchor"
            member_to_anchor[anchor_name] = anchor_name
            for n in g:
                if n == anchor_name:
                    continue
                cur_lr = canon[n]
                # Start from locked anchor 32x32 geometry
                out = np.zeros((32, 32, 4), dtype=np.uint8)
                out[fixed_mask_32] = anchor_hr[fixed_mask_32]
                # Recolor ONLY variable role pixels from this member's LR colour
                for rid, (ry, rx) in enumerate(role_coords):
                    c = cur_lr[ry, rx].copy()
                    c[3] = 255
                    out[role_map_32 == rid] = c
                out[:, :, 3] = locked_alpha_32
                out[out[:, :, 3] == 0] = 0
                outputs[n] = out
                modes[n] = "series_recolor"
                member_to_anchor[n] = anchor_name
                reused_count += 1

    return InferenceSeriesResult(
        outputs=outputs,
        modes=modes,
        series_count=series_count,
        reused_count=reused_count,
        series_meta=series_meta,
        member_to_anchor=member_to_anchor,
    )
