"""P7.1 deterministic regular-pattern / crisp-grid preservation gate (LR-only).

Addresses the P6.3 & P7 evaluation finding:
- On repeating regular grids / crosshairs / checkerboards (e.g. `biomeradar` 15 items,
  `itemAdsorptionFilterDirty`), Nearest 2x dramatically outperforms neural models
  (radar: NN `2.4394` vs V8.1 `14.1557` vs P7 `9.4324`).

Strictly LR-based, zero hardcoded filenames, zero target leakage!
Computes three simple structural signals on the 16x16 LR sprite:
1. `checker_score`: fraction of interior visible pixels participating in alternating
   1px horizontal or vertical stripe/checkerboard patterns.
2. `symmetry_score`: bilateral H or V mirror consistency of the LR visible mask & luma.
3. `axis_edge_score`: concentration of sharp gradients strictly on horizontal/vertical
   axes (as opposed to organic diagonals).

When a sprite passes the conservative regular-grid gate AND the neural output
introduces excess local speckle/fragmentation relative to Nearest 2x, return Nearest 2x.
"""

from __future__ import annotations

import numpy as np

import p7_template as pt


def _luminance(arr: np.ndarray) -> np.ndarray:
    rgb = arr[:, :, :3].astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def grid_metrics_16(lr_rgba: np.ndarray) -> dict[str, float]:
    """Compute LR-only regular-grid / checkerboard / symmetry indicators."""
    arr = pt.canonical_rgba(lr_rgba)
    if arr.shape != (16, 16, 4):
        return {"checker": 0.0, "symmetry": 0.0, "axis_ratio": 0.0, "vis_frac": 0.0}

    vis = arr[:, :, 3] > 0
    vis_n = int(vis.sum())
    if vis_n < 64:
        return {"checker": 0.0, "symmetry": 0.0, "axis_ratio": 0.0, "vis_frac": vis_n / 256.0}

    lum = _luminance(arr)
    # 1. Alternating 1px horizontal/vertical contrast (stripes, grids, checkerboards)
    h_alt = (
        np.abs(lum[:, 1:-1] - lum[:, :-2]) > 14.0
    ) & (
        np.abs(lum[:, 1:-1] - lum[:, 2:]) > 14.0
    ) & (
        np.sign(lum[:, 1:-1] - lum[:, :-2]) == np.sign(lum[:, 1:-1] - lum[:, 2:])
    ) & vis[:, 1:-1] & vis[:, :-2] & vis[:, 2:]
    v_alt = (
        np.abs(lum[1:-1, :] - lum[:-2, :]) > 14.0
    ) & (
        np.abs(lum[1:-1, :] - lum[2:, :]) > 14.0
    ) & (
        np.sign(lum[1:-1, :] - lum[:-2, :]) == np.sign(lum[1:-1, :] - lum[2:, :])
    ) & vis[1:-1, :] & vis[:-2, :] & vis[2:, :]
    checker = float((h_alt.sum() + v_alt.sum()) / max(2.0 * vis_n, 1.0))

    # 2. Bilateral symmetry (H or V) on normalized luminance & mask
    norm = pt.normalized_lum(arr)
    h_sym = float((norm * norm[:, ::-1]).sum())
    v_sym = float((norm * norm[::-1, :]).sum())
    alpha_f = vis.astype(np.float32)
    ha_sym = float((alpha_f * alpha_f[:, ::-1]).sum() / max(vis_n, 1))
    va_sym = float((alpha_f * alpha_f[::-1, :]).sum() / max(vis_n, 1))
    symmetry = max(h_sym * ha_sym, v_sym * va_sym)

    # 3. Axis-aligned edge dominance (high for rectangular grids/radars/filters)
    dx = np.abs(lum[:, 1:] - lum[:, :-1]) * (vis[:, 1:] & vis[:, :-1])
    dy = np.abs(lum[1:, :] - lum[:-1, :]) * (vis[1:, :] & vis[:-1, :])
    d1 = np.abs(lum[1:, 1:] - lum[:-1, :-1]) * (vis[1:, 1:] & vis[:-1, :-1])
    d2 = np.abs(lum[1:, :-1] - lum[:-1, 1:]) * (vis[1:, :-1] & vis[:-1, 1:])
    axis_e = float(dx.mean() + dy.mean())
    diag_e = float(d1.mean() + d2.mean())
    axis_ratio = axis_e / max(axis_e + diag_e, 1e-6)

    return {
        "checker": round(checker, 4),
        "symmetry": round(symmetry, 4),
        "axis_ratio": round(axis_ratio, 4),
        "vis_frac": round(vis_n / 256.0, 4),
    }


def _shredding_score(arr32: np.ndarray) -> float:
    """Measure local 1px high-frequency fragmentation in 32x32 output."""
    vis = arr32[:, :, 3] > 0
    lum = _luminance(arr32)
    gx = np.abs(np.diff(lum, axis=1)) * (vis[:, 1:] & vis[:, :-1])
    gy = np.abs(np.diff(lum, axis=0)) * (vis[1:, :] & vis[:-1, :])
    return float(gx.mean() + gy.mean())


def should_preserve_nearest_grid(
    lr_rgba: np.ndarray,
    neural_hr32: np.ndarray | None = None,
    min_checker: float = 0.22,
    min_symmetry: float = 0.55,
    min_vis_frac: float = 0.45,
    require_shred_check: bool = False,
) -> tuple[bool, dict]:
    """Pure-LR regular-grid / checkerboard / radar detector (zero neural-noise dependency!).

    In P7.5, neural outputs became slightly smoother on radar textures (`14.16 -> 8.38`),
    causing the old `hr_shred > 1.15 * nn_shred` check to stop firing even though Nearest 2x
    remained vastly sharper (`2.4394`). Setting `require_shred_check=False` (default)
    decouples detection strictly to LR geometry.
    """
    m = grid_metrics_16(lr_rgba)
    is_grid = (
        (m["checker"] >= min_checker and m["vis_frac"] >= min_vis_frac)
        or (m["symmetry"] >= min_symmetry and m["checker"] >= 0.12 and m["vis_frac"] >= 0.68)
        or (m["symmetry"] >= 0.78 and m["axis_ratio"] >= 0.46 and m["vis_frac"] >= 0.75)
    )
    if not is_grid:
        return False, m
    if require_shred_check and neural_hr32 is not None:
        nn32 = pt.nn2(pt.canonical_rgba(lr_rgba))
        nn_shred = _shredding_score(nn32)
        hr_shred = _shredding_score(pt.canonical_rgba(neural_hr32))
        m["nn_shred"] = round(nn_shred, 3)
        m["hr_shred"] = round(hr_shred, 3)
        return hr_shred > nn_shred * 1.15, m
    return True, m


def cluster_lr_for_grid_gate(
    lr_map: dict[str, np.ndarray],
    corr_threshold: float = 0.72,
) -> dict[str, str]:
    """Cluster same-alpha LR sprites purely for grid-gate majority voting.

    Decoupled from `p71_series_template`'s strict structural threshold (0.85) so
    multi-frame regular-grid series (e.g. animated/changing radar readouts) still
    vote together even when individual frames differ in internal indicators.
    """
    by_alpha: dict[bytes, list[str]] = {}
    for name in sorted(lr_map):
        arr = pt.canonical_rgba(lr_map[name])
        if arr.shape == (16, 16, 4) and (arr[:, :, 3] > 0).any():
            by_alpha.setdefault(arr[:, :, 3].tobytes(), []).append(name)

    member_to_anchor: dict[str, str] = {}
    for names in by_alpha.values():
        if len(names) < 2:
            continue
        norms = {n: pt.normalized_lum(pt.canonical_rgba(lr_map[n])) for n in names}
        clusters: list[list[str]] = []
        for n in names:
            for g in clusters:
                if all(float((norms[n] * norms[j]).sum()) >= corr_threshold for j in g):
                    g.append(n)
                    break
            else:
                clusters.append([n])
        for g in clusters:
            if len(g) >= 2:
                anchor = g[0]
                for m in g:
                    member_to_anchor[m] = anchor
    return member_to_anchor


def apply_series_grid_gate(
    lr_map: dict[str, np.ndarray],
    hr_map: dict[str, np.ndarray],
    series_meta: list[dict] | None = None,
    member_to_anchor: dict[str, str] | None = None,
    corr_threshold: float = 0.72,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Apply LR-only regular-grid gate with decoupled series-level majority voting."""
    if member_to_anchor is None:
        member_to_anchor = cluster_lr_for_grid_gate(lr_map, corr_threshold=corr_threshold)
    individual_hits: dict[str, dict] = {}
    for p, lr_arr in lr_map.items():
        if p not in hr_map:
            continue
        hit, meta = should_preserve_nearest_grid(lr_arr, hr_map[p])
        if hit:
            individual_hits[p] = meta

    # Aggregate votes per series anchor
    series_members: dict[str, list[str]] = {}
    for p, anc in member_to_anchor.items():
        series_members.setdefault(anc, []).append(p)

    preserved_anchors: set[str] = set()
    for anc, members in series_members.items():
        if len(members) < 2:
            continue
        votes = sum(1 for m in members if m in individual_hits)
        if anc in individual_hits or (votes >= 2 and votes / len(members) >= 0.13):
            preserved_anchors.add(anc)

    out_map: dict[str, np.ndarray] = {}
    hit_records: list[dict] = []
    for p, hr_arr in hr_map.items():
        anc = member_to_anchor.get(p)
        if p in individual_hits or (anc is not None and anc in preserved_anchors):
            out_map[p] = pt.nn2(pt.canonical_rgba(lr_map[p]))
            reason = "individual" if p in individual_hits else "series_vote"
            meta = individual_hits.get(p, grid_metrics_16(lr_map[p]))
            hit_records.append({"path": p, "reason": reason, **meta})
        else:
            out_map[p] = hr_arr
    return out_map, hit_records
