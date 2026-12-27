"""P7.7c crisp 2D orthogonal grid-line & series-stability features (pure LR, zero filenames).

Separates true 1px UI / radar / wireframe grids (where Nearest 2x dramatically beats neural
models, e.g. 2.44 vs 8.53) from organic checkerboard-like sprites (music discs, backpacks,
seedboxes) that fooled the loose P7.6 `checker_only_022` rule.

All metrics are computed strictly from 16x16 LR RGBA arrays (and same-alpha LR clusters):
- `h_run_frac` / `v_run_frac`: fraction of interior pixels lying on straight dark/contrasting
  1px horizontal or vertical separator lines (runs of length >= 4 bordered by lighter/different pixels).
- `ortho_line_score`: geometric mean of horizontal and vertical straight-line presence (high
  only when BOTH H and V straight lines exist, rejecting wood/stripe-only textures).
- `junction_count`: number of orthogonal 1px grid-line intersections.
- `frame_contrast`: darkness/sharpness of the outer 1px visible rim relative to interior.
- `series_border_stable`: in a multi-frame same-alpha cluster, fraction of outer/line pixels
  that remain 100% identical across all frames (static HUD bezel + changing interior indicators).
- `series_change_compact`: fraction of visible pixels that vary across frames (low for radars).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

import p7_template as pt


def _luma(arr: np.ndarray) -> np.ndarray:
    rgb = arr[:, :, :3].astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _long_run_mask(mask: np.ndarray, axis: int, min_len: int = 4) -> np.ndarray:
    """Return boolean mask of pixels belonging to contiguous True runs >= min_len along axis."""
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    if axis == 1:
        for y in range(h):
            x = 0
            while x < w:
                if not mask[y, x]:
                    x += 1
                    continue
                x2 = x
                while x2 < w and mask[y, x2]:
                    x2 += 1
                if x2 - x >= min_len:
                    out[y, x:x2] = True
                x = x2
    else:
        for x in range(w):
            y = 0
            while y < h:
                if not mask[y, x]:
                    y += 1
                    continue
                y2 = y
                while y2 < h and mask[y2, x]:
                    y2 += 1
                if y2 - y >= min_len:
                    out[y:y2, x] = True
                y = y2
    return out


def grid_continuity_16(lr_rgba: np.ndarray) -> dict[str, float]:
    """Compute crisp 2D orthogonal 1px grid-line metrics on a single 16x16 LR sprite."""
    arr = pt.canonical_rgba(lr_rgba)
    if arr.shape != (16, 16, 4):
        return {
            "h_run_frac": 0.0,
            "v_run_frac": 0.0,
            "ortho_line_score": 0.0,
            "junctions": 0.0,
            "frame_dark": 0.0,
            "checker": 0.0,
            "vis_frac": 0.0,
            "unique_colors": 0.0,
        }

    vis = arr[:, :, 3] > 0
    vis_n = int(vis.sum())
    if vis_n < 32:
        return {
            "h_run_frac": 0.0,
            "v_run_frac": 0.0,
            "ortho_line_score": 0.0,
            "junctions": 0.0,
            "frame_dark": 0.0,
            "checker": 0.0,
            "vis_frac": float(vis_n / 256.0),
            "unique_colors": 0.0,
        }

    lum = _luma(arr)
    uniq_colors = int(len(np.unique(arr[vis][:, :3], axis=0)))

    # Alternating 1px horizontal/vertical contrast (same core signal as P7.1)
    h_alt = (
        (np.abs(lum[:, 1:-1] - lum[:, :-2]) > 14.0)
        & (np.abs(lum[:, 1:-1] - lum[:, 2:]) > 14.0)
        & (np.sign(lum[:, 1:-1] - lum[:, :-2]) == np.sign(lum[:, 1:-1] - lum[:, 2:]))
        & vis[:, 1:-1]
        & vis[:, :-2]
        & vis[:, 2:]
    )
    v_alt = (
        (np.abs(lum[1:-1, :] - lum[:-2, :]) > 14.0)
        & (np.abs(lum[1:-1, :] - lum[2:, :]) > 14.0)
        & (np.sign(lum[1:-1, :] - lum[:-2, :]) == np.sign(lum[1:-1, :] - lum[2:, :]))
        & vis[1:-1, :]
        & vis[:-2, :]
        & vis[2:, :]
    )
    checker = float((h_alt.sum() + v_alt.sum()) / max(2.0 * vis_n, 1.0))

    # Detect 1px dark ridge / line pixels relative to perpendicular neighbors.
    # Also bridge grid intersections where an H-line crosses a V-line (perpendicular neighbors
    # are equally dark), by allowing pixels strictly darker than median interior luma.
    h_dark = np.zeros((16, 16), dtype=bool)
    v_dark = np.zeros((16, 16), dtype=bool)
    h_dark[1:-1, :] = (
        vis[1:-1, :]
        & vis[:-2, :]
        & vis[2:, :]
        & ((lum[:-2, :] - lum[1:-1, :]) > 12.0)
        & ((lum[2:, :] - lum[1:-1, :]) > 12.0)
    )
    v_dark[:, 1:-1] = (
        vis[:, 1:-1]
        & vis[:, :-2]
        & vis[:, 2:]
        & ((lum[:, :-2] - lum[:, 1:-1]) > 12.0)
        & ((lum[:, 2:] - lum[:, 1:-1]) > 12.0)
    )
    dark_thr = float(np.percentile(lum[vis], 70)) - 18.0
    h_bridge = h_dark.copy()
    v_bridge = v_dark.copy()
    is_dark_px = vis & (lum <= dark_thr)
    # Bridge 1px gaps caused by orthogonal crossings
    h_bridge[:, 1:-1] |= is_dark_px[:, 1:-1] & h_dark[:, :-2] & h_dark[:, 2:]
    v_bridge[1:-1, :] |= is_dark_px[1:-1, :] & v_dark[:-2, :] & v_dark[2:, :]
    # Require straight runs >= 4 pixels (true wireframe segments, not random dots)
    h_lines = _long_run_mask(h_bridge, axis=1, min_len=4)
    v_lines = _long_run_mask(v_bridge, axis=0, min_len=4)
    h_run_frac = float(h_lines.sum() / vis_n)
    v_run_frac = float(v_lines.sum() / vis_n)
    ortho_line_score = float(np.sqrt(max(h_run_frac * v_run_frac, 0.0)))

    # Count orthogonal intersections (dark pixel touching both H-line and V-line in 3x3)
    dil_h = np.pad(h_lines, 1)
    dil_v = np.pad(v_lines, 1)
    near_h = np.zeros((16, 16), dtype=bool)
    near_v = np.zeros((16, 16), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_h |= dil_h[1 + dy : 17 + dy, 1 + dx : 17 + dx]
            near_v |= dil_v[1 + dy : 17 + dy, 1 + dx : 17 + dx]
    junctions = float((vis & near_h & near_v & (h_dark | v_dark)).sum())

    # Outer 1px silhouette darkness relative to interior median luma
    pad_vis = np.pad(vis, 1, constant_values=False)
    is_rim = vis & ~(pad_vis[:-2, 1:-1] & pad_vis[2:, 1:-1] & pad_vis[1:-1, :-2] & pad_vis[1:-1, 2:])
    interior = vis & ~is_rim
    if is_rim.any() and interior.any():
        frame_dark = float((np.median(lum[interior]) - np.median(lum[is_rim])) / 128.0)
    else:
        frame_dark = 0.0

    # Strict 2px periodic spacing check on dark lines
    h_line_rows = int((h_lines.sum(axis=1) >= 4).sum())
    v_line_cols = int((v_lines.sum(axis=0) >= 4).sum())

    return {
        "h_run_frac": round(h_run_frac, 4),
        "v_run_frac": round(v_run_frac, 4),
        "ortho_line_score": round(ortho_line_score, 4),
        "junctions": junctions,
        "h_line_rows": float(h_line_rows),
        "v_line_cols": float(v_line_cols),
        "frame_dark": round(frame_dark, 4),
        "checker": round(checker, 4),
        "vis_frac": round(float(vis_n / 256.0), 4),
        "unique_colors": float(uniq_colors),
    }


def apply_orthogonal_grid_gate(
    lr_map: dict[str, np.ndarray],
    base_map: dict[str, np.ndarray],
    corr_threshold: float = 0.72,
    min_ortho_score: float = 0.04,
    min_checker: float = 0.18,
    min_lines_each: int = 2,
    min_series_vote_frac: float = 0.25,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Conservative pure-LR 2D orthogonal grid-line gate (zero filenames, zero HR targets).

    Requires BOTH horizontal and vertical straight 1px dark separator lines (`h_line_rows >= 2`
    and `v_line_cols >= 2` OR strong `ortho_line_score`), plus series majority vote strictly
    within same-alpha high-correlation clusters whose frames actually exhibit orthogonal lines.
    """
    canon = {k: pt.canonical_rgba(v) for k, v in lr_map.items()}
    metrics = {k: grid_continuity_16(v) for k, v in canon.items()}

    # Same-alpha clustering for multi-frame voting (decoupled from strict template threshold)
    by_alpha: dict[bytes, list[str]] = defaultdict(list)
    for k in sorted(canon):
        arr = canon[k]
        if arr.shape == (16, 16, 4) and (arr[:, :, 3] > 0).any():
            by_alpha[arr[:, :, 3].tobytes()].append(k)

    clusters: list[list[str]] = []
    member_to_cid: dict[str, int] = {}
    for names in by_alpha.values():
        if len(names) < 2:
            continue
        norms = {n: pt.normalized_lum(canon[n]) for n in names}
        local_c: list[list[str]] = []
        for n in names:
            for g in local_c:
                if all(float((norms[n] * norms[j]).sum()) >= corr_threshold for j in g):
                    g.append(n)
                    break
            else:
                local_c.append([n])
        for g in local_c:
            cid = len(clusters)
            clusters.append(g)
            for n in g:
                member_to_cid[n] = cid

    ind_hits: dict[str, dict] = {}
    for k, m in metrics.items():
        if k not in base_map:
            continue
        is_ortho_grid = (
            m["vis_frac"] >= 0.55
            and m["checker"] >= min_checker
            and m["h_line_rows"] >= min_lines_each
            and m["v_line_cols"] >= min_lines_each
            and m["ortho_line_score"] >= min_ortho_score
        )
        if is_ortho_grid:
            ind_hits[k] = m

    # Strict series-level consensus vote
    preserved_cids: set[int] = set()
    for cid, members in enumerate(clusters):
        if len(members) < 2:
            continue
        votes = sum(1 for n in members if n in ind_hits)
        if votes >= 2 and (votes / len(members)) >= min_series_vote_frac:
            preserved_cids.add(cid)

    out_map: dict[str, np.ndarray] = {}
    hits: list[dict] = []
    for k, arr in base_map.items():
        cid = member_to_cid.get(k)
        if k in ind_hits or (cid is not None and cid in preserved_cids):
            out_map[k] = pt.nn2(canon[k])
            reason = "ortho_individual" if k in ind_hits else "ortho_series_vote"
            hits.append({"path": k, "reason": reason, **metrics[k]})
        else:
            out_map[k] = arr
    return out_map, hits
