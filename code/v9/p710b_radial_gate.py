"""P7.10b pure-LR radial/concentric/bezel & symmetric scope detector.

Complements P7.7c orthogonal 2D grid gate (`p77c_grid_features.py`).
Targets regular radial/concentric/crosshair UI & instrument sprites (e.g. scopes,
dials, compasses, gauges, radars) without hurting ordinary organic items.

Zero hardcoded filenames, zero validation HR access.
"""

from __future__ import annotations

import numpy as np

import p7_template as pt
import p71_grid_gate as gg
import p77c_grid_features as gf


def _luma(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3].astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def radial_scope_metrics_16(lr_rgba: np.ndarray) -> dict[str, float]:
    """Extract pure-LR radial/concentric/bezel/symmetry features for a 16x16 sprite."""
    arr = pt.canonical_rgba(lr_rgba)
    if arr.shape != (16, 16, 4):
        return {
            "lr_sym": 0.0, "tb_sym": 0.0, "bezel_dark": 0.0, "ring_corr": 0.0,
            "axis_cross": 0.0, "vis_frac": 0.0, "radial_scope_score": 0.0, "checker": 0.0,
        }
    vis = arr[:, :, 3] > 0
    vis_frac = float(vis.mean())
    if vis_frac < 0.55:
        return {
            "lr_sym": 0.0, "tb_sym": 0.0, "bezel_dark": 0.0, "ring_corr": 0.0,
            "axis_cross": 0.0, "vis_frac": round(vis_frac, 4), "radial_scope_score": 0.0, "checker": 0.0,
        }

    lum = _luma(arr)
    # 1. Left-right & top-bottom bilateral luminance symmetry (ignoring empty pixels)
    def _pair_corr(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        if int(m.sum()) < 16:
            return 0.0
        av = a[m].astype(np.float64)
        bv = b[m].astype(np.float64)
        av -= av.mean()
        bv -= bv.mean()
        d = float(np.linalg.norm(av) * np.linalg.norm(bv))
        return float(np.dot(av, bv) / d) if d > 1e-6 else 0.0

    lr_m = vis & vis[:, ::-1]
    tb_m = vis & vis[::-1, :]
    lr_sym = max(0.0, _pair_corr(lum, lum[:, ::-1], lr_m))
    tb_sym = max(0.0, _pair_corr(lum, lum[::-1, :], tb_m))

    # 2. Dark outer bezel on visible silhouette boundary vs interior luminance
    pv = np.pad(vis, 1, constant_values=False)
    boundary = vis & ~(pv[:-2, 1:-1] & pv[2:, 1:-1] & pv[1:-1, :-2] & pv[1:-1, 2:])
    interior = vis & ~boundary
    b_lum = float(lum[boundary].mean()) if boundary.any() else 255.0
    i_lum = float(lum[interior].mean()) if interior.any() else 0.0
    bezel_dark = float(np.clip((i_lum - b_lum) / 80.0, 0.0, 1.0)) if b_lum < 95.0 else 0.0

    # 3. Concentric ring variance ratio: how well luminance is explained by radius from center
    ys, xs = np.indices((16, 16))
    r = np.hypot(ys - 7.5, xs - 7.5)
    r_bin = np.round(r * 2.0).astype(np.int32)
    ring_fit = np.zeros_like(lum)
    for rb in np.unique(r_bin[vis]):
        bm = vis & (r_bin == rb)
        if bm.any():
            ring_fit[bm] = lum[bm].mean()
    tot_var = float(np.var(lum[vis]))
    res_var = float(np.var(lum[vis] - ring_fit[vis]))
    ring_corr = float(np.clip(1.0 - res_var / max(tot_var, 1e-6), 0.0, 1.0))

    # 4. Crosshair / central axis contrast vs off-axis pixels
    center_cross = vis & ((np.abs(ys - 7.5) <= 1.0) | (np.abs(xs - 7.5) <= 1.0))
    off_axis = interior & ~center_cross
    axis_cross = 0.0
    if center_cross.any() and off_axis.any():
        axis_diff = abs(float(lum[center_cross].mean()) - float(lum[off_axis].mean()))
        axis_cross = float(np.clip(axis_diff / 40.0, 0.0, 1.0))

    g = gg.grid_metrics_16(arr)
    checker = float(g["checker"])

    # Combined conservative score (requires strong bilateral symmetry + dark bezel + concentricity)
    score = (lr_sym * tb_sym) * (0.45 + 0.55 * bezel_dark) * (0.40 + 0.60 * ring_corr)
    return {
        "lr_sym": round(lr_sym, 4),
        "tb_sym": round(tb_sym, 4),
        "bezel_dark": round(bezel_dark, 4),
        "ring_corr": round(ring_corr, 4),
        "axis_cross": round(axis_cross, 4),
        "vis_frac": round(vis_frac, 4),
        "checker": round(checker, 4),
        "radial_scope_score": round(float(score), 4),
    }


def upper_radial_scope_metrics_16(lr_rgba: np.ndarray) -> dict[str, float]:
    """Pure-LR radial/scope metrics resilient to an asymmetric bottom indicator/base.

    Measures:
      - lr_sym: full left-right bilateral luminance symmetry
      - upper_lr_sym: left-right symmetry on rows 0..11 (above bottom status LED/bezel)
      - upper_tb_sym: top-bottom symmetry inside the central scope window rows 2..11
      - bezel_dark: dark outer boundary vs brighter interior
      - checker: fine 1px alternating-gradient density
    """
    arr = pt.canonical_rgba(lr_rgba)
    if arr.shape != (16, 16, 4):
        return {"lr_sym": 0.0, "upper_lr_sym": 0.0, "upper_tb_sym": 0.0, "bezel_dark": 0.0, "vis_frac": 0.0, "checker": 0.0, "score": 0.0}
    vis = arr[:, :, 3] > 0
    vis_frac = float(vis.mean())
    if vis_frac < 0.60:
        return {"lr_sym": 0.0, "upper_lr_sym": 0.0, "upper_tb_sym": 0.0, "bezel_dark": 0.0, "vis_frac": round(vis_frac, 4), "checker": 0.0, "score": 0.0}

    lum = _luma(arr)

    def _pcorr(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        if int(m.sum()) < 12:
            return 0.0
        av = a[m].astype(np.float64)
        bv = b[m].astype(np.float64)
        av -= av.mean()
        bv -= bv.mean()
        d = float(np.linalg.norm(av) * np.linalg.norm(bv))
        return float(np.dot(av, bv) / d) if d > 1e-6 else 0.0

    lr_sym = max(0.0, _pcorr(lum, lum[:, ::-1], vis & vis[:, ::-1]))
    up_v = vis[:12, :]
    upper_lr_sym = max(0.0, _pcorr(lum[:12, :], lum[:12, ::-1], up_v & up_v[:, ::-1]))
    win_l = lum[2:12, :]
    win_v = vis[2:12, :]
    upper_tb_sym = max(0.0, _pcorr(win_l, win_l[::-1, :], win_v & win_v[::-1, :]))

    pv = np.pad(vis, 1, constant_values=False)
    boundary = vis & ~(pv[:-2, 1:-1] & pv[2:, 1:-1] & pv[1:-1, :-2] & pv[1:-1, 2:])
    interior = vis & ~boundary
    b_lum = float(lum[boundary].mean()) if boundary.any() else 255.0
    i_lum = float(lum[interior].mean()) if interior.any() else 0.0
    bezel_dark = float(np.clip((i_lum - b_lum) / 80.0, 0.0, 1.0)) if b_lum < 95.0 else 0.0

    checker = float(gg.grid_metrics_16(arr)["checker"])
    score = lr_sym * (0.5 * upper_lr_sym + 0.5 * upper_tb_sym) * (0.5 + 0.5 * bezel_dark)
    return {
        "lr_sym": round(lr_sym, 4),
        "upper_lr_sym": round(upper_lr_sym, 4),
        "upper_tb_sym": round(upper_tb_sym, 4),
        "bezel_dark": round(bezel_dark, 4),
        "vis_frac": round(vis_frac, 4),
        "checker": round(checker, 4),
        "score": round(float(score), 4),
    }


def apply_combined_geometry_gate_v2(
    lr_images: dict[str, np.ndarray],
    pre_outputs: dict[str, np.ndarray],
    corr_threshold: float = 0.72,
    min_lr_sym: float = 0.74,
    min_upper_tb_sym: float = 0.55,
    min_bezel: float = 0.20,
    min_checker: float = 0.22,
    min_vis: float = 0.65,
    min_series_vote_frac: float = 0.25,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Combine P7.7c ortho gate with upper-hemisphere bezel/symmetry scope gate."""
    ortho_out, ortho_hits = gf.apply_orthogonal_grid_gate(
        lr_images, pre_outputs, corr_threshold=corr_threshold,
        min_ortho_score=0.04, min_checker=0.18, min_lines_each=2, min_series_vote_frac=0.25,
    )
    ortho_paths = {h["path"] for h in ortho_hits}

    member_to_anchor = gg.cluster_lr_for_grid_gate(lr_images, corr_threshold=corr_threshold)
    ind_hits: dict[str, dict] = {}
    for p, lr_arr in lr_images.items():
        if p not in pre_outputs or p in ortho_paths:
            continue
        m = upper_radial_scope_metrics_16(lr_arr)
        if (
            m["lr_sym"] >= min_lr_sym
            and m["upper_tb_sym"] >= min_upper_tb_sym
            and m["bezel_dark"] >= min_bezel
            and m["checker"] >= min_checker
            and m["vis_frac"] >= min_vis
        ):
            ind_hits[p] = m

    series_members: dict[str, list[str]] = {}
    for p, anc in member_to_anchor.items():
        series_members.setdefault(anc, []).append(p)
    keep_anchors: set[str] = set()
    for anc, members in series_members.items():
        if len(members) < 2:
            continue
        votes = sum(1 for m in members if m in ind_hits)
        if votes >= 2 and (votes / len(members)) >= min_series_vote_frac:
            keep_anchors.add(anc)

    out = dict(ortho_out)
    hits = list(ortho_hits)
    for p in pre_outputs:
        if p in ortho_paths:
            continue
        anc = member_to_anchor.get(p)
        if p in ind_hits or (anc is not None and anc in keep_anchors):
            out[p] = pt.nn2(pt.canonical_rgba(lr_images[p]))
            hits.append({"path": p, "reason": "upper_scope_ind" if p in ind_hits else "upper_scope_vote"})
    return out, hits


def apply_combined_geometry_gate(
    lr_images: dict[str, np.ndarray],
    pre_outputs: dict[str, np.ndarray],
    corr_threshold: float = 0.72,
    # P7.7c ortho parameters
    ortho_score: float = 0.04,
    ortho_checker: float = 0.18,
    ortho_lines_each: int = 2,
    # P7.10b radial/scope parameters
    radial_min_score: float = 0.28,
    radial_min_sym: float = 0.75,
    radial_min_ring: float = 0.35,
    radial_min_checker: float = 0.18,
    radial_min_vis: float = 0.65,
    min_series_vote_frac: float = 0.35,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Apply combined P7.7c orthogonal grid + P7.10b radial/concentric scope gate."""
    # 1. Start with P7.7c orthogonal gate (very high precision)
    ortho_out, ortho_hits = gf.apply_orthogonal_grid_gate(
        lr_images, pre_outputs, corr_threshold=corr_threshold,
        min_ortho_score=ortho_score, min_checker=ortho_checker,
        min_lines_each=ortho_lines_each, min_series_vote_frac=0.25,
    )
    ortho_paths = {h["path"] for h in ortho_hits}

    # 2. Pure-LR radial/scope detection + series voting
    member_to_anchor = gg.cluster_lr_for_grid_gate(lr_images, corr_threshold=corr_threshold)
    ind_radial: dict[str, dict] = {}
    for p, lr_arr in lr_images.items():
        if p not in pre_outputs or p in ortho_paths:
            continue
        m = radial_scope_metrics_16(lr_arr)
        is_radial = (
            m["lr_sym"] >= radial_min_sym
            and m["tb_sym"] >= radial_min_sym * 0.85
            and m["ring_corr"] >= radial_min_ring
            and m["checker"] >= radial_min_checker
            and m["vis_frac"] >= radial_min_vis
            and m["radial_scope_score"] >= radial_min_score
        )
        if is_radial:
            ind_radial[p] = m

    series_members: dict[str, list[str]] = {}
    for p, anc in member_to_anchor.items():
        series_members.setdefault(anc, []).append(p)
    radial_anchors: set[str] = set()
    for anc, members in series_members.items():
        if len(members) < 2:
            continue
        votes = sum(1 for m in members if m in ind_radial)
        if votes >= 2 and (votes / len(members)) >= min_series_vote_frac:
            radial_anchors.add(anc)

    out = dict(ortho_out)
    hits = list(ortho_hits)
    for p in pre_outputs:
        if p in ortho_paths:
            continue
        anc = member_to_anchor.get(p)
        if p in ind_radial or (anc is not None and anc in radial_anchors):
            out[p] = pt.nn2(pt.canonical_rgba(lr_images[p]))
            hits.append({"path": p, "reason": "radial_ind" if p in ind_radial else "radial_series_vote"})
    return out, hits
