"""P7.7 pure-LR structural & series-context feature extractor (zero filenames, zero HR leakage).

Extracts interpretable features from 16x16 RGBA sprites and optional same-alpha LR clusters
for the PixelLift smart method selector:
1. Periodicity (1px alternating checker/stripes, 2px/4px autocorrelation peaks)
2. Color statistics (unique RGB count, top-color dominance, entropy, spread)
3. Symmetry (H/V mirror luma & alpha, D1/D2 diagonal mirror, 180-deg rotational)
4. Edge orientation (H/V axis gradient, diagonal gradient, axis dominance, Laplacian energy)
5. Alpha / transparency distribution (visible frac, semi frac, unique alpha count, perimeter/area)
6. Internal complexity (connected components, flat 2x2 block frac, local 3x3 std, isolated px frac)
7. Unsupervised series consistency (same-alpha cluster size, mean corr, fixed-pixel frac, role count)

Design guarantees:
- ZERO access to file paths, mod names, or filenames
- ZERO access to 32x32 Faithful HR targets
- Deterministic float32 output with explicit FEATURE_NAMES list
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

import p7_template as pt

FEATURE_NAMES: tuple[str, ...] = (
    # Periodicity (6)
    "checker_1px",
    "h_alt_frac",
    "v_alt_frac",
    "autocorr_lag2_x",
    "autocorr_lag2_y",
    "autocorr_lag4_max",
    # Color statistics (7)
    "unique_colors_norm",
    "unique_colors_log",
    "top1_color_frac",
    "top3_color_frac",
    "color_entropy_norm",
    "luma_std_norm",
    "sat_mean",
    # Symmetry (6)
    "sym_h_luma",
    "sym_v_luma",
    "sym_h_comb",
    "sym_v_comb",
    "sym_diag_max",
    "sym_rot180",
    # Edge orientation & sharpness (7)
    "axis_grad_mean",
    "diag_grad_mean",
    "axis_ratio",
    "hv_balance",
    "strong_edge_frac",
    "laplacian_mean",
    "border_contact_frac",
    # Alpha / transparency (6)
    "vis_frac",
    "semi_frac",
    "has_semi",
    "unique_alpha_norm",
    "perimeter_area_ratio",
    "bbox_fill_ratio",
    # Internal structure complexity (6)
    "flat_2x2_frac",
    "local_3x3_std",
    "isolated_px_frac",
    "num_components_norm",
    "interior_frac",
    "mean_exact_neighbors",
    # Unsupervised series consistency (6)
    "series_log_size",
    "series_is_multi",
    "series_mean_corr",
    "series_fixed_frac",
    "series_num_roles_norm",
    "series_grid_vote_frac",
)


def _luma(rgb_f: np.ndarray) -> np.ndarray:
    return 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]


def _saturation(rgb_f: np.ndarray) -> np.ndarray:
    mx = rgb_f.max(axis=-1)
    mn = rgb_f.min(axis=-1)
    return np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)


def _connected_components(mask: np.ndarray) -> int:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    count = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            count += 1
            q = deque([(y, x)])
            seen[y, x] = True
            while q:
                cy, cx = q.popleft()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
    return count


def _lag_autocorr(lum: np.ndarray, vis: np.ndarray, dy: int, dx: int) -> float:
    h, w = lum.shape
    a = lum[: h - dy, : w - dx]
    b = lum[dy:, dx:]
    m = vis[: h - dy, : w - dx] & vis[dy:, dx:]
    n = int(m.sum())
    if n < 8:
        return 0.0
    av = a[m] - a[m].mean()
    bv = b[m] - b[m].mean()
    denom = float(np.sqrt((av * av).sum() * (bv * bv).sum()))
    if denom < 1e-6:
        return 1.0 if float(np.abs(a[m] - b[m]).mean()) < 1.0 else 0.0
    return float((av * bv).sum() / denom)


def extract_sprite_features_16(lr_rgba: np.ndarray) -> dict[str, float]:
    """Compute pure-LR structural features for a single 16x16 RGBA sprite."""
    arr = pt.canonical_rgba(lr_rgba)
    if arr.shape != (16, 16, 4):
        return {k: 0.0 for k in FEATURE_NAMES}

    alpha = arr[:, :, 3]
    vis = alpha > 0
    vis_n = int(vis.sum())
    if vis_n == 0:
        return {k: 0.0 for k in FEATURE_NAMES}

    rgb_f = arr[:, :, :3].astype(np.float32)
    lum = _luma(rgb_f)
    sat = _saturation(rgb_f)
    vis_rgb = arr[vis][:, :3]

    # 1. Periodicity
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
    h_alt_frac = float(h_alt.sum() / max(vis_n, 1))
    v_alt_frac = float(v_alt.sum() / max(vis_n, 1))
    checker_1px = 0.5 * (h_alt_frac + v_alt_frac)
    ac_x2 = _lag_autocorr(lum, vis, 0, 2)
    ac_y2 = _lag_autocorr(lum, vis, 2, 0)
    ac_4_max = max(_lag_autocorr(lum, vis, 0, 4), _lag_autocorr(lum, vis, 4, 0))

    # 2. Color statistics
    uniq_rgb, counts = np.unique(vis_rgb, axis=0, return_counts=True)
    n_colors = len(uniq_rgb)
    probs = counts.astype(np.float64) / float(vis_n)
    probs_sorted = np.sort(probs)[::-1]
    top1 = float(probs_sorted[0])
    top3 = float(probs_sorted[:3].sum())
    entropy = float(-(probs * np.log2(np.maximum(probs, 1e-12))).sum())
    entropy_norm = entropy / max(np.log2(max(n_colors, 2)), 1.0) if n_colors > 1 else 0.0
    luma_std_norm = float(lum[vis].std() / 128.0)
    sat_mean = float(sat[vis].mean())

    # 3. Symmetry
    norm = pt.normalized_lum(arr)
    alpha_f = vis.astype(np.float32)
    sym_h_luma = float((norm * norm[:, ::-1]).sum())
    sym_v_luma = float((norm * norm[::-1, :]).sum())
    ha_sym = float((alpha_f * alpha_f[:, ::-1]).sum() / vis_n)
    va_sym = float((alpha_f * alpha_f[::-1, :]).sum() / vis_n)
    sym_h_comb = sym_h_luma * ha_sym
    sym_v_comb = sym_v_luma * va_sym
    d1_sym = float((norm * norm.T).sum() * ((alpha_f * alpha_f.T).sum() / vis_n))
    d2_sym = float((norm * norm[::-1, ::-1].T).sum() * ((alpha_f * alpha_f[::-1, ::-1].T).sum() / vis_n))
    sym_diag_max = max(d1_sym, d2_sym)
    sym_rot180 = float((norm * norm[::-1, ::-1]).sum() * ((alpha_f * alpha_f[::-1, ::-1]).sum() / vis_n))

    # 4. Edge orientation & sharpness
    mx = vis[:, 1:] & vis[:, :-1]
    my = vis[1:, :] & vis[:-1, :]
    md1 = vis[1:, 1:] & vis[:-1, :-1]
    md2 = vis[1:, :-1] & vis[:-1, 1:]
    gx = np.abs(lum[:, 1:] - lum[:, :-1]) * mx
    gy = np.abs(lum[1:, :] - lum[:-1, :]) * my
    gd1 = np.abs(lum[1:, 1:] - lum[:-1, :-1]) * md1
    gd2 = np.abs(lum[1:, :-1] - lum[:-1, 1:]) * md2
    gx_m = float(gx.sum() / max(int(mx.sum()), 1))
    gy_m = float(gy.sum() / max(int(my.sum()), 1))
    axis_grad = 0.5 * (gx_m + gy_m)
    diag_grad = 0.5 * (float(gd1.sum() / max(int(md1.sum()), 1)) + float(gd2.sum() / max(int(md2.sum()), 1)))
    axis_ratio = axis_grad / max(axis_grad + diag_grad, 1e-6)
    hv_balance = min(gx_m, gy_m) / max(gx_m, gy_m, 1e-6)
    edge_vals = np.concatenate([gx[mx].ravel(), gy[my].ravel()]) if (mx.any() or my.any()) else np.zeros(1)
    strong_edge_frac = float((edge_vals > 24.0).mean())

    # 4-neighbor Laplacian on interior visible pixels
    interior = (
        vis[1:-1, 1:-1] & vis[:-2, 1:-1] & vis[2:, 1:-1] & vis[1:-1, :-2] & vis[1:-1, 2:]
    )
    if interior.any():
        lap = np.abs(
            4.0 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:]
        )
        lap_mean = float(lap[interior].mean() / 128.0)
    else:
        lap_mean = 0.0
    border_vis = int(vis[0, :].sum() + vis[-1, :].sum() + vis[1:-1, 0].sum() + vis[1:-1, -1].sum())
    border_contact_frac = float(border_vis / 60.0)

    # 5. Alpha / transparency
    semi = (alpha > 0) & (alpha < 255)
    semi_frac = float(semi.sum() / vis_n)
    uniq_alpha = int(len(np.unique(alpha[vis])))
    # Perimeter: visible pixels with at least one 4-neighbor transparent/OOB
    padded_vis = np.pad(vis, 1, mode="constant", constant_values=False)
    is_boundary = vis & ~(
        padded_vis[:-2, 1:-1] & padded_vis[2:, 1:-1] & padded_vis[1:-1, :-2] & padded_vis[1:-1, 2:]
    )
    perimeter_area_ratio = float(is_boundary.sum() / vis_n)
    ys, xs = np.where(vis)
    bbox_area = max(int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)), 1)
    bbox_fill_ratio = float(vis_n / bbox_area)

    # 6. Internal structure complexity
    # Flat 2x2 blocks among fully visible 2x2 windows
    flat_n, total_2x2 = 0, 0
    for y in range(15):
        for x in range(15):
            if vis[y : y + 2, x : x + 2].all():
                total_2x2 += 1
                patch = arr[y : y + 2, x : x + 2, :3]
                if (patch == patch[0, 0]).all():
                    flat_n += 1
    flat_2x2_frac = float(flat_n / max(total_2x2, 1))

    # Exact-color matching 4-neighbors & local 3x3 luma std
    padded_rgb = np.pad(arr[:, :, :3], ((1, 1), (1, 1), (0, 0)), mode="edge")
    eq_count = np.zeros((16, 16), dtype=np.float32)
    vis_nbr_count = np.zeros((16, 16), dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nv = padded_vis[1 + dy : 17 + dy, 1 + dx : 17 + dx]
        same = (padded_rgb[1 + dy : 17 + dy, 1 + dx : 17 + dx] == arr[:, :, :3]).all(axis=-1)
        vis_nbr_count += nv.astype(np.float32)
        eq_count += (nv & same).astype(np.float32)
    mean_exact_neighbors = float(eq_count[vis].mean() / 4.0)
    isolated_px_frac = float((eq_count[vis] == 0).mean())

    padded_lum = np.pad(lum, 1, mode="edge")
    local_stds = []
    for y, x in zip(ys, xs):
        nv = padded_vis[y : y + 3, x : x + 3]
        if nv.sum() >= 2:
            local_stds.append(float(padded_lum[y : y + 3, x : x + 3][nv].std()))
    local_3x3_std = float(np.mean(local_stds) / 128.0) if local_stds else 0.0

    num_comp = _connected_components(vis)

    return {
        "checker_1px": checker_1px,
        "h_alt_frac": h_alt_frac,
        "v_alt_frac": v_alt_frac,
        "autocorr_lag2_x": ac_x2,
        "autocorr_lag2_y": ac_y2,
        "autocorr_lag4_max": ac_4_max,
        "unique_colors_norm": min(n_colors / 64.0, 2.0),
        "unique_colors_log": float(np.log1p(n_colors) / np.log1p(256.0)),
        "top1_color_frac": top1,
        "top3_color_frac": top3,
        "color_entropy_norm": entropy_norm,
        "luma_std_norm": luma_std_norm,
        "sat_mean": sat_mean,
        "sym_h_luma": sym_h_luma,
        "sym_v_luma": sym_v_luma,
        "sym_h_comb": sym_h_comb,
        "sym_v_comb": sym_v_comb,
        "sym_diag_max": sym_diag_max,
        "sym_rot180": sym_rot180,
        "axis_grad_mean": axis_grad / 128.0,
        "diag_grad_mean": diag_grad / 128.0,
        "axis_ratio": axis_ratio,
        "hv_balance": hv_balance,
        "strong_edge_frac": strong_edge_frac,
        "laplacian_mean": lap_mean,
        "border_contact_frac": border_contact_frac,
        "vis_frac": float(vis_n / 256.0),
        "semi_frac": semi_frac,
        "has_semi": 1.0 if semi_frac > 0.0 else 0.0,
        "unique_alpha_norm": min(uniq_alpha / 16.0, 2.0),
        "perimeter_area_ratio": perimeter_area_ratio,
        "bbox_fill_ratio": bbox_fill_ratio,
        "flat_2x2_frac": flat_2x2_frac,
        "local_3x3_std": local_3x3_std,
        "isolated_px_frac": isolated_px_frac,
        "num_components_norm": min(num_comp / 8.0, 2.0),
        "interior_frac": float(interior.sum() / vis_n),
        "mean_exact_neighbors": mean_exact_neighbors,
        # Default singleton series features (overwritten by `extract_dataset_features`)
        "series_log_size": 0.0,
        "series_is_multi": 0.0,
        "series_mean_corr": 1.0,
        "series_fixed_frac": 1.0,
        "series_num_roles_norm": 0.0,
        "series_grid_vote_frac": 0.0,
    }


def _compute_series_context(
    lr_map: dict[str, np.ndarray],
    base_feats: dict[str, dict[str, float]],
    corr_threshold: float = 0.72,
) -> dict[str, dict[str, float]]:
    """Compute unsupervised same-alpha LR cluster features (no paths/HR used)."""
    by_alpha: dict[bytes, list[str]] = defaultdict(list)
    canon = {k: pt.canonical_rgba(v) for k, v in lr_map.items()}
    for k in sorted(canon):
        arr = canon[k]
        if arr.shape == (16, 16, 4) and (arr[:, :, 3] > 0).any():
            by_alpha[arr[:, :, 3].tobytes()].append(k)

    ctx: dict[str, dict[str, float]] = {}
    for names in by_alpha.values():
        norms = {n: pt.normalized_lum(canon[n]) for n in names}
        clusters: list[list[str]] = []
        for n in names:
            for g in clusters:
                if all(float((norms[n] * norms[j]).sum()) >= corr_threshold for j in g):
                    g.append(n)
                    break
            else:
                clusters.append([n])
        for g in clusters:
            sz = len(g)
            if sz == 1:
                ctx[g[0]] = {
                    "series_log_size": 0.0,
                    "series_is_multi": 0.0,
                    "series_mean_corr": 1.0,
                    "series_fixed_frac": 1.0,
                    "series_num_roles_norm": 0.0,
                    "series_grid_vote_frac": float(base_feats[g[0]]["checker_1px"] >= 0.22),
                }
                continue
            stack = np.stack([canon[n] for n in g], axis=0)
            vis = stack[0, :, :, 3] > 0
            vis_n = max(int(vis.sum()), 1)
            varying = np.any(stack != stack[0:1], axis=(0, 3)) & vis
            fixed_frac = float((vis & ~varying).sum() / vis_n)
            if varying.any():
                ys, xs = np.where(varying)
                traj = stack[:, ys, xs, :].transpose(1, 0, 2).reshape(len(ys), -1)
                n_roles = len(np.unique(traj, axis=0))
            else:
                n_roles = 0
            corrs = [
                float((norms[g[i]] * norms[g[j]]).sum())
                for i in range(sz)
                for j in range(i + 1, sz)
            ]
            mean_corr = float(np.mean(corrs)) if corrs else 1.0
            grid_vote = float(
                sum(1 for n in g if base_feats[n]["checker_1px"] >= 0.22) / sz
            )
            info = {
                "series_log_size": float(np.log1p(sz - 1) / np.log1p(32.0)),
                "series_is_multi": 1.0,
                "series_mean_corr": mean_corr,
                "series_fixed_frac": fixed_frac,
                "series_num_roles_norm": min(n_roles / 32.0, 2.0),
                "series_grid_vote_frac": grid_vote,
            }
            for n in g:
                ctx[n] = dict(info)
    return ctx


def extract_dataset_features(
    lr_map: dict[str, np.ndarray],
    corr_threshold: float = 0.72,
) -> tuple[list[str], np.ndarray, dict[str, dict[str, float]]]:
    """Extract aligned feature matrix (N, F) for all sprites in `lr_map`."""
    keys = sorted(lr_map.keys())
    base = {k: extract_sprite_features_16(lr_map[k]) for k in keys}
    ctx = _compute_series_context(lr_map, base, corr_threshold=corr_threshold)
    for k in keys:
        if k in ctx:
            base[k].update(ctx[k])
    X = np.array([[base[k][f] for f in FEATURE_NAMES] for k in keys], dtype=np.float32)
    return keys, X, base
