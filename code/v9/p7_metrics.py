"""P7 multi-dimensional quality metrics & fixed adaptive blend formula.

Addresses the P6.3 independent evaluation findings:
1. Do not rely on single global MAE alone (48.1% of P6.3's gain came from 15 radar textures).
2. Track silhouette/contour consistency, internal structure stability, repeating texture
   periodicity, color deviation, extra-color count, and tile seams.
3. Fix the double-premultiplication bug in `p63_polish.adaptive_blend_render`:
   `pal[:, :3]` is already premultiplied by alpha, so multiplying `soft_rgb * a`
   darkens semitransparent edges.
"""

from __future__ import annotations

import numpy as np


def _to_premul(rgba: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    out = arr.copy()
    out[:, :, :3] *= out[:, :, 3:4]
    return out


def _unpremul_rgb_set(rgba: np.ndarray) -> set[tuple[int, int, int]]:
    arr = np.asarray(rgba, dtype=np.uint8)
    vis = arr[:, :, 3] > 0
    if not vis.any():
        return set()
    return {(int(r), int(g), int(b)) for r, g, b in arr[vis][:, :3]}


def extra_colors(pred_rgba: np.ndarray, lr_rgba: np.ndarray) -> int:
    """Count visible RGB colors present in prediction but absent in LR input."""
    return len(_unpremul_rgb_set(pred_rgba) - _unpremul_rgb_set(lr_rgba))


def premul_mae(pred_rgba: np.ndarray, ref_rgba: np.ndarray) -> float:
    return float(np.abs(_to_premul(pred_rgba) - _to_premul(ref_rgba)).mean() * 255.0)


def edge_mae(pred_rgba: np.ndarray, ref_rgba: np.ndarray) -> float:
    err = _to_premul(pred_rgba) - _to_premul(ref_rgba)
    dy = np.abs(np.diff(err, axis=0)).mean()
    dx = np.abs(np.diff(err, axis=1)).mean()
    return float(0.5 * (dy + dx) * 255.0)


def alpha_metrics(pred_rgba: np.ndarray, ref_rgba: np.ndarray) -> dict[str, float]:
    pa = pred_rgba[:, :, 3].astype(np.float32)
    ra = ref_rgba[:, :, 3].astype(np.float32)
    pm, rm = pa > 0, ra > 0
    union = int(np.logical_or(pm, rm).sum())
    iou = float(np.logical_and(pm, rm).sum() / union) if union else 1.0
    return {
        "alpha_mae": round(float(np.abs(pa - ra).mean()), 6),
        "alpha_iou": round(iou, 6),
        "alpha_mismatches": int((pred_rgba[:, :, 3] != ref_rgba[:, :, 3]).sum()),
    }


def color_deviation(pred_rgba: np.ndarray, ref_rgba: np.ndarray) -> dict[str, float]:
    """Mean and p95 RGB deviation over pixels visible in the reference."""
    mask = ref_rgba[:, :, 3] > 0
    if not mask.any():
        return {"rgb_mean_err": 0.0, "rgb_p95_err": 0.0}
    diff = np.abs(pred_rgba[mask][:, :3].astype(np.float32) - ref_rgba[mask][:, :3].astype(np.float32))
    per_px = diff.mean(axis=1)
    return {
        "rgb_mean_err": round(float(per_px.mean()), 4),
        "rgb_p95_err": round(float(np.percentile(per_px, 95)), 4),
    }


def tile_seam_score(pred_rgba: np.ndarray, ref_rgba: np.ndarray) -> float:
    """Wrap-around border discontinuity error relative to target (lower is better)."""
    p = _to_premul(pred_rgba)
    r = _to_premul(ref_rgba)
    err = p - r
    v_seam = np.abs(err[0, :, :] - err[-1, :, :]).mean()
    h_seam = np.abs(err[:, 0, :] - err[:, -1, :]).mean()
    return round(float(0.5 * (v_seam + h_seam) * 255.0), 4)


def series_consistency_metrics(
    preds: list[np.ndarray],
    refs: list[np.ndarray],
) -> dict[str, int]:
    """Compute exact series-level metrics matching `p63_validate.template_stats`."""
    target = np.stack(refs, axis=0)
    pred = np.stack(preds, axis=0)
    var = np.any(target != target[0:1], axis=(0, 3))
    changing = np.any(pred != pred[0:1], axis=(0, 3))
    return {
        "alpha_shapes": int(len(np.unique(pred[:, :, :, 3], axis=0))),
        "alpha_mismatches": int((pred[:, :, :, 3] != target[:, :, :, 3]).sum()),
        "varying_positions": int(changing.sum()),
        "varying_outside_band": int((changing & ~var).sum()),
        "ref_varying_positions": int(var.sum()),
    }


def evaluate_pair(pred_rgba: np.ndarray, lr_rgba: np.ndarray, ref_rgba: np.ndarray) -> dict:
    """Evaluate a single 16->32 prediction across all P7 dimensions."""
    out = {
        "mae": round(premul_mae(pred_rgba, ref_rgba), 4),
        "edge_mae": round(edge_mae(pred_rgba, ref_rgba), 4),
        "extra_colors": extra_colors(pred_rgba, lr_rgba),
        "tile_seam": tile_seam_score(pred_rgba, ref_rgba),
    }
    out.update(alpha_metrics(pred_rgba, ref_rgba))
    out.update(color_deviation(pred_rgba, ref_rgba))
    return out


def adaptive_blend_premul_fixed(
    hard_premul: np.ndarray,
    soft_premul: np.ndarray,
    weight: np.ndarray,
) -> np.ndarray:
    """Fixed adaptive blend formula for PREMULTIPLIED RGBA arrays.

    In `code/v9/p63_polish.py` line 62, `soft_rgb` was computed from already-
    premultiplied `pal[:, :3]` and then multiplied by `a` a second time
    (`soft_rgb * a`), causing semitransparent edge darkening.

    Correct formula (both `hard_premul` and `soft_premul` already carry alpha):
        mixed_rgb = (1 - w) * hard_premul[..., :3] + w * soft_premul[..., :3]
    """
    w = np.clip(weight, 0.0, 1.0)
    if w.ndim == 2:
        w = w[:, :, None]
    out = hard_premul.copy()
    a = hard_premul[:, :, 3:4]
    out[:, :, :3] = (1.0 - w) * hard_premul[:, :, :3] + w * soft_premul[:, :, :3]
    out[a[:, :, 0] <= 0.001] = 0.0
    return out
