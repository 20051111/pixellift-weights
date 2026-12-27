"""P7.10 pure-LR 4-class template relationship guard (fixes false merges like carton vs kitShovel).

Classifies any candidate pair `(lr_a, lr_b)` of 16x16 RGBA sprites using ONLY low-res input:
  - A ("recolor_full"):             Identical structure, color-only change -> full template recolor.
  - B ("shared_body_local_decor"):  Shared body with compact local decoration diff -> share body,
                                    regenerate local differing region independently.
  - C ("silhouette_only"):          Same outer silhouette, different interior structure -> reuse
                                    outer alpha silhouette only, regenerate interior independently.
  - D ("independent"):              Different silhouette or unrelated texture -> independent model.

Zero hardcoded filenames, zero validation HR access.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class PairStructureMetrics:
    alpha_iou: float
    interior_grad_corr: float
    edge_orient_cos: float
    highlight_iou: float
    shadow_iou: float
    same_rgb_frac: float
    diff_interior_frac: float
    diff_components: int
    largest_diff_cc_frac: float
    lum_corr: float
    relation: str  # "A" | "B" | "C" | "D"


def _luma(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3].astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _erode4(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, constant_values=False)
    return mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


def _grad_xy(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(lum, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return gx, gy


def _norm_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 4:
        return 0.0
    av = a[mask].astype(np.float64)
    bv = b[mask].astype(np.float64)
    av -= av.mean()
    bv -= bv.mean()
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom < 1e-8:
        return 1.0 if float(np.linalg.norm(av - bv)) < 1e-6 else 0.0
    return float(np.dot(av, bv) / denom)


def _edge_orient_cosine(gxa: np.ndarray, gya: np.ndarray, gxb: np.ndarray, gyb: np.ndarray, mask: np.ndarray) -> float:
    """Cosine agreement of Sobel gradient directions on active interior edge pixels."""
    if not mask.any():
        return 0.0
    ma = np.hypot(gxa, gya)
    mb = np.hypot(gxb, gyb)
    # Require noticeable gradient in at least one image inside the interior mask
    edge = mask & ((ma > 20.0) | (mb > 20.0))
    if int(edge.sum()) < 4:
        return 1.0 if int(edge.sum()) == 0 else 0.0
    dot = gxa[edge] * gxb[edge] + gya[edge] * gyb[edge]
    denom = np.maximum(ma[edge] * mb[edge], 1e-6)
    # Penalize one-sided edges (edge present in A but flat in B) as cos = 0
    one_sided = (ma[edge] <= 12.0) | (mb[edge] <= 12.0)
    cos = np.where(one_sided, 0.0, np.clip(dot / denom, -1.0, 1.0))
    return float(cos.mean())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return float(inter / union) if union > 0 else 1.0


def _connected_components(mask: np.ndarray) -> tuple[int, int]:
    """Return (num_4connected_components, largest_component_area)."""
    h, w = mask.shape
    vis = np.zeros_like(mask, dtype=bool)
    count = 0
    largest = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not vis[y, x]:
                count += 1
                q = deque([(y, x)])
                vis[y, x] = True
                area = 0
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                            vis[ny, nx] = True
                            q.append((ny, nx))
                if area > largest:
                    largest = area
    return count, largest


def _zones(lum: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not mask.any():
        empty = np.zeros_like(mask, dtype=bool)
        return empty, empty
    vals = lum[mask]
    med = float(np.median(vals))
    std = float(np.std(vals))
    if std < 4.0:
        empty = np.zeros_like(mask, dtype=bool)
        return empty, empty
    hi = mask & (lum > med + 0.5 * std)
    lo = mask & (lum < med - 0.5 * std)
    return hi, lo


def analyze_lr_pair(lr_a: np.ndarray, lr_b: np.ndarray) -> PairStructureMetrics:
    """Compute structural relation metrics and classify `(lr_a, lr_b)` into A / B / C / D."""
    va = lr_a[:, :, 3] > 0
    vb = lr_b[:, :, 3] > 0
    alpha_iou = _iou(va, vb)
    union_v = va | vb
    inter_v = va & vb
    if alpha_iou < 0.85 or int(inter_v.sum()) < 8:
        return PairStructureMetrics(
            alpha_iou=round(alpha_iou, 4),
            interior_grad_corr=0.0,
            edge_orient_cos=0.0,
            highlight_iou=0.0,
            shadow_iou=0.0,
            same_rgb_frac=0.0,
            diff_interior_frac=1.0,
            diff_components=0,
            largest_diff_cc_frac=0.0,
            lum_corr=0.0,
            relation="D",
        )

    interior = _erode4(inter_v)
    if int(interior.sum()) < 4:
        interior = inter_v

    la = _luma(lr_a)
    lb = _luma(lr_b)
    gxa, gya = _grad_xy(la)
    gxb, gyb = _grad_xy(lb)
    ma = np.hypot(gxa, gya)
    mb = np.hypot(gxb, gyb)

    lum_corr = _norm_corr(la, lb, inter_v)
    grad_corr = _norm_corr(ma, mb, interior)
    orient_cos = _edge_orient_cosine(gxa, gya, gxb, gyb, interior)

    hia, loa = _zones(la, interior)
    hib, lob = _zones(lb, interior)
    hi_iou = _iou(hia, hib)
    lo_iou = _iou(loa, lob)

    same_rgb = (lr_a[:, :, :3] == lr_b[:, :, :3]).all(axis=-1) & inter_v
    same_rgb_frac = float(same_rgb.sum()) / max(int(inter_v.sum()), 1)

    diff_int = (~(lr_a[:, :, :3] == lr_b[:, :, :3]).all(axis=-1)) & interior
    n_int = max(int(interior.sum()), 1)
    diff_int_frac = float(diff_int.sum()) / n_int
    n_cc, max_cc = _connected_components(diff_int)
    max_cc_frac = float(max_cc) / max(int(diff_int.sum()), 1)

    # Classification rules (pure structural, zero filename hints):
    # A: identical silhouette, strong interior luminance + edge-magnitude + edge-direction agreement
    if (
        alpha_iou == 1.0
        and lum_corr >= 0.85
        and grad_corr >= 0.78
        and orient_cos >= 0.70
        and min(hi_iou, lo_iou) >= 0.45
    ):
        rel = "A"
    # B: shared outer/body structure with a localized decorative/functional diff region
    elif (
        alpha_iou >= 0.94
        and (same_rgb_frac >= 0.55 or (diff_int_frac <= 0.35 and lum_corr >= 0.65))
        and grad_corr >= 0.45
        and orient_cos >= 0.40
        and (n_cc <= 3 or max_cc_frac >= 0.45)
    ):
        rel = "B"
    # C: same outer silhouette, but interior structure diverges sharply (e.g. carton vs kitShovel!)
    elif alpha_iou >= 0.95:
        rel = "C"
    else:
        rel = "D"

    return PairStructureMetrics(
        alpha_iou=round(alpha_iou, 4),
        interior_grad_corr=round(grad_corr, 4),
        edge_orient_cos=round(orient_cos, 4),
        highlight_iou=round(hi_iou, 4),
        shadow_iou=round(lo_iou, 4),
        same_rgb_frac=round(same_rgb_frac, 4),
        diff_interior_frac=round(diff_int_frac, 4),
        diff_components=n_cc,
        largest_diff_cc_frac=round(max_cc_frac, 4),
        lum_corr=round(lum_corr, 4),
        relation=rel,
    )


def build_strict_template_clusters(
    lr_images: dict[str, np.ndarray],
    allow_relations: tuple[str, ...] = ("A", "B"),
) -> tuple[list[list[str]], dict[tuple[str, str], str]]:
    """Cluster sprites with complete-linkage structural guard (`A` and optionally `B` only).

    Guarantees no `C` (silhouette-only) or `D` (independent) pair can ever enter the same
    full-template recolor cluster!
    """
    names = sorted(lr_images)
    rel_cache: dict[tuple[str, str], str] = {}

    def get_rel(a: str, b: str) -> str:
        k = (a, b) if a < b else (b, a)
        if k not in rel_cache:
            rel_cache[k] = analyze_lr_pair(lr_images[a], lr_images[b]).relation
        return rel_cache[k]

    clusters: list[list[str]] = []
    for n in names:
        arr = lr_images[n]
        if arr.shape != (16, 16, 4) or not (arr[:, :, 3] > 0).any():
            continue
        placed = False
        for g in clusters:
            if all(get_rel(n, m) in allow_relations for m in g):
                g.append(n)
                placed = True
                break
        if not placed:
            clusters.append([n])
    return clusters, rel_cache
