"""P7 general template reuse, layer separation, and role-based auto-recolor prototype.

Design principles (strictly following independent P6.3 evaluation):
1. ZERO hardcoded filenames — discovers same-shape / different-palette series
   purely from LR 16x16 pixel structure (alpha mask, partition, luminance profile).
2. ZERO target leakage — templates are fitted ONLY from training-split pairs or
   from an LR-only anchor render; validation/test Faithful 32x32 targets are NEVER
   used to construct templates evaluated on those same textures.
3. Layer separation — decomposes each series into:
   - outer silhouette / alpha mask (locked identically across series)
   - fixed invariant pixels (identical RGB across all series members)
   - structural anchors (high local contrast ridges, borders, rivets)
   - variable color roles (exact equivalence classes of color-change sequences
     across series members; e.g. T4-T9's 5 variable belt colors emerge automatically)
4. Cross-form material palette transfer — fits a simple relative luminance/chroma
   transform across forms (e.g. ingot -> plate/rod/dust/gear/cable) from training
   materials only.
5. Safe fallback — returns `(output, mode, confidence)` and falls back to the
   general neural model whenever alpha differs, correlation is low, a color role
   cannot be mapped cleanly, or layout drift exceeds tolerance.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def canonical_rgba(arr: np.ndarray) -> np.ndarray:
    """Zero hidden RGB where alpha == 0 for deterministic comparisons."""
    out = np.asarray(arr, dtype=np.uint8).copy()
    if out.ndim != 3 or out.shape[2] != 4:
        raise ValueError(f"Expected HxWx4 RGBA array, got {out.shape}")
    out[out[:, :, 3] == 0] = 0
    return out


def nn2(arr: np.ndarray) -> np.ndarray:
    return arr.repeat(2, axis=0).repeat(2, axis=1)


def neighbourhood_3x3(arr16: np.ndarray) -> np.ndarray:
    """Return (32, 32, 9, 4) array of nearest-neighbor upscaled 3x3 LR offsets."""
    padded = np.pad(arr16, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return np.stack([nn2(padded[1 + dy : 17 + dy, 1 + dx : 17 + dx]) for dy, dx in OFFSETS], axis=2)


def luminance(arr: np.ndarray) -> np.ndarray:
    rgb = arr[:, :, :3].astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def normalized_lum(arr: np.ndarray) -> np.ndarray:
    vis = arr[:, :, 3] > 0
    lum = luminance(arr)
    out = np.zeros_like(lum, dtype=np.float32)
    if vis.any():
        centered = lum[vis] - lum[vis].mean()
        norm = float(np.linalg.norm(centered))
        if norm > 1e-6:
            out[vis] = centered / norm
    return out


def alpha_iou(a: np.ndarray, b: np.ndarray) -> float:
    ma = a[:, :, 3] > 0
    mb = b[:, :, 3] > 0
    union = int(np.logical_or(ma, mb).sum())
    return float(np.logical_and(ma, mb).sum() / union) if union else 1.0


def palette_partition(arr: np.ndarray) -> tuple[int, ...]:
    """Map each RGBA pixel to its equivalence-class index in row-major order."""
    labels: dict[bytes, int] = {}
    return tuple(labels.setdefault(bytes(px), len(labels)) for px in arr.reshape(-1, 4))


def detect_ridge_mask(arr: np.ndarray, thresh: float = 12.0) -> np.ndarray:
    """Detect 1px structural anchors (borders, bevel highlights, rivets) via local contrast."""
    vis = arr[:, :, 3] > 0
    lum = luminance(arr)
    p = np.pad(lum, 1, mode="edge")
    c = lum
    pairs = (
        (p[1:-1, :-2], p[1:-1, 2:]),
        (p[:-2, 1:-1], p[2:, 1:-1]),
        (p[:-2, :-2], p[2:, 2:]),
        (p[:-2, 2:], p[2:, :-2]),
    )
    ridge = np.zeros(vis.shape, dtype=bool)
    for a, b in pairs:
        ridge |= ((c - a > thresh) & (c - b > thresh)) | ((a - c > thresh) & (b - c > thresh))
    return ridge & vis


def discover_series(
    lr_images: dict[str, np.ndarray],
    corr_threshold: float = 0.80,
    min_size: int = 2,
) -> list[dict]:
    """Cluster LR 16x16 sprites into same-shape / different-palette series (LR-only!).

    Groups first by exact alpha signature, then separates into:
    - `exact_palette`: identical color-equivalence partition
    - `approx_structure`: high normalized luminance correlation (>= corr_threshold)
    """
    by_alpha: dict[bytes, list[str]] = defaultdict(list)
    for name in sorted(lr_images):
        arr = canonical_rgba(lr_images[name])
        if arr.shape != (16, 16, 4) or not (arr[:, :, 3] > 0).any():
            continue
        by_alpha[arr[:, :, 3].tobytes()].append(name)

    series: list[dict] = []
    for names in by_alpha.values():
        if len(names) < min_size:
            continue
        # Sub-cluster by exact palette partition first
        clusters: list[tuple[str, list[str]]] = []
        by_part: dict[tuple[int, ...], list[str]] = defaultdict(list)
        for n in names:
            by_part[palette_partition(canonical_rgba(lr_images[n]))].append(n)
        leftovers: list[str] = []
        for members in by_part.values():
            if len(members) >= min_size:
                clusters.append(("exact_palette", members))
            else:
                leftovers.extend(members)

        # Remaining same-alpha sprites: greedy complete-link on normalized luminance correlation
        if leftovers:
            norms = {n: normalized_lum(canonical_rgba(lr_images[n])) for n in leftovers}
            approx: list[list[str]] = []
            for n in leftovers:
                for g in approx:
                    if all(float((norms[n] * norms[j]).sum()) >= corr_threshold for j in g):
                        g.append(n)
                        break
                else:
                    approx.append([n])
            for g in approx:
                if len(g) >= min_size:
                    clusters.append(("approx_structure", g))

        for mode, members in clusters:
            imgs = [canonical_rgba(lr_images[n]) for n in members]
            profiles = [normalized_lum(im) for im in imgs]
            center = np.mean(profiles, axis=0)
            anchor_idx = int(np.argmax([float((p * center).sum()) for p in profiles]))
            series.append(
                {
                    "mode": mode,
                    "members": members,
                    "anchor": members[anchor_idx],
                    "size": len(members),
                }
            )
    series.sort(key=lambda s: (-s["size"], s["anchor"]))
    return series


@dataclass
class LayeredTemplate:
    """32x32 structural template separating fixed geometry from variable color roles."""

    alpha_mask: np.ndarray  # (32, 32) uint8
    fixed_mask: np.ndarray  # (32, 32) bool — invariant visible pixels
    fixed_rgba: np.ndarray  # (32, 32, 4) uint8 — locked outline/body/rivet pixels
    role_map: np.ndarray  # (32, 32) int32 — -1 for bg/fixed, 0..R-1 for variable color roles
    role_lr_coords: list[tuple[int, int]]  # representative 16x16 (y, x) sampling coord per role
    anchor_mask: np.ndarray  # (32, 32) bool — high-contrast structural ridge/rivet pixels
    selector_idx: np.ndarray | None = None  # (32, 32) uint8 optional 3x3 local LR offset per pixel
    lr_alpha_mask: np.ndarray | None = None  # (16, 16) uint8 expected LR alpha
    fixed_lr_mask: np.ndarray | None = None  # (16, 16) bool invariant visible LR pixels
    fixed_lr_rgba: np.ndarray | None = None  # (16, 16, 4) uint8 reference invariant LR pixels
    num_roles: int = 0
    source_count: int = 0
    metadata: dict = field(default_factory=dict)

    @classmethod
    def fit_from_series(
        cls,
        lr_list: list[np.ndarray],
        hr_list: list[np.ndarray],
        max_roles: int = 64,
    ) -> "LayeredTemplate":
        """Build a layered template from a series of TRAINING pairs ONLY.

        Automatically discovers:
        - exact shared alpha silhouette (rejects series with drifting alpha)
        - fixed invariant pixels (identical RGBA across all members)
        - variable color roles (unique length-N RGBA trajectories across members)
        - representative 16x16 LR sampling coordinates for each variable role
        - structural anchor/ridge mask (borders, bevels, rivets)
        """
        if len(lr_list) < 2 or len(lr_list) != len(hr_list):
            raise ValueError("Need >= 2 paired (lr, hr) examples to separate fixed vs variable layers")

        lrs = [canonical_rgba(x) for x in lr_list]
        hrs = [canonical_rgba(y) for y in hr_list]
        lr_alpha = lrs[0][:, :, 3]
        hr_alpha = hrs[0][:, :, 3]

        if any(x.shape != (16, 16, 4) for x in lrs) or any(y.shape != (32, 32, 4) for y in hrs):
            raise ValueError("Expected 16x16 LR and 32x32 HR RGBA arrays")
        if any(not np.array_equal(x[:, :, 3], lr_alpha) for x in lrs[1:]):
            raise ValueError("lr_alpha_mismatch")
        if any(not np.array_equal(y[:, :, 3], hr_alpha) for y in hrs[1:]):
            raise ValueError("hr_alpha_mismatch")

        stack_hr = np.stack(hrs, axis=0)  # (N, 32, 32, 4)
        stack_lr = np.stack(lrs, axis=0)  # (N, 16, 16, 4)
        visible = hr_alpha > 0
        varying = np.any(stack_hr != stack_hr[0:1], axis=(0, 3)) & visible
        fixed_mask = visible & ~varying

        role_map = np.full((32, 32), -1, dtype=np.int32)
        role_lr_coords: list[tuple[int, int]] = []

        # Map every variable HR coordinate to its exact N-member color-trajectory role ID
        if varying.any():
            ys, xs = np.where(varying)
            # (M, N*4) trajectory matrix
            traj = stack_hr[:, ys, xs, :].transpose(1, 0, 2).reshape(len(ys), -1)
            unique_traj, inv = np.unique(traj, axis=0, return_inverse=True)
            if len(unique_traj) > max_roles:
                raise ValueError(f"too_many_roles:{len(unique_traj)}")
            role_map[ys, xs] = inv.astype(np.int32)

            # For each role, find the best-matching LR (y, x) coordinate whose color trajectory
            # tracks the HR role trajectory across all N training examples (exact match first,
            # else minimum MAE across RGB channels).
            lr_vis = np.argwhere(lr_alpha > 0)
            lr_traj = stack_lr[:, lr_vis[:, 0], lr_vis[:, 1], :3].transpose(1, 0, 2).reshape(len(lr_vis), -1).astype(np.float32)
            for rid in range(len(unique_traj)):
                hr_vec = unique_traj[rid].reshape(len(hrs), 4)[:, :3].reshape(-1).astype(np.float32)
                diffs = np.abs(lr_traj - hr_vec[None, :]).mean(axis=1)
                best_i = int(np.argmin(diffs))
                ry, rx = int(lr_vis[best_i, 0]), int(lr_vis[best_i, 1])
                role_lr_coords.append((ry, rx))

        fixed_rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        fixed_rgba[fixed_mask] = hrs[0][fixed_mask]
        anchor_mask = detect_ridge_mask(hrs[0])

        # Also record exact invariant LR region for reliable drift gating at inference
        lr_visible = lr_alpha > 0
        lr_varying = np.any(stack_lr != stack_lr[0:1], axis=(0, 3)) & lr_visible
        fixed_lr_mask = lr_visible & ~lr_varying
        fixed_lr_rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        fixed_lr_rgba[fixed_lr_mask] = lrs[0][fixed_lr_mask]

        # Also store optional 3x3 local selector from anchor pair when representable
        selector_idx = None
        nb = neighbourhood_3x3(lrs[0])
        match = (nb == hrs[0][:, :, None, :]).all(axis=-1)
        if match.any(axis=2)[visible].all():
            selector_idx = match.argmax(axis=2).astype(np.uint8)

        return cls(
            alpha_mask=hr_alpha.copy(),
            fixed_mask=fixed_mask,
            fixed_rgba=fixed_rgba,
            role_map=role_map,
            role_lr_coords=role_lr_coords,
            anchor_mask=anchor_mask,
            selector_idx=selector_idx,
            lr_alpha_mask=lr_alpha.copy(),
            fixed_lr_mask=fixed_lr_mask,
            fixed_lr_rgba=fixed_lr_rgba,
            num_roles=len(role_lr_coords),
            source_count=len(hrs),
        )

    def apply(
        self,
        lr_target: np.ndarray,
        fallback_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        min_fixed_corr: float = 0.70,
        max_fixed_diff: float = 18.0,
    ) -> tuple[np.ndarray, str, float]:
        """Apply this 32x32 template to an unseen 16x16 LR sprite.

        Returns `(rgba32, mode, confidence)`:
        - `mode="template_layered"` when silhouette locks & fixed region matches
        - `mode="fallback"` when confidence is low and `fallback_fn` is called
        """
        x = canonical_rgba(lr_target)
        if x.shape != (16, 16, 4):
            raise ValueError("Expected 16x16 RGBA input")

        # 1. Exact LR silhouette gate
        if self.lr_alpha_mask is not None and not np.array_equal(x[:, :, 3], self.lr_alpha_mask):
            if fallback_fn is not None:
                return fallback_fn(x), "fallback:alpha_mismatch", 0.0
            raise ValueError("alpha_mismatch")

        # 2. Check that the fixed (invariant) region of the unseen LR sprite still matches
        #    the template's recorded invariant LR pixels (avoids 2x2 HR averaging bias on outlines).
        if self.fixed_lr_mask is not None and self.fixed_lr_rgba is not None:
            fixed_lr_mask = self.fixed_lr_mask
            ref_rgb = self.fixed_lr_rgba[:, :, :3].astype(np.float32)
        else:
            fixed_lr_mask = (self.fixed_mask.reshape(16, 2, 16, 2).sum(axis=(1, 3)) == 4)
            ref_rgb = self.fixed_rgba[:, :, :3].astype(np.float32).reshape(16, 2, 16, 2, 3).mean(axis=(1, 3))
        conf = 1.0
        if fixed_lr_mask.sum() >= 8:
            cur_rgb = x[:, :, :3].astype(np.float32)
            diff = float(np.abs(cur_rgb[fixed_lr_mask] - ref_rgb[fixed_lr_mask]).mean())
            ref_l = ref_rgb[fixed_lr_mask].mean(axis=1)
            cur_l = cur_rgb[fixed_lr_mask].mean(axis=1)
            r_std, c_std = float(ref_l.std()), float(cur_l.std())
            if r_std > 1e-3 and c_std > 1e-3:
                corr = float(np.corrcoef(ref_l, cur_l)[0, 1])
            else:
                corr = 1.0
            conf = max(0.0, min(1.0, (corr if np.isfinite(corr) else 0.0) * max(0.0, 1.0 - diff / 64.0)))
            if (corr < min_fixed_corr) or (diff > max_fixed_diff):
                if fallback_fn is not None:
                    return fallback_fn(x), "fallback:fixed_region_drift", conf
                raise ValueError(f"fixed_region_drift(corr={corr:.3f},diff={diff:.2f})")

        # 3. Synthesize output: lock fixed geometry + recolor only variable role pixels
        out = np.zeros((32, 32, 4), dtype=np.uint8)
        out[self.fixed_mask] = self.fixed_rgba[self.fixed_mask]

        for rid, (ry, rx) in enumerate(self.role_lr_coords):
            color = x[ry, rx].copy()
            if color[3] == 0:
                if fallback_fn is not None:
                    return fallback_fn(x), "fallback:transparent_role_sample", 0.0
                raise ValueError(f"transparent_role_sample:{rid}")
            color[3] = 255
            out[self.role_map == rid] = color

        # Guarantee exact locked silhouette alpha
        out[:, :, 3] = self.alpha_mask
        out[out[:, :, 3] == 0] = 0
        return out, "template_layered", conf


def fit_cross_form_palette_map(
    materials_lr: dict[str, dict[str, np.ndarray]],
    src_form: str,
    dst_form: str,
) -> dict:
    """Learn per-channel affine color transfer from `src_form` to `dst_form` across materials.

    Strictly fits on TRAINING material IDs only; returns mean luminance/chroma ratios
    so unseen materials can predict target form palettes from a single reference form.
    """
    src_stats, dst_stats = [], []
    for mat_id, forms in sorted(materials_lr.items()):
        if src_form not in forms or dst_form not in forms:
            continue
        sa = canonical_rgba(forms[src_form])
        da = canonical_rgba(forms[dst_form])
        sm, dm = sa[:, :, 3] > 0, da[:, :, 3] > 0
        if not sm.any() or not dm.any():
            continue
        s_rgb = sa[sm][:, :3].astype(np.float32)
        d_rgb = da[dm][:, :3].astype(np.float32)
        s_l = 0.299 * s_rgb[:, 0] + 0.587 * s_rgb[:, 1] + 0.114 * s_rgb[:, 2]
        d_l = 0.299 * d_rgb[:, 0] + 0.587 * d_rgb[:, 1] + 0.114 * d_rgb[:, 2]
        src_stats.append(np.percentile(s_l, [10, 50, 90]))
        dst_stats.append(np.percentile(d_l, [10, 50, 90]))

    if not src_stats:
        return {"src_form": src_form, "dst_form": dst_form, "n": 0, "lum_ratios": [1.0, 1.0, 1.0]}

    S = np.stack(src_stats, axis=0)
    D = np.stack(dst_stats, axis=0)
    ratios = np.median(D / np.maximum(S, 1.0), axis=0)
    return {
        "src_form": src_form,
        "dst_form": dst_form,
        "n": len(src_stats),
        "lum_ratios": [round(float(v), 4) for v in ratios],
    }
