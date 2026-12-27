"""P7.8 multi-LR collaborative HD template + direct network palette-index tracing.

Directly implements the P7.8 architecture requested after P7.7:
1. Direct palette-index tracing: reads the exact `idx = logits.argmax(1)` chosen by
   `net8.render` from the 3x3 row-major palette `model_v4.palette(x)` instead of reverse-
   looking up RGB values (which breaks when two adjacent LR pixels share the same RGB).
2. Multi-LR collaborative consensus template: instead of trusting a single anchor sprite,
   runs the neural model on up to K representative members of an unknown LR series (and
   optionally multiple checkpoints such as P7.2 + V8.1) and takes pixel-wise majority vote
   over:
     - shared silhouette alpha mask
     - source 3x3 palette offset index (0..8)
   Then maps each 32x32 pixel directly to its consensus LR source coordinate `(ry, rx)`:
     - if `(ry, rx)` is a variable color role -> recolor from each member's LR `(ry, rx)`
     - otherwise -> lock the fixed structural color from the consensus palette offset!
3. Also emits explicit layer-decomposition stats per series:
   contour, fixed_structure, variable_role, highlight_px, shadow_px, decor_px.

Zero hardcoded filenames, zero validation Faithful 32x32 target access!
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

import p7_template as pt
import p71_series_template as st

# Matches `code/v8.1/model_v4.py:palette(x)` EXACTLY:
#   tiles = stack([z[:,:,i:i+h,j:j+w] for i in range(3) for j in range(3)], 2)
PAL_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (i - 1, j - 1) for i in range(3) for j in range(3)
)


@dataclass
class MultiTemplateResult:
    outputs: dict[str, np.ndarray]
    modes: dict[str, str]
    series_count: int
    reused_count: int
    series_meta: list[dict]
    member_to_anchor: dict[str, str]


def _luma_u8(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3].astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _source_coords_32(idx_32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert 32x32 chosen palette indices (0..8) to parent 16x16 LR coords (ry, rx)."""
    ys, xs = np.indices((32, 32))
    py = ys // 2
    px = xs // 2
    dy = np.take(np.array([o[0] for o in PAL_OFFSETS], dtype=np.int32), idx_32)
    dx = np.take(np.array([o[1] for o in PAL_OFFSETS], dtype=np.int32), idx_32)
    return py + dy, px + dx


def _majority_vote_idx(idx_stack: np.ndarray) -> np.ndarray:
    """Pixel-wise majority vote over (M, 32, 32) palette indices in [0..8], tie-break to center (4)."""
    m = idx_stack.shape[0]
    counts = np.zeros((9, 32, 32), dtype=np.int32)
    for k in range(9):
        counts[k] = (idx_stack == k).sum(axis=0)
    # Slight tie-break preference for center pixel (index 4)
    best = np.argmax(counts, axis=0)
    max_c = counts.max(axis=0)
    tie_center = (counts[4] == max_c)
    best[tie_center] = 4
    return best.astype(np.int32)


def _gather_from_lr(lr16: np.ndarray, idx_32: np.ndarray) -> np.ndarray:
    """Gather exact RGB from 16x16 LR using `model_v4.palette` zero-padded 3x3 index map."""
    pad = np.pad(lr16, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
    ys, xs = np.indices((32, 32))
    py = ys // 2 + 1
    px = xs // 2 + 1
    dy = np.take(np.array([o[0] for o in PAL_OFFSETS], dtype=np.int32), idx_32)
    dx = np.take(np.array([o[1] for o in PAL_OFFSETS], dtype=np.int32), idx_32)
    return pad[py + dy, px + dx]


def _layer_stats(
    alpha_32: np.ndarray,
    is_var_32: np.ndarray,
    ref_hr_32: np.ndarray,
) -> dict[str, int]:
    """Summarize explicit HD template layer decomposition."""
    vis = alpha_32 > 0
    if not vis.any():
        return {"contour": 0, "fixed": 0, "variable": 0, "highlight": 0, "shadow": 0, "decor": 0}
    pv = np.pad(vis, 1, constant_values=False)
    contour = vis & ~(pv[:-2, 1:-1] & pv[2:, 1:-1] & pv[1:-1, :-2] & pv[1:-1, 2:])
    lum = _luma_u8(ref_hr_32)
    med = float(np.median(lum[vis]))
    std = float(np.std(lum[vis]))
    highlight = vis & ~is_var_32 & (lum > med + 0.65 * std)
    shadow = vis & ~is_var_32 & (lum < med - 0.65 * std)
    # High-frequency local decor pixels inside fixed interior
    pl = np.pad(lum, 1, mode="edge")
    lap = np.abs(4 * lum - pl[:-2, 1:-1] - pl[2:, 1:-1] - pl[1:-1, :-2] - pl[1:-1, 2:])
    decor = vis & ~contour & ~is_var_32 & (lap > 36.0)
    return {
        "contour": int(contour.sum()),
        "fixed": int((vis & ~is_var_32).sum()),
        "variable": int((vis & is_var_32).sum()),
        "highlight": int(highlight.sum()),
        "shadow": int(shadow.sum()),
        "decor": int(decor.sum()),
    }


def render_multi_lr_index_templates(
    lr_images: dict[str, np.ndarray],
    predict_with_index: Callable[[np.ndarray, str], tuple[np.ndarray, np.ndarray]],
    corr_threshold: float = 0.85,
    min_shared_frac: float = 0.55,
    min_fixed_frac: float = 0.55,
    max_roles: int = 24,
    max_consensus_members: int = 6,
    use_index_tracing: bool = True,
    fallback_render: Callable[[np.ndarray, str], np.ndarray] | None = None,
) -> MultiTemplateResult:
    """Build multi-LR collaborative HD templates using direct palette-index tracing.

    `predict_with_index(lr_rgba_u8, name)` returns `(hr_rgba_u8, pal_idx_32x32_int32)`.
    When `max_consensus_members == 1`, reproduces single-anchor synthesis for clean ablation.
    When `use_index_tracing == False`, falls back to RGB reverse-lookup for clean ablation.
    """
    canon = {k: pt.canonical_rgba(v) for k, v in lr_images.items()}
    by_alpha: dict[bytes, list[str]] = defaultdict(list)
    for name in sorted(canon):
        arr = canon[name]
        if arr.shape == (16, 16, 4) and (arr[:, :, 3] > 0).any():
            by_alpha[arr[:, :, 3].tobytes()].append(name)

    def _single_hr(name: str) -> np.ndarray:
        if fallback_render is not None:
            return pt.canonical_rgba(fallback_render(canon[name], name))
        return pt.canonical_rgba(predict_with_index(canon[name], name)[0])

    outputs: dict[str, np.ndarray] = {}
    modes: dict[str, str] = {}
    series_meta: list[dict] = []
    member_to_anchor: dict[str, str] = {}
    series_count = 0
    reused_count = 0

    for names in by_alpha.values():
        if len(names) < 2:
            for n in names:
                outputs[n] = _single_hr(n)
                modes[n] = "neural:singleton"
            continue

        norms = {n: pt.normalized_lum(canon[n]) for n in names}
        vis_count = max(int((canon[names[0]][:, :, 3] > 0).sum()), 1)

        def compatible(a: str, b: str) -> bool:
            ia, ib = canon[a], canon[b]
            same_rgb = (ia[:, :, :3] == ib[:, :, :3]).all(axis=-1) & (ia[:, :, 3] > 0)
            return (float(same_rgb.sum()) / vis_count) >= min_shared_frac or float((norms[a] * norms[b]).sum()) >= corr_threshold

        clusters: list[list[str]] = []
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
                outputs[n] = _single_hr(n)
                modes[n] = "neural:singleton"
                continue

            lrs = [canon[n] for n in g]
            lr_alpha, fixed_lr, role_map_16, role_coords = st._local_lr_roles(lrs)

            profiles = [norms[n] for n in g]
            center = np.mean(profiles, axis=0)
            sims = [float((p * center).sum()) for p in profiles]
            ranked = [g[i] for i in np.argsort(sims)[::-1]]
            anchor_name = ranked[0]
            for n in g:
                member_to_anchor[n] = anchor_name

            vis_n = max(int((lr_alpha > 0).sum()), 1)
            fixed_frac = float(fixed_lr.sum()) / vis_n
            if fixed_frac < min_fixed_frac or len(role_coords) > max_roles:
                for n in g:
                    outputs[n] = _single_hr(n)
                    modes[n] = "neural:low_fixed_frac"
                continue

            # Pick up to K most central members for collaborative consensus
            k_sel = min(len(ranked), max(max_consensus_members, 1))
            selected = ranked[:k_sel]
            hr_list: list[np.ndarray] = []
            idx_list: list[np.ndarray] = []
            for m_name in selected:
                hr_m, idx_m = predict_with_index(canon[m_name], m_name)
                hr_list.append(pt.canonical_rgba(hr_m))
                idx_list.append(np.asarray(idx_m, dtype=np.int32))

            # 1. Shared silhouette alpha: majority vote across consensus members
            alpha_stack = np.stack([(h[:, :, 3] > 0).astype(np.int32) for h in hr_list], axis=0)
            alpha_vote = alpha_stack.sum(axis=0)
            # Keep pixel visible if >= half agree (tie -> anchor)
            anchor_vis = hr_list[0][:, :, 3] > 0
            locked_vis_32 = np.where(alpha_vote * 2 == k_sel, anchor_vis, alpha_vote * 2 > k_sel)
            locked_alpha_32 = np.where(locked_vis_32, np.uint8(255), np.uint8(0))

            if use_index_tracing:
                # 2. Direct palette-index consensus voting (zero RGB collision ambiguity!)
                cons_idx_32 = _majority_vote_idx(np.stack(idx_list, axis=0))
                ry_32, rx_32 = _source_coords_32(cons_idx_32)
                in_bounds = (ry_32 >= 0) & (ry_32 < 16) & (rx_32 >= 0) & (rx_32 < 16)
                role_map_32 = np.full((32, 32), -1, dtype=np.int32)
                role_map_32[in_bounds] = role_map_16[ry_32[in_bounds], rx_32[in_bounds]]
                # Guard: never map a visible pixel onto an out-of-bounds/transparent source
                anchor_gathered = _gather_from_lr(canon[anchor_name], cons_idx_32)
                bad_src = locked_vis_32 & (anchor_gathered[:, :, 3] == 0)
                if bad_src.any():
                    # Fallback to direct parent pixel index 4 for those edge pixels
                    cons_idx_32[bad_src] = 4
                    ry_b, rx_b = _source_coords_32(cons_idx_32)
                    role_map_32[bad_src] = role_map_16[ry_b[bad_src], rx_b[bad_src]]
                    anchor_gathered = _gather_from_lr(canon[anchor_name], cons_idx_32)
                fixed_base_32 = anchor_gathered
            else:
                # Legacy RGB reverse-lookup for exact ablation comparison
                role_map_32, locked_alpha_32 = st._extract_anchor_32_role_map(
                    canon[anchor_name], hr_list[0], role_map_16, len(role_coords)
                )
                cons_idx_32 = None
                fixed_base_32 = hr_list[0]

            is_var_32 = (locked_alpha_32 > 0) & (role_map_32 >= 0)
            fixed_mask_32 = (locked_alpha_32 > 0) & (role_map_32 < 0)
            series_count += 1
            series_meta.append(
                {
                    "anchor": anchor_name,
                    "size": len(g),
                    "consensus_k": k_sel,
                    "index_tracing": use_index_tracing,
                    "fixed_lr_frac": round(fixed_frac, 4),
                    "num_roles": len(role_coords),
                    "layers": _layer_stats(locked_alpha_32, is_var_32, fixed_base_32),
                }
            )

            for n in g:
                cur_lr = canon[n]
                if use_index_tracing and cons_idx_32 is not None:
                    # Directly gather every pixel from this member's LR via the consensus index map!
                    # Fixed pixels automatically stay identical (their source LR pixel never varies),
                    # and variable-role pixels automatically inherit exact member color!
                    out = _gather_from_lr(cur_lr, cons_idx_32).copy()
                    # Lock alpha to consensus silhouette
                    out[:, :, 3] = locked_alpha_32
                    out[locked_alpha_32 == 0] = 0
                else:
                    out = np.zeros((32, 32, 4), dtype=np.uint8)
                    out[fixed_mask_32] = fixed_base_32[fixed_mask_32]
                    for rid, (ry, rx) in enumerate(role_coords):
                        c = cur_lr[ry, rx].copy()
                        c[3] = 255
                        out[role_map_32 == rid] = c
                    out[:, :, 3] = locked_alpha_32
                    out[locked_alpha_32 == 0] = 0
                outputs[n] = out
                modes[n] = "p78_consensus_anchor" if n == anchor_name else "p78_consensus_recolor"
                if n != anchor_name:
                    reused_count += 1

    return MultiTemplateResult(
        outputs=outputs,
        modes=modes,
        series_count=series_count,
        reused_count=reused_count,
        series_meta=series_meta,
        member_to_anchor=member_to_anchor,
    )
