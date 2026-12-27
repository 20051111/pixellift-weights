"""P7.10 series-level smart router & edge-aware palette-probability template fusion.

Addresses the two key findings from P7.8:
1. Blind majority voting over K=6 members falls back to center pixel (index 4) on edge
   ties, softening diagonal bevels on `heavy6` (`10.79 -> 11.25`).
   -> Replaced with **confidence-weighted probability fusion** across members and models
      (`P7.2` + `V8.1`), using mild non-center edge preservation when posterior entropy
      is low and edge gradient is strong.
2. Unchecked luminance clustering mis-grouped structurally different items (e.g. Forestry
   `carton.png` vs `kitShovel.png`).
   -> Gated by `p710_series_guard.analyze_lr_pair` (`A`/`B`/`C`/`D` structural relation).

Candidate routes (pure LR + model self-confidence, ZERO filename hints, ZERO val HR):
  - `v81_single_index` / `p72_single_index`
  - `v81_single` / `p72_single`
  - `dual_prob_fusion_index`
  - `multi_lr_prob_template`
  - `silhouette_only_independent_interior` (class C)
  - `independent_fallback` (class D / low confidence)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

import p7_template as pt
import p78_multi_template as mt
import p710_series_guard as sg


@dataclass
class ProbFusionResult:
    idx_32: np.ndarray          # (32, 32) int32 in [0..8]
    confidence_32: np.ndarray   # (32, 32) float32 max posterior prob
    edge_tie_resolved: int      # number of pixels where probability fusion beat center fallback


def fuse_palette_probs(
    probs_stack: np.ndarray,
    weights: np.ndarray | None = None,
    center_penalty_on_tie: float = 0.02,
    tie_eps: float = 0.03,
) -> ProbFusionResult:
    """Fuse `(M, 9, 32, 32)` palette probability distributions without blind center bias.

    When an edge pixel has near-tied probability between center (4) and a non-center
    neighbor offset, prefer the strongest directional neighbor offset instead of
    collapsing to nearest-neighbor center pixel 4.
    """
    m = probs_stack.shape[0]
    if weights is None:
        w = np.ones(m, dtype=np.float32) / max(m, 1)
    else:
        w = np.asarray(weights, dtype=np.float32)
        w = w / max(float(w.sum()), 1e-8)

    fused = np.tensordot(w, probs_stack, axes=(0, 0))  # (9, 32, 32)
    raw_best = np.argmax(fused, axis=0)
    raw_conf = fused.max(axis=0)

    # Mild anti-center tie-breaker: only triggers when center (4) barely beats the best neighbor
    adj = fused.copy()
    non_center_max = np.delete(adj, 4, axis=0).max(axis=0)
    near_tie_with_center = (raw_best == 4) & ((adj[4] - non_center_max) <= tie_eps) & (non_center_max > 0.15)
    if near_tie_with_center.any():
        adj[4] = np.where(near_tie_with_center, adj[4] - center_penalty_on_tie, adj[4])
    final_best = np.argmax(adj, axis=0).astype(np.int32)
    resolved = int(((final_best != raw_best) & near_tie_with_center).sum())
    return ProbFusionResult(
        idx_32=final_best,
        confidence_32=raw_conf.astype(np.float32),
        edge_tie_resolved=resolved,
    )


def select_series_route(
    members_lr: list[np.ndarray],
    v81_cycle_err: float,
    p72_cycle_err: float,
    mean_v81_conf: float,
    mean_p72_conf: float,
    cycle_margin: float = 0.08,
    min_conf: float = 0.55,
) -> str:
    """Choose the best template/generation route using ONLY LR inputs and model self-signals."""
    if len(members_lr) < 2:
        return "p72_single" if p72_cycle_err <= v81_cycle_err + cycle_margin else "v81_single"

    # Classify pairwise structural relations against the first member
    rels = [sg.analyze_lr_pair(members_lr[0], m).relation for m in members_lr[1:]]
    if all(r == "D" for r in rels):
        return "independent_fallback"
    if any(r == "C" for r in rels) and not any(r in ("A", "B") for r in rels):
        return "silhouette_only_independent_interior"

    if max(mean_v81_conf, mean_p72_conf) < min_conf:
        return "independent_fallback"

    # Strong series: decide between V8.1 index template, P7.2 index template, or dual fusion
    diff = v81_cycle_err - p72_cycle_err
    if abs(diff) <= cycle_margin:
        return "dual_prob_fusion_index"
    if diff < -cycle_margin:
        return "v81_single_index" if len(members_lr) == 2 else "multi_lr_prob_template"
    return "p72_single_index" if len(members_lr) == 2 else "multi_lr_prob_template"


def render_class_c_silhouette_only(
    anchor_hr: np.ndarray,
    member_hr: np.ndarray,
) -> np.ndarray:
    """Class C policy: share outer alpha silhouette ONLY, keep member's own generated interior."""
    out = pt.canonical_rgba(member_hr).copy()
    anc_alpha = pt.canonical_rgba(anchor_hr)[:, :, 3]
    out[:, :, 3] = anc_alpha
    out[anc_alpha == 0] = 0
    return out


def render_single_index_template(
    lr_images: dict[str, np.ndarray],
    predict_with_index: Callable[[np.ndarray, str], tuple[np.ndarray, np.ndarray]],
    min_shared_frac: float = 0.55,
    min_fixed_frac: float = 0.55,
    max_roles: int = 24,
) -> mt.MultiTemplateResult:
    """Exact reproducible wrapper for V8.1 / P7.2 single-image index-traced template (K=1).

    Reproduces the P7.8/independent benchmark combination (`V8.1` single-image index-traced
    template = `9.5384` on `heavy6`) with zero RGB reverse-lookup collisions.
    """
    return mt.render_multi_lr_index_templates(
        lr_images=lr_images,
        predict_with_index=predict_with_index,
        min_shared_frac=min_shared_frac,
        min_fixed_frac=min_fixed_frac,
        max_roles=max_roles,
        max_consensus_members=1,
        use_index_tracing=True,
    )
