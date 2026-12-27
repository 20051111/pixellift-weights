"""Unit tests for P7.10 series router & edge-aware palette probability fusion."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import p710_series_router as sr


def test_edge_aware_prob_fusion_avoids_center_collapse() -> None:
    probs = np.zeros((2, 9, 32, 32), dtype=np.float32)
    # Center pixel (4) barely edges out neighbor (1) by 0.01 at all pixels
    probs[:, 4] = 0.41
    probs[:, 1] = 0.40
    probs[:, 0] = 0.19
    res = sr.fuse_palette_probs(probs, center_penalty_on_tie=0.02, tie_eps=0.03)
    assert res.edge_tie_resolved == 32 * 32
    assert (res.idx_32 == 1).all()


def test_router_respects_class_c_and_d() -> None:
    a = np.zeros((16, 16, 4), dtype=np.uint8)
    a[2:14, 2:14] = [180, 140, 100, 255]
    a[7:9, 2:14] = [230, 220, 180, 255]

    c = np.zeros((16, 16, 4), dtype=np.uint8)
    c[2:14, 2:14] = [60, 60, 70, 255]
    for i in range(3, 13):
        c[i, 15 - i] = [220, 190, 120, 255]
    assert sr.select_series_route([a, c], 0.2, 0.2, 0.9, 0.9) == "silhouette_only_independent_interior"

    d = np.zeros((16, 16, 4), dtype=np.uint8)
    d[5:11, 1:15] = [100, 200, 100, 255]
    assert sr.select_series_route([a, d], 0.2, 0.2, 0.9, 0.9) == "independent_fallback"


def test_router_picks_v81_p72_or_dual() -> None:
    a = np.zeros((16, 16, 4), dtype=np.uint8)
    a[2:14, 2:14] = [160, 120, 80, 255]
    a[2, 2:14] = [210, 170, 120, 255]
    a[13, 2:14] = [90, 60, 35, 255]
    b = a.copy()
    b[:, :, :3] = a[:, :, [2, 0, 1]]
    assert sr.select_series_route([a, b], 0.10, 0.30, 0.9, 0.9) == "v81_single_index"
    assert sr.select_series_route([a, b], 0.30, 0.10, 0.9, 0.9) == "p72_single_index"
    assert sr.select_series_route([a, b], 0.20, 0.22, 0.9, 0.9) == "dual_prob_fusion_index"


if __name__ == "__main__":
    test_edge_aware_prob_fusion_avoids_center_collapse()
    test_router_respects_class_c_and_d()
    test_router_picks_v81_p72_or_dual()
    print("ALL P7.10 ROUTER TESTS PASSED")
