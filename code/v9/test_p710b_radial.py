"""Unit test for P7.10b radial/concentric scope detector."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import p710b_radial_gate as rg


def test_detects_symmetric_bezel_concentric_scope() -> None:
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    ys, xs = np.indices((16, 16))
    r = np.hypot(ys - 7.5, xs - 7.5)
    # Dark outer bezel ring + green concentric interior + bright crosshair
    inside = (ys >= 1) & (ys <= 14) & (xs >= 1) & (xs <= 14)
    img[inside] = [20, 90, 30, 255]
    img[inside & (r >= 5.2)] = [15, 25, 15, 255]
    img[inside & (np.abs(r - 3.6) <= 0.6)] = [40, 180, 70, 255]
    img[inside & ((np.abs(ys - 7.5) <= 0.6) | (np.abs(xs - 7.5) <= 0.6))] = [60, 220, 90, 255]
    m = rg.radial_scope_metrics_16(img)
    assert m["lr_sym"] > 0.9 and m["tb_sym"] > 0.9 and m["ring_corr"] > 0.35, m


if __name__ == "__main__":
    test_detects_symmetric_bezel_concentric_scope()
    print("ALL P7.10b RADIAL TESTS PASSED")
