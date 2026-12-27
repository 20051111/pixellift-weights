"""Unit tests for P7.10 4-class template mis-grouping guard (`p710_series_guard.py`)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import p710_series_guard as sg


def _base_box() -> np.ndarray:
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    img[2:14, 2:14] = [160, 120, 80, 255]
    # Clear bevel/shading structure
    img[2, 2:14] = [210, 170, 120, 255]
    img[13, 2:14] = [90, 60, 35, 255]
    img[2:14, 2] = [200, 160, 110, 255]
    img[2:14, 13] = [95, 65, 40, 255]
    return img


def test_class_a_recolor() -> None:
    a = _base_box()
    # Same shading/structure, rotated color channels (copper -> teal)
    b = a.copy()
    b[:, :, :3] = a[:, :, [2, 0, 1]]
    m = sg.analyze_lr_pair(a, b)
    assert m.relation == "A", f"Expected A, got {m}"


def test_class_b_local_decor() -> None:
    a = _base_box()
    b = a.copy()
    # Compact 3x3 decorative emblem in the center
    b[6:9, 6:9] = [40, 200, 220, 255]
    m = sg.analyze_lr_pair(a, b)
    assert m.relation == "B", f"Expected B, got {m}"


def test_class_c_silhouette_only_like_carton_vs_kit() -> None:
    # Identical 12x12 outer silhouette, completely different interior motif (e.g. carton vs kitShovel)
    carton = _base_box()
    carton[4:12, 4:12] = [180, 150, 110, 255]
    carton[7:9, 2:14] = [230, 220, 180, 255]  # horizontal tape band

    kit = _base_box()
    kit[4:12, 4:12] = [60, 60, 65, 255]
    # Diagonal shovel blade + handle inside the same outer frame
    for i in range(4, 12):
        kit[i, 15 - i] = [210, 180, 120, 255]
    kit[4:7, 9:12] = [230, 235, 240, 255]

    m = sg.analyze_lr_pair(carton, kit)
    assert m.relation == "C", f"Expected C, got {m}"
    clusters, _ = sg.build_strict_template_clusters({"carton": carton, "kit": kit}, allow_relations=("A",))
    assert len(clusters) == 2, f"Should NOT merge carton & kit: {clusters}"


def test_class_d_independent() -> None:
    a = _base_box()
    b = np.zeros((16, 16, 4), dtype=np.uint8)
    b[5:11, 1:15] = [120, 200, 120, 255]
    m = sg.analyze_lr_pair(a, b)
    assert m.relation == "D", f"Expected D, got {m}"


if __name__ == "__main__":
    test_class_a_recolor()
    test_class_b_local_decor()
    test_class_c_silhouette_only_like_carton_vs_kit()
    test_class_d_independent()
    print("ALL P7.10 GUARD TESTS PASSED")
