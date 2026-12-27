"""Local unit tests for P7.7c orthogonal grid features & P7.8 multi-LR index templates."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import p77c_grid_features as gf
import p78_multi_template as mt


def _make_radar_like() -> np.ndarray:
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(2, 14):
        for x in range(2, 14):
            if y in (2, 5, 8, 11, 13) or x in (2, 5, 8, 11, 13):
                arr[y, x] = (10, 20, 10, 255)
            else:
                arr[y, x] = (40, 170, 50, 255)
    return arr


def _make_organic_like() -> np.ndarray:
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    rng = np.random.default_rng(1)
    for y in range(2, 14):
        for x in range(2, 14):
            v = int(100 + 60 * np.sin(0.9 * (x + y)) + rng.integers(-15, 16))
            arr[y, x] = (np.clip(v, 0, 255), np.clip(v - 20, 0, 255), 50, 255)
    return arr


def test_p77c_ortho_grid():
    r = _make_radar_like()
    o = _make_organic_like()
    mr = gf.grid_continuity_16(r)
    mo = gf.grid_continuity_16(o)
    assert mr["h_line_rows"] >= 2 and mr["v_line_cols"] >= 2
    assert mr["ortho_line_score"] > mo["ortho_line_score"]
    assert mr["junctions"] > mo["junctions"]
    out_m, hits = gf.apply_orthogonal_grid_gate(
        {"r1": r, "r2": r.copy(), "o1": o},
        {"r1": np.zeros((32, 32, 4), np.uint8), "r2": np.zeros((32, 32, 4), np.uint8), "o1": np.zeros((32, 32, 4), np.uint8)},
    )
    hit_paths = {h["path"] for h in hits}
    assert "r1" in hit_paths and "r2" in hit_paths
    assert "o1" not in hit_paths


def test_p78_multi_lr_index_template():
    # Two ingots with identical body and one variable color band (two colliding RGBs test!)
    def make_ingot(band_rgb):
        a = np.zeros((16, 16, 4), dtype=np.uint8)
        a[4:12, 3:13] = (120, 120, 120, 255)
        a[7:9, 3:13] = (*band_rgb, 255)
        return a

    lr_map = {
        "a": make_ingot((200, 50, 50)),
        "b": make_ingot((50, 200, 50)),
        "c": make_ingot((50, 50, 200)),
    }

    def fake_predict(lr, name):
        # Always pick center pixel (index 4) except at noisy pixel (10,10) in member "c"
        idx = np.full((32, 32), 4, dtype=np.int32)
        if name == "c":
            idx[10, 10] = 0  # outlier noise from single member!
        hr = mt._gather_from_lr(lr, idx)
        hr[:, :, 3] = np.repeat(np.repeat(lr[:, :, 3], 2, axis=0), 2, axis=1)
        return hr, idx

    res = mt.render_multi_lr_index_templates(lr_map, fake_predict, max_consensus_members=3, use_index_tracing=True)
    assert res.series_count == 1
    assert res.reused_count == 2
    # Check variable band recolored properly & alpha_shapes == 1
    stack = np.stack([res.outputs[k] for k in ("a", "b", "c")], axis=0)
    assert len(np.unique(stack[:, :, :, 3], axis=0)) == 1
    assert tuple(res.outputs["b"][15, 10, :3]) == (50, 200, 50)
    assert tuple(res.outputs["c"][15, 10, :3]) == (50, 50, 200)
    assert tuple(res.outputs["c"][10, 10, :3]) == tuple(res.outputs["a"][10, 10, :3])  # consensus fixed outlier!


if __name__ == "__main__":
    test_p77c_ortho_grid()
    test_p78_multi_lr_index_template()
    print("ALL P7.7c & P7.8 UNIT TESTS PASSED")
