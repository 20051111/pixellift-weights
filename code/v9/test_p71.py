"""Unit tests for P7.1 inference-time series templates & deterministic grid gate."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))

import p71_grid_gate as gg
import p71_series_template as st
import p7_metrics as pm
import p7_template as pt


def _make_alloy_lr(band_rgb: tuple[int, int, int]) -> np.ndarray:
    lr = np.zeros((16, 16, 4), dtype=np.uint8)
    lr[3:13, 2:14] = (135, 140, 145, 255)
    lr[3, 2:14] = (40, 42, 45, 255)
    lr[12, 2:14] = (40, 42, 45, 255)
    lr[3:13, 2] = (40, 42, 45, 255)
    lr[3:13, 13] = (40, 42, 45, 255)
    # 2x1 fixed highlight rivets
    lr[5, 4] = (230, 230, 235, 255)
    lr[5, 11] = (230, 230, 235, 255)
    # Variable alloy band across 3 rows
    lr[7:10, 4:12] = (*band_rgb, 255)
    return lr


def test_unknown_series_recolor_locks_silhouette() -> None:
    colors = [
        (220, 60, 60),
        (60, 200, 70),
        (50, 110, 230),
        (220, 210, 50),
        (190, 70, 210),
        (50, 200, 210),
    ]
    lr_map = {f"unseen_tier_{i}.png": _make_alloy_lr(c) for i, c in enumerate(colors)}

    call_count = {"n": 0}
    def noisy_neural_render(x: np.ndarray, name: str) -> np.ndarray:
        call_count["n"] += 1
        # Simulate drifting alpha silhouette per call (just like V8.1/P6.3/P7!)
        out = pt.nn2(x)
        idx = int(name.split("_")[-1].split(".")[0])
        out[6, 4 + idx, 3] = 0
        return out

    res = st.render_with_lr_series_templates(lr_map, noisy_neural_render)
    assert res.series_count == 1
    assert res.reused_count == 5
    assert call_count["n"] == 1, f"expected ONLY 1 neural call for 6-item series, got {call_count['n']}"

    # Verify locked identical silhouette across ALL 6 unseen items
    outs = [res.outputs[f"unseen_tier_{i}.png"] for i in range(6)]
    alpha_shapes = len(np.unique(np.stack([o[:, :, 3] for o in outs], axis=0), axis=0))
    assert alpha_shapes == 1, f"expected alpha_shapes=1, got {alpha_shapes}"
    # Verify band colour actually transferred to member 5
    assert tuple(outs[5][16, 16, :3]) == colors[5], outs[5][16, 16]
    # Verify fixed outer body colour stayed locked
    assert tuple(outs[5][6, 4, :3]) == (40, 42, 45)
    print("PASS test_unknown_series_recolor_locks_silhouette:", res.series_meta)


def test_grid_gate_catches_checkerboard_and_skips_organic() -> None:
    # 1. Synthetic checkerboard/radar grid (16x16 filled)
    radar = np.zeros((16, 16, 4), dtype=np.uint8)
    radar[1:15, 1:15] = (40, 140, 45, 255)
    yy, xx = np.indices((16, 16))
    grid = ((yy % 2 == 0) ^ (xx % 2 == 0)) & (yy >= 2) & (yy < 14) & (xx >= 2) & (xx < 14)
    radar[grid] = (80, 210, 90, 255)
    # Crosshair
    radar[7:9, 2:14] = (20, 80, 25, 255)
    radar[2:14, 7:9] = (20, 80, 25, 255)

    shredded = pt.nn2(radar).copy()
    # Add synthetic 1px neural noise/shredding
    rng = np.random.default_rng(7)
    noise = rng.integers(-40, 40, size=(32, 32, 1))
    shredded[:, :, :3] = np.clip(shredded[:, :, :3].astype(np.int32) + noise, 0, 255).astype(np.uint8)
    shredded[:, :, 3] = pt.nn2(radar)[:, :, 3]

    hit, meta = gg.should_preserve_nearest_grid(radar, shredded)
    assert hit, f"expected grid gate to preserve checkerboard/radar, got {meta}"

    # 2. Smooth organic gradient blob should NOT trigger the grid gate
    blob = np.zeros((16, 16, 4), dtype=np.uint8)
    dist = np.sqrt((yy - 7.5) ** 2 + (xx - 7.5) ** 2)
    mask = dist < 5.5
    val = np.clip(220 - dist * 20, 80, 220).astype(np.uint8)
    blob[mask, 0] = val[mask]
    blob[mask, 1] = (val[mask] * 0.5).astype(np.uint8)
    blob[mask, 2] = (val[mask] * 0.3).astype(np.uint8)
    blob[mask, 3] = 255

    blob_hit, blob_meta = gg.should_preserve_nearest_grid(blob, pt.nn2(blob))
    assert not blob_hit, f"organic blob should not trigger grid gate: {blob_meta}"
    print("PASS test_grid_gate_catches_checkerboard_and_skips_organic:", meta)


def test_decoupled_grid_gate_series_voting() -> None:
    """Ensure grid_gate clusters independently from strict series_template threshold."""
    base = np.zeros((16, 16, 4), dtype=np.uint8)
    base[1:15, 1:15] = (40, 140, 45, 255)
    yy, xx = np.indices((16, 16))
    grid = ((yy % 2 == 0) ^ (xx % 2 == 0)) & (yy >= 2) & (yy < 14) & (xx >= 2) & (xx < 14)
    base[grid] = (80, 210, 90, 255)
    base[7:9, 2:14] = (20, 80, 25, 255)
    base[2:14, 7:9] = (20, 80, 25, 255)

    lr_map = {}
    hr_map = {}
    rng = np.random.default_rng(11)
    for i in range(6):
        f = base.copy()
        # Small moving 1px indicator blip (keeps LR corr high for grid voting)
        f[3 + i, 3] = (200, 255, 200, 255)
        lr_map[f"radar_{i}.png"] = f
        shred = pt.nn2(f).copy()
        if i == 0:
            noise = rng.integers(-45, 45, size=(32, 32, 1))
            shred[:, :, :3] = np.clip(shred[:, :, :3].astype(np.int32) + noise, 0, 255).astype(np.uint8)
        hr_map[f"radar_{i}.png"] = shred

    out_map, hits = gg.apply_series_grid_gate(lr_map, hr_map)
    assert len(hits) == 6, f"expected all 6 radar frames preserved via decoupled vote, got {len(hits)}"
    assert all(np.array_equal(out_map[k], pt.nn2(lr_map[k])) for k in lr_map)
    print("PASS test_decoupled_grid_gate_series_voting: preserved 6/6 frames")


if __name__ == "__main__":
    test_unknown_series_recolor_locks_silhouette()
    test_grid_gate_catches_checkerboard_and_skips_organic()
    test_decoupled_grid_gate_series_voting()
    print("ALL P7.1 TESTS PASSED!")
