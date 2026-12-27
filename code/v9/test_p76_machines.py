"""Unit tests for P7.6 GT machine layer separation & exact-pixel chassis dedup."""

import pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
import p76_gt_machine_layers as gm


def test_machine_layers_dedup_and_alpha_lock():
    chassis = np.full((16, 16, 4), (160, 165, 175, 255), dtype=np.uint8)
    overlay = np.zeros((16, 16, 4), dtype=np.uint8)
    overlay[4:12, 4:12] = (30, 35, 45, 255)
    glow = np.zeros((16, 16, 4), dtype=np.uint8)
    glow[6:10, 6:10] = (255, 180, 40, 255)

    lr_map = {
        "assets/gregtech/textures/blocks/machine_hv_top.png": chassis,
        "assets/gregtech/textures/blocks/machine_hv_side.png": chassis,
        "assets/gregtech/textures/blocks/machine_hv_bottom.png": chassis,
        "assets/gregtech/textures/blocks/basicmachines/compressor/OVERLAY_FRONT_ACTIVE.png": overlay,
        "assets/gregtech/textures/blocks/basicmachines/compressor/OVERLAY_FRONT_ACTIVE_GLOW.png": glow,
        "assets/gregtech/textures/blocks/machine_coil_cupronickel_foreground.png": overlay,
    }
    calls = []
    def render_fn(arr, path, layer):
        calls.append((path, layer))
        out = arr.repeat(2, axis=0).repeat(2, axis=1).copy()
        # Simulate accidental alpha corruption on overlay/glow — must be blocked!
        if layer in ("overlay", "glow"):
            out[0, 0, 3] = 255
        return out

    res = gm.process_machine_textures(lr_map, render_fn)
    assert len(res.outputs) == 6, "all original resource paths must be preserved"
    # 3 HV chassis faces -> ONLY 1 render call (2 reused!)
    assert res.rendered_count == 4 and res.reused_count == 2, (res.rendered_count, res.reused_count)
    # Verify corrupted alpha on overlay/glow was locked back to exact NN alpha
    assert res.outputs["assets/gregtech/textures/blocks/basicmachines/compressor/OVERLAY_FRONT_ACTIVE.png"][0, 0, 3] == 0
    assert res.outputs["assets/gregtech/textures/blocks/basicmachines/compressor/OVERLAY_FRONT_ACTIVE_GLOW.png"][0, 0, 3] == 0
    assert res.layer_counts["chassis"] == 3
    assert res.layer_counts["overlay"] == 1
    assert res.layer_counts["glow"] == 1
    assert res.layer_counts["coil"] == 1
    print("PASS test_machine_layers_dedup_and_alpha_lock:", res.layer_counts, "reused=", res.reused_count)


if __name__ == "__main__":
    test_machine_layers_dedup_and_alpha_lock()
