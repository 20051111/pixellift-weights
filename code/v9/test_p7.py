"""Unit tests for P7 clean data isolation, layered template system, and multi-metrics."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))

import p7_clean_data as cd
import p7_metrics as pm
import p7_template as pt


def _make_ingot_pair(band_colors_5: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 16x16 LR / 32x32 HR oblique bar with 5 variable band color roles."""
    hr = np.zeros((32, 32, 4), dtype=np.uint8)
    # Fixed silhouette + metallic body
    hr[8:24, 4:28] = (140, 145, 150, 255)
    hr[8:9, 4:28] = (40, 42, 45, 255)
    hr[23:24, 4:28] = (40, 42, 45, 255)
    hr[8:24, 4:5] = (40, 42, 45, 255)
    hr[8:24, 27:28] = (40, 42, 45, 255)
    # Fixed highlight rivets (symmetric)
    for rx in (8, 15, 22):
        hr[10:12, rx : rx + 2] = (230, 230, 235, 255)
    # 5 variable color-role stripes inside the middle band (aligned to 2x2 LR blocks)
    for i, rgb in enumerate(band_colors_5):
        y0 = 12 + i * 2
        hr[y0 : y0 + 2, 10:22] = (*rgb, 255)
    # Downsample exact 2x2 -> 16x16 LR using top-left sample for clean role visibility
    lr = hr[::2, ::2].copy()
    # Keep fixed border represented
    lr[4, 2:14] = (40, 42, 45, 255)
    lr[11, 2:14] = (40, 42, 45, 255)
    return lr, hr


def test_clean_manifests_and_isolation() -> None:
    ms = cd.load_clean_manifests(verify_decisions=False)
    assert len(ms["train"]) == 9203, len(ms["train"])
    assert len(ms["validation"]) == 1152, len(ms["validation"])

    tr_routes = cd.split_by_route(ms["train"])
    va_routes = cd.split_by_route(ms["validation"])
    assert set(tr_routes) == set(cd.ROUTES)
    assert sum(len(v) for v in tr_routes.values()) <= len(ms["train"])
    assert sum(len(v) for v in va_routes.values()) <= len(ms["validation"])

    # Synthetic leak test on filter_allowlisted_extra
    fake_train = [
        {"group": "A", "path": "assets/minecraft/textures/item/ok.png", "lock": "L1", "l3": "F1", "lr": "a", "hr": "b"},
        {"group": "B", "path": "assets/gregtech/textures/items/materialicons/a/ingot.png", "lock": "L2", "l3": "F2", "lr": "c", "hr": "d"},
    ]
    fake_val = [
        {"group": "A", "path": "assets/minecraft/textures/item/val.png", "lock": "LV", "l3": "FV", "lr": "vx", "hr": "vy"},
    ]
    fake_decisions = {
        ("A", "assets/minecraft/textures/item/ok.png"): {"split": "train"},
        ("B", "assets/gregtech/textures/items/materialicons/a/ingot.png"): {"split": "train"},
        ("A", "assets/minecraft/textures/item/leaked_test.png"): {"split": "test"},
        ("B", "assets/mod/textures/items/holdout.png"): {"split": "p0_holdout"},
        ("A", "assets/minecraft/textures/item/val_overlap.png"): {"split": "train"},
    }
    candidates = [
        fake_train[0],
        fake_train[1],  # wrong route (gt5-item vs new-item)
        {"group": "A", "path": "assets/minecraft/textures/item/leaked_test.png", "lock": "LX", "l3": "FX", "lr": "1", "hr": "2"},
        {"group": "B", "path": "assets/mod/textures/items/holdout.png", "lock": "LY", "l3": "FY", "lr": "3", "hr": "4"},
        {"group": "A", "path": "assets/minecraft/textures/item/val_overlap.png", "lock": "LV", "l3": "FZ", "lr": "5", "hr": "6"},
    ]
    kept, rejected = cd.filter_allowlisted_extra(candidates, "new-item", fake_train, fake_val, fake_decisions)
    assert len(kept) == 1 and kept[0]["path"].endswith("/ok.png"), (kept, rejected)
    assert rejected.get("split_test") == 1
    assert rejected.get("split_p0_holdout") == 1
    assert rejected.get("route_gt5-item") == 1
    assert rejected.get("not_in_p2_train") == 1
    print("PASS test_clean_manifests_and_isolation:", {k: len(v) for k, v in tr_routes.items()})


def test_audit_membership_if_present() -> None:
    mpath = pathlib.Path(r"C:\Users\Danil\antigravity_unused")
    cand = pathlib.Path(
        r"C:\Users\Danil\.gemini\antigravity\brain\be98563d-f1b1-43b3-bf2c-6bd4445b6e4c\scratch\gh_review\membership.csv"
    )
    if not cand.is_file():
        print("SKIP test_audit_membership_if_present (no cached membership.csv)")
        return
    res = cd.audit_membership_csv(cand)
    assert res["extra_total"] == 568, res
    assert res["extra_by_p2"]["test"] == 7, res
    assert res["extra_by_p2"]["p0_holdout"] == 459, res
    assert res["extra_by_route"]["gt5-item"] == 525, res
    assert res["ingot118_in_train_pool"] == 40, res
    print("PASS test_audit_membership_if_present:", res)


def test_layered_template_and_fallback() -> None:
    palettes = [
        [(200, 40, 40), (170, 35, 35), (140, 30, 30), (110, 25, 25), (80, 20, 20)],
        [(40, 200, 40), (35, 170, 35), (30, 140, 30), (25, 110, 25), (20, 80, 20)],
        [(40, 40, 200), (35, 35, 170), (30, 30, 140), (25, 25, 110), (20, 20, 80)],
        [(200, 200, 40), (170, 170, 35), (140, 140, 30), (110, 110, 25), (80, 80, 20)],
        [(200, 40, 200), (170, 35, 170), (140, 30, 140), (110, 25, 110), (80, 20, 80)],
        [(40, 200, 200), (35, 170, 170), (30, 140, 140), (25, 110, 110), (20, 80, 80)],
    ]
    pairs = [_make_ingot_pair(p) for p in palettes]
    lr_dict = {f"unknown_series_{i}.png": pairs[i][0] for i in range(6)}
    # Add an unrelated shape that must NOT join the series
    other = np.zeros((16, 16, 4), dtype=np.uint8)
    other[2:6, 2:6] = (255, 128, 0, 255)
    lr_dict["other.png"] = other

    series = pt.discover_series(lr_dict)
    assert len(series) == 1 and series[0]["size"] == 6 and series[0]["mode"] == "exact_palette", series

    # Fit template on ONLY the first 5 members; test generalization on UNSEEN 6th member!
    tpl = pt.LayeredTemplate.fit_from_series([p[0] for p in pairs[:5]], [p[1] for p in pairs[:5]])
    assert tpl.num_roles == 5, f"expected 5 variable color roles, got {tpl.num_roles}"

    unseen_lr, unseen_hr = pairs[5]
    pred, mode, conf = tpl.apply(unseen_lr)
    assert mode == "template_layered" and conf > 0.99
    assert np.array_equal(pred, unseen_hr), "exact transfer failed on unseen 6th material"

    # Multi-series consistency check
    preds = [tpl.apply(p[0])[0] for p in pairs]
    refs = [p[1] for p in pairs]
    sc = pm.series_consistency_metrics(preds, refs)
    assert sc["alpha_shapes"] == 1
    assert sc["alpha_mismatches"] == 0
    assert sc["varying_outside_band"] == 0

    # Fallback test 1: mismatched alpha
    fb_called = []
    def fb(x):
        fb_called.append(1)
        return pt.nn2(x)

    out_fb, mode_fb, _ = tpl.apply(other, fallback_fn=fb)
    assert mode_fb == "fallback:alpha_mismatch" and len(fb_called) == 1 and out_fb.shape == (32, 32, 4)

    # Fallback test 2: fixed-region drift
    drifted = unseen_lr.copy()
    drifted[4:6, 2:14, :3] = 250
    _, mode_drift, _ = tpl.apply(drifted, fallback_fn=fb)
    assert mode_drift == "fallback:fixed_region_drift" and len(fb_called) == 2

    # Cross-form luminance transfer
    mats = {
        "m1": {"ingot": pairs[0][0], "plate": np.clip(pairs[0][0].astype(np.float32) * 1.1, 0, 255).astype(np.uint8)},
        "m2": {"ingot": pairs[1][0], "plate": np.clip(pairs[1][0].astype(np.float32) * 1.1, 0, 255).astype(np.uint8)},
    }
    cmap = pt.fit_cross_form_palette_map(mats, "ingot", "plate")
    assert cmap["n"] == 2 and all(0.95 < r < 1.25 for r in cmap["lum_ratios"]), cmap
    print("PASS test_layered_template_and_fallback:", sc, "roles=", tpl.num_roles)


def test_metrics_and_premul_fix() -> None:
    lr, hr = _make_ingot_pair([(200, 40, 40), (170, 35, 35), (140, 30, 30), (110, 25, 25), (80, 20, 20)])
    ev_perfect = pm.evaluate_pair(hr, lr, hr)
    assert ev_perfect["mae"] == 0.0 and ev_perfect["extra_colors"] == 0 and ev_perfect["alpha_iou"] == 1.0

    # Verify premultiplied adaptive blend fix avoids double-attenuation on a=0.5 pixel
    hard = np.full((4, 4, 4), 0.5, dtype=np.float32)  # RGB=1.0, A=0.5 -> premul RGB=0.5
    soft = np.full((4, 4, 4), 0.5, dtype=np.float32)
    w = np.full((4, 4), 0.35, dtype=np.float32)
    fixed = pm.adaptive_blend_premul_fixed(hard, soft, w)
    # Buggy P6.3 formula: (1-w)*0.5 + w*(0.5*0.5) = 0.4125 (darkened!)
    buggy_val = (1.0 - 0.35) * 0.5 + 0.35 * (0.5 * 0.5)
    assert abs(float(fixed[0, 0, 0]) - 0.5) < 1e-6
    assert abs(buggy_val - 0.5) > 0.08
    print("PASS test_metrics_and_premul_fix: fixed=", float(fixed[0, 0, 0]), "buggy=", round(buggy_val, 4))


if __name__ == "__main__":
    test_clean_manifests_and_isolation()
    test_audit_membership_if_present()
    test_layered_template_and_fallback()
    test_metrics_and_premul_fix()
    print("ALL P7 TESTS PASSED!")
