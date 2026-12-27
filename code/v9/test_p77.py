"""Local unit tests for P7.7 feature extraction and smart selector (numpy only, no torch)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import p77_features as pf
import p77_selector as ps


def _make_checker(c1=(20, 20, 20, 255), c2=(220, 220, 220, 255)) -> np.ndarray:
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(16):
        for x in range(16):
            arr[y, x] = c1 if (x + y) % 2 == 0 else c2
    return arr


def _make_smooth_disc() -> np.ndarray:
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(16):
        for x in range(16):
            r = np.hypot(x - 7.5, y - 7.5)
            if r <= 6.5:
                v = int(np.clip(220 - r * 20, 40, 240))
                arr[y, x] = (v, v - 10, v // 2, 255)
    return arr


def test_feature_extractor_properties():
    chk = _make_checker()
    dsc = _make_smooth_disc()
    fc = pf.extract_sprite_features_16(chk)
    fd = pf.extract_sprite_features_16(dsc)
    assert set(fc.keys()) == set(pf.FEATURE_NAMES)
    assert fc["checker_1px"] > 0.7
    assert fd["checker_1px"] < 0.05
    assert fc["unique_colors_norm"] < fd["unique_colors_norm"]
    assert all(np.isfinite(v) for v in fc.values())
    assert all(np.isfinite(v) for v in fd.values())

    # Batch dataset features include series context
    lr_map = {"a": chk, "b": _make_checker((30, 30, 30, 255), (200, 200, 200, 255)), "c": dsc}
    keys, X, _ = pf.extract_dataset_features(lr_map)
    assert keys == ["a", "b", "c"]
    assert X.shape == (3, len(pf.FEATURE_NAMES))
    assert np.all(np.isfinite(X))


def test_selector_models_and_family_kfold():
    rng = np.random.default_rng(7)
    n = 120
    X = rng.normal(size=(n, 8)).astype(np.float32)
    fams = [f"fam_{i // 10}" for i in range(n)]
    delta = (2.5 * X[:, 0] - 1.0 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)

    splits = ps.family_kfold_indices(fams, n_folds=4)
    for tr, va in splits:
        assert not (set(fams[i] for i in tr) & set(fams[i] for i in va))

    ridge = ps.RidgeSelector(alpha=1.0).fit(X, delta)
    pr = ridge.predict(X)
    assert np.corrcoef(pr, delta)[0, 1] > 0.95
    assert np.allclose(ps.RidgeSelector.from_dict(ridge.to_dict()).predict(X), pr)

    sb = ps.StumpBoostSelector(n_estimators=50, lr=0.2).fit(X, delta)
    pb = sb.predict(X)
    assert np.corrcoef(pb, delta)[0, 1] > 0.90
    assert np.allclose(ps.StumpBoostSelector.from_dict(sb.to_dict()).predict(X), pb)

    lg = ps.LogisticGridSelector(l2=1.0).fit(X, (delta > 0).astype(np.float32))
    pl = lg.predict_proba(X)
    assert ((pl > 0.5) == (delta > 0)).mean() > 0.90
    assert np.allclose(ps.LogisticGridSelector.from_dict(lg.to_dict()).predict_proba(X), pl)

    # Margin fallback reduces NN selections
    c0 = ps.apply_selector_with_margin(pr, margin=0.0)
    c1 = ps.apply_selector_with_margin(pr, margin=1.0)
    assert c1.sum() <= c0.sum()


if __name__ == "__main__":
    test_feature_extractor_properties()
    test_selector_models_and_family_kfold()
    print("ALL P7.7 UNIT TESTS PASSED")
