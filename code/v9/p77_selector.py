"""P7.7 lightweight smart method selector (pure-numpy + family-grouped CV).

First round target:
- Choose between `nearest_2x` (NN / regular-grid preserve) and `neural` (P7.2 / V8.1)
  by predicting the expected MAE gain: `delta = mae(neural) - mae(nn)`
  (positive `delta` => NN is better than neural!).
- Trained STRICTLY on training-set family-grouped OOF predictions (`delta_oof`),
  never on validation Faithful 32x32 targets, and zero hardcoded filenames.
- Safe confidence fallback: only switch to NN when predicted `delta_hat >= margin`
  (and for ensemble/bagged models, when agreement / conservative bound passes).

Supports three lightweight model families with zero external dependencies beyond numpy:
1. `ridge`: standardized L2-regularized linear regression (interpretable weights!)
2. `mlp`: compact 2-layer tanh residual MLP with L2 weight decay & bagging ensemble
3. `stump_boost`: gradient-boosted shallow decision stumps (captures crisp non-linear
   thresholds like `checker >= 0.22` + `unique_colors <= 8` + `series_grid_vote_frac`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

import numpy as np


def family_kfold_indices(families: Iterable[str], n_folds: int = 5, seed: int = 41093) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic family-grouped K-fold splits (zero family leakage across folds)."""
    fams = np.asarray(list(families))
    uniq = sorted(set(fams.tolist()))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    fold_of_fam: dict[str, int] = {}
    for rank, idx in enumerate(order):
        fold_of_fam[uniq[int(idx)]] = rank % n_folds
    sample_fold = np.array([fold_of_fam[f] for f in fams], dtype=np.int32)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        val = np.where(sample_fold == k)[0]
        tr = np.where(sample_fold != k)[0]
        splits.append((tr, val))
    return splits


class StandardScalerNP:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        self.mean = X.mean(axis=0).astype(np.float64)
        std = X.std(axis=0).astype(np.float64)
        self.std = np.where(std < 1e-6, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return ((X.astype(np.float64) - self.mean) / self.std).clip(-8.0, 8.0)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "StandardScalerNP":
        s = cls()
        s.mean = np.asarray(d["mean"], dtype=np.float64)
        s.std = np.asarray(d["std"], dtype=np.float64)
        return s


class RidgeSelector:
    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.scaler = StandardScalerNP()
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RidgeSelector":
        Xs = self.scaler.fit(X).transform(X)
        y64 = y.astype(np.float64)
        if sample_weight is None:
            sw = np.ones(len(y64), dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(sw.mean(), 1e-8)
        n, d = Xs.shape
        self.b = float(np.average(y64, weights=sw))
        yc = y64 - self.b
        Xw = Xs * sw[:, None]
        A = Xw.T @ Xs + self.alpha * np.eye(d, dtype=np.float64)
        rhs = Xw.T @ yc
        self.w = np.linalg.solve(A, rhs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        Xs = self.scaler.transform(X)
        return (Xs @ self.w + self.b).astype(np.float32)

    def to_dict(self) -> dict:
        return {"type": "ridge", "alpha": self.alpha, "scaler": self.scaler.to_dict(), "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "RidgeSelector":
        m = cls(alpha=d["alpha"])
        m.scaler = StandardScalerNP.from_dict(d["scaler"])
        m.w = np.asarray(d["w"], dtype=np.float64)
        m.b = float(d["b"])
        return m


class StumpBoostSelector:
    """Compact gradient-boosted regression stumps (zero sklearn dependency, fast & exact)."""

    def __init__(self, n_estimators: int = 80, lr: float = 0.12, n_thresholds: int = 15, l2_leaf: float = 2.0) -> None:
        self.n_estimators = int(n_estimators)
        self.lr = float(lr)
        self.n_thresholds = int(n_thresholds)
        self.l2_leaf = float(l2_leaf)
        self.init_val: float = 0.0
        self.stumps: list[tuple[int, float, float, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "StumpBoostSelector":
        Xf = X.astype(np.float64)
        yf = y.astype(np.float64)
        sw = np.ones(len(yf), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(sw.mean(), 1e-8)
        self.init_val = float(np.average(yf, weights=sw))
        pred = np.full_like(yf, self.init_val)
        self.stumps = []
        _, d = Xf.shape
        # Precompute candidate thresholds per feature via quantiles
        qs = np.linspace(0.05, 0.95, self.n_thresholds)
        cand = [np.unique(np.quantile(Xf[:, j], qs)) for j in range(d)]

        for _ in range(self.n_estimators):
            resid = yf - pred
            best_gain = -1.0
            best = (0, 0.0, 0.0, 0.0)
            wr = sw * resid
            for j in range(d):
                xj = Xf[:, j]
                for thr in cand[j]:
                    left = xj <= thr
                    wl = float(sw[left].sum())
                    wr_s = float(sw.sum()) - wl
                    if wl < 1.0 or wr_s < 1.0:
                        continue
                    gl = float(wr[left].sum())
                    gr = float(wr.sum()) - gl
                    gain = (gl * gl) / (wl + self.l2_leaf) + (gr * gr) / (wr_s + self.l2_leaf)
                    if gain > best_gain:
                        best_gain = gain
                        lv = gl / (wl + self.l2_leaf)
                        rv = gr / (wr_s + self.l2_leaf)
                        best = (j, float(thr), float(lv), float(rv))
            j, thr, lv, rv = best
            self.stumps.append(best)
            pred += self.lr * np.where(Xf[:, j] <= thr, lv, rv)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xf = X.astype(np.float64)
        pred = np.full(len(Xf), self.init_val, dtype=np.float64)
        for j, thr, lv, rv in self.stumps:
            pred += self.lr * np.where(Xf[:, j] <= thr, lv, rv)
        return pred.astype(np.float32)

    def feature_importance(self, n_features: int) -> np.ndarray:
        imp = np.zeros(n_features, dtype=np.float64)
        for j, _, lv, rv in self.stumps:
            imp[j] += abs(lv - rv)
        s = imp.sum()
        return (imp / s) if s > 0 else imp

    def to_dict(self) -> dict:
        return {
            "type": "stump_boost",
            "n_estimators": self.n_estimators,
            "lr": self.lr,
            "l2_leaf": self.l2_leaf,
            "init_val": self.init_val,
            "stumps": [list(s) for s in self.stumps],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StumpBoostSelector":
        m = cls(n_estimators=d["n_estimators"], lr=d["lr"], l2_leaf=d["l2_leaf"])
        m.init_val = float(d["init_val"])
        m.stumps = [(int(a), float(b), float(c), float(e)) for a, b, c, e in d["stumps"]]
        return m


class LogisticGridSelector:
    """L2-regularized logistic classifier predicting P(nn_mae < neural_mae)."""

    def __init__(self, l2: float = 2.0, lr: float = 0.25, steps: int = 400) -> None:
        self.l2 = float(l2)
        self.lr = float(lr)
        self.steps = int(steps)
        self.scaler = StandardScalerNP()
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y_binary: np.ndarray, sample_weight: np.ndarray | None = None) -> "LogisticGridSelector":
        Xs = self.scaler.fit(X).transform(X)
        yb = y_binary.astype(np.float64)
        sw = np.ones(len(yb), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(sw.sum(), 1e-8)
        _, d = Xs.shape
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        for _ in range(self.steps):
            z = np.clip(Xs @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            diff = sw * (p - yb)
            grad_w = Xs.T @ diff + (self.l2 / len(yb)) * w
            grad_b = float(diff.sum())
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.w = w
        self.b = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        Xs = self.scaler.transform(X)
        z = np.clip(Xs @ self.w + self.b, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    def to_dict(self) -> dict:
        return {"type": "logistic", "l2": self.l2, "scaler": self.scaler.to_dict(), "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticGridSelector":
        m = cls(l2=d["l2"])
        m.scaler = StandardScalerNP.from_dict(d["scaler"])
        m.w = np.asarray(d["w"], dtype=np.float64)
        m.b = float(d["b"])
        return m


@dataclass
class SelectorDecisionStats:
    total: int
    nn_selected: int
    neural_selected: int
    mae_neural: float
    mae_selected: float
    delta_mae: float
    wins: int
    losses: int
    ties: int
    worst_regressions: list[dict]


def evaluate_binary_selection(
    names: list[str],
    mae_neural: np.ndarray,
    mae_nn: np.ndarray,
    choose_nn: np.ndarray,
    top_k_worst: int = 10,
) -> SelectorDecisionStats:
    """Evaluate a binary NN vs neural routing decision against per-image MAE."""
    sel_mae = np.where(choose_nn, mae_nn, mae_neural)
    diff = sel_mae - mae_neural  # negative is improvement
    wins = int((diff < -1e-4).sum())
    losses = int((diff > 1e-4).sum())
    ties = int(len(diff) - wins - losses)
    worst_idx = np.argsort(diff)[::-1][:top_k_worst]
    worst = [
        {
            "path": names[int(i)],
            "mae_neural": round(float(mae_neural[i]), 4),
            "mae_nn": round(float(mae_nn[i]), 4),
            "regression": round(float(diff[i]), 4),
        }
        for i in worst_idx
        if diff[i] > 1e-4
    ]
    return SelectorDecisionStats(
        total=len(names),
        nn_selected=int(choose_nn.sum()),
        neural_selected=int((~choose_nn).sum()),
        mae_neural=round(float(mae_neural.mean()), 4),
        mae_selected=round(float(sel_mae.mean()), 4),
        delta_mae=round(float(sel_mae.mean() - mae_neural.mean()), 4),
        wins=wins,
        losses=losses,
        ties=ties,
        worst_regressions=worst,
    )


def apply_selector_with_margin(
    pred_delta: np.ndarray,
    margin: float = 0.0,
    max_uncertainty: float | None = None,
    pred_std: np.ndarray | None = None,
) -> np.ndarray:
    """Choose NN iff predicted (mae_neural - mae_nn) >= margin (and uncertainty <= cap)."""
    choose = pred_delta >= margin
    if max_uncertainty is not None and pred_std is not None:
        choose = choose & (pred_std <= max_uncertainty)
    return choose


def save_selector(model_dict: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model_dict, f, indent=2)


def load_selector(path: str):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    t = d["type"]
    if t == "ridge":
        return RidgeSelector.from_dict(d)
    if t == "stump_boost":
        return StumpBoostSelector.from_dict(d)
    if t == "logistic":
        return LogisticGridSelector.from_dict(d)
    raise ValueError(f"Unknown selector type: {t}")
