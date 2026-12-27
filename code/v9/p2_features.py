"""Measured features for 16x originals and 32x references."""

import numpy as np


def sums(x):
    return x.sum((1, 2))


def luma(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def features(x):
    alpha = x[:, :, :, 3].astype("f") / 255
    support = alpha > 0
    light = luma(x.astype("f"))
    mask = support.astype("f")
    mean = sums(light * mask) / sums(mask).clip(1)
    centered = (light - mean[:, None, None]) * mask
    norm = np.sqrt(sums(centered**2))
    return (centered / norm.clip(0.1)[:, None, None]).reshape(len(x), -1), mask.reshape(len(x), -1)


def scores(low, high):
    x = low.astype("f") / 255
    y = high.astype("f") / 255
    y[:, :, :, :3] *= y[:, :, :, 3:]
    y = y.reshape(-1, 16, 2, 16, 2, 4).mean((2, 4))
    y[:, :, :, :3] /= y[:, :, :, 3:].clip(0.00001)
    a = x[:, :, :, 3]
    b = y[:, :, :, 3]
    w = np.minimum(a, b)
    n = sums(w).clip(0.00001)
    iou = sums(w) / sums(np.maximum(a, b)).clip(0.00001)
    rgb = sums(abs(x[:, :, :, :3] - y[:, :, :, :3]).mean(3) * w) / n

    def center(z):
        v = luma(z)
        return (v - (sums(v * w) / n)[:, None, None]) * np.sqrt(w)

    p, q = center(x), center(y)
    power = sums(p * p) * sums(q * q)
    corr = sums(p * q) / np.sqrt(power.clip(1e-12))
    contrast = np.minimum(np.sqrt(sums(p * p) / n), np.sqrt(sums(q * q) / n))
    return np.round(np.stack([iou, rgb, corr, contrast], axis=1), 5)


def screen(x, y):
    return np.vstack([scores(x[i : i + 256], y[i : i + 256]) for i in range(0, len(x), 256)])
