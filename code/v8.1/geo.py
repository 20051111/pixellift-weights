import numpy as np

def geometry(n, seed, transparent=False):
    # Render paired pixel art at 16x16 and 32x32 with identical scene parameters.
    rng = np.random.default_rng(seed)
    def rand(a, b):
        return rng.uniform(a, b, (n, 1, 1)).astype('f')
    def choose(a, b):
        return rng.integers(a, b, (n, 1, 1))
    kind = choose(0, 14)
    x0, y0 = rand(6, 10), rand(6, 10)
    a = rand(-np.pi, np.pi)
    c, s = np.cos(a), np.sin(a)
    width = rand(.96, 1.85)
    radius = rand(3.6, 6.7)
    pitch = rand(2.55, 4.5)
    edge = choose(1, 5)
    phase = rand(0, 6.28)
    palette = rng.integers(12, 241, (n, 4, 4), dtype=np.uint8)
    palette[:, :, 3] = 255
    palette[:, 2, :3] = np.clip(palette[:, 1, :3].astype(int) + 35, 0, 255)
    palette[:, 3, :3] = np.clip(palette[:, 0, :3].astype(int) - 28, 0, 255)
    if transparent:
        palette[::2, 0] = 0
        palette[::2, 3] = 0
    idx = np.arange(n)[:, None, None]
    def render(res):
        y, x = (np.indices((res, res), dtype='f') + .5) * (16 / res)
        u, v = x - x0, y - y0
        dist = np.hypot(u, v)
        t = u * c + v * s
        h = v * c - u * s
        border = np.minimum(np.minimum(x, 16 - x), np.minimum(y, 16 - y))
        frame = (border >= edge) & (border < edge + 1)
        slat = (y + edge) % 4
        wood = (np.sin(phase + x * 0.55 + y) + np.cos(phase + y * 2.4)) > 1.45
        curl = (dist - np.arctan2(v, u) * pitch / (2 * np.pi) + phase) % pitch
        ring = (dist + .18 * np.cos(u * 1.5) + phase) % pitch
        theta = np.arctan2(v, u)
        gear = (dist < (radius + .6 * np.sign(np.sin(theta * 9 + phase)))) & (dist > radius * .38)
        cable = np.minimum(np.abs(v - np.sin(u * .65 + phase) * 2.35), np.abs(u - np.cos(v * .65 + phase) * 2.35))
        bolts = (np.hypot(np.abs(x - 8) - 5.5, np.abs(y - 8) - 5.5) < .9)
        vent = (np.abs(t) < radius) & (np.abs(h) < radius * .78)
        trace = np.minimum(np.abs(v - np.clip(u, -3, 3)), np.abs(v - 3 + np.clip(u, -3, 3)))
        ids = np.select([kind == j for j in range(13)], [
            np.where(np.abs(h) < width * .5, 1, 0),
            np.where(frame, 1, np.where(border < edge, 3, 0)),
            np.where(slat < 1, 1, np.where(wood, 3, 0)),
            np.where(ring < .98, 1, np.where(ring < 1.5, 2, 0)),
            np.where((curl < width) & (dist < 7.5), 1, 0),
            np.where(np.abs(dist - radius) < .55, 1, np.where(dist < radius, 3, 0)),
            np.where((np.abs(t) < radius) & (np.abs(h) < width), 1, np.where((np.abs(t) < width) & (np.abs(h) < radius), 2, 0)),
            np.where(gear, np.where(t < 0, 1, 2), 0),
            np.where(cable < .55, 2, np.where(cable < 1.4, 1, 0)),
            np.where(bolts, 2, np.where(frame, 1, np.where(border < edge, 3, 0))),
            np.where(vent, np.where((h + phase) % pitch < 1, 2, 1), 0),
            np.where(trace < .61, 1, np.where(dist < 1.6, 2, 0)),
            np.where(np.abs(np.maximum(np.abs(t), np.abs(h)) - radius) < .59, 1, np.where(np.abs(h) < .58, 2, 0)),
        ], default=np.where(np.abs(t) + np.abs(h) < radius, np.where(h < -radius * .4, 2, 1), 0))
        return palette[idx, ids]
    return render(16), render(32)
