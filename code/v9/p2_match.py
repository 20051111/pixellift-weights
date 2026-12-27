"""Find recurring spatial layouts. Split locks are transitive, template membership requires every pair."""

import csv, gzip, io, sys, json
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
from p1_sources import REF, digest, write
from p2_features import features, screen
from p2_roles import role, sibling


def records():
    return list(
        csv.DictReader(
            io.StringIO(gzip.decompress((REF / "manifest.csv.gz").read_bytes()).decode())
        )
    )


class Components:
    def __init__(self, n):
        self.parent = list(range(n))

    def get(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def merge(self, i, j):
        a, b = self.get(i), self.get(j)
        self.parent[max(a, b)] = min(a, b)


def buckets(seq):
    d = defaultdict(list)
    for i, key in enumerate(seq):
        d[key].append(i)
    return d


def level_groups(n, edge):
    # Merge only if every cross-pair clears this level, highest minimum score first.
    c = Components(n)
    members = [{i} for i in range(n)]
    adj = defaultdict(dict)
    result = []
    for level in (1, 2, 3):
        pairs = [(i, j) for (i, j), (k, s) in edge.items() if k == level]
        for i, j in pairs:
            adj[i][j] = adj[j][i] = level
        for i, j in sorted(pairs, key=lambda p: (-edge[p][1], p)):
            a, b = sorted((c.get(i), c.get(j)))
            if a == b:
                continue
            if all(members[b].issubset(adj[t].keys()) for t in members[a]):
                c.merge(a, b)
                members[a].update(members[b])
                members[b].clear()
        result.append([c.get(i) for i in range(n)])
    return result


def sims(u, mask, i, j):
    dot = np.einsum("ij,ij->i", u[i], u[j])
    overlap = np.einsum("ij,ij->i", mask[i], mask[j])
    total = mask[i].sum(1) + mask[j].sum(1) - overlap
    return np.round(dot, 4), np.round(overlap / total.clip(1), 4)


def match(dest):
    rows = [r for r in records() if r["family"]]
    d = np.load(dest / "pixels.npz")
    x, y, t = d["low"], d["high"], d["test"]
    if len(x) != len(rows):
        raise ValueError("cache")
    N = len(x)
    lock = Components(N)
    low, mask = features(x)
    high, hmask = features(y)
    middle = features(x[:, 2:-2, 2:-2])[0]
    center = features(y[:, 4:-4, 4:-4])[0]
    keys = [(r["category"], r["family"], r["hr_partition"]) for r in rows]
    edge = {}
    for g in buckets(keys).values():
        for i, j in combinations(g, 2):
            edge[i, j] = (1, 1.0)
    # Holdout comparison uses only LR, never a P0 output.
    lt, mt = features(t)
    sim = np.round(lt @ low.T, 4)
    inter = mt @ mask.T
    iou = inter / (mt.sum(1)[:, None] + mask.sum(1)[None, :] - inter).clip(1)
    hit = ((sim >= 0.77) & (iou >= 0.86)) | ((sim >= 0.70) & (iou == 1) & (mask.sum(1) < 256))
    dense = (mask.sum(1) >= 240) & np.array([r["category"] == "block" for r in rows])
    center0 = features(t[:, 2:-2, 2:-2])[0]
    hit[:, dense] &= np.round(center0 @ middle[dense].T, 4) >= 0.55
    p0 = set(map(int, np.where(hit.any(0))[0]))
    for cat, idx in buckets(r["category"] for r in rows).items():
        ids = np.array(idx)
        mat = low[ids]
        # Full within-category comparison in bounded batches. Never use a filled square as evidence.
        for start in range(0, len(ids), 256):
            g = mat[start : start + 256] @ mat.T
            p, q = np.where(g >= 0.6999)
            i, j = ids[p + start], ids[q]
            valid = i < j
            i, j = i[valid], j[valid]
            for pos in range(0, len(i), 2048):
                a, b = i[pos : pos + 2048], j[pos : pos + 2048]
                l, u = sims(low, mask, a, b)
                h, v = sims(high, hmask, a, b)
                cut = (mask[a].sum(1) < 256) & (cat == "item")
                tight = (
                    (u == 1)
                    & (v == 1)
                    & (((l >= 0.85) & (h >= 0.84)) | (cut & (l >= 0.70) & (h >= 0.68)))
                )
                near = (u >= 0.86) & (v >= 0.86) & (l >= 0.77) & (h >= 0.70)
                mid = np.round(np.einsum("ij,ij->i", middle[a], middle[b]), 4)
                cm = np.round(np.einsum("ij,ij->i", center[a], center[b]), 4)
                check = dense[a] | dense[b]
                tight &= (~check) | ((mid >= 0.70) & (cm >= 0.66))
                near &= (~check) | ((mid >= 0.55) & (cm >= 0.45))
                for k in np.flatnonzero(tight | near):
                    pair = (int(a[k]), int(b[k]))
                    edge.setdefault(
                        pair, (2 if tight[k] else 3, float(min(l[k], h[k], u[k], v[k])))
                    )
                for k in np.flatnonzero((l >= 0.93) & (u >= 0.96) & ((~check) | (mid >= 0.75))):
                    lock.merge(int(a[k]), int(b[k]))
        print(cat, len(idx), len(edge), flush=True)
    for a, b in edge:
        lock.merge(a, b)
    for col in ("family", "hr_partition"):
        for indices in buckets(r[col] for r in rows).values():
            for i in indices[1:]:
                lock.merge(indices[0], i)
    for seq in [x, y]:
        for indices in buckets(digest(im.tobytes()) for im in seq).values():
            for i in indices[1:]:
                lock.merge(indices[0], i)
    for indices in buckets(sibling(r["path"]) for r in rows).values():
        for i in indices[1:]:
            lock.merge(indices[0], i)
    roles = [role(r) for r in rows]
    # Keep the wider leakage locks even if a template match is rejected.
    edge = {(i, j): e for (i, j), e in edge.items() if roles[i] == roles[j]}
    lv = level_groups(N, edge)
    print("largest locks", Counter(lock.get(i) for i in range(N)).most_common(6), flush=True)
    metrics = screen(x, y)
    with (dest / "features.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("i low high lock l1 l2 l3 near_p0 overlap color corr contrast".split())
        for i in range(N):
            w.writerow(
                [
                    i,
                    digest(x[i].tobytes()),
                    digest(y[i].tobytes()),
                    lock.get(i),
                    *[z[i] for z in lv],
                    int(i in p0),
                    *metrics[i],
                ]
            )
    write(dest / "edges.json", [[i, j, k] for (i, j), (k, s) in sorted(edge.items())])


if __name__ == "__main__":
    match(Path(sys.argv[1]))
