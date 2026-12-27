"""Existing V8.1 weights, frozen CPU inference only. This is not the historical hybrid."""

import sys
from collections import defaultdict
import torch
from p1_sources import ROOT
from p3_reuse import canonical

sys.path[:0] = [str(ROOT / "code/v8.1-hybrid"), str(ROOT / "code/v7")]
import hybrid_export as h
import export8 as ex
import net8


class Frozen:
    def __init__(self):
        torch.set_num_threads(3)
        self.routes = {}
        self.calls = 0
        self.weights = {
            line.split()[-1].split("/")[-1].split(".")[0]: line.split()[0]
            for line in (ROOT / "weights/SHA256SUMS.txt")
            .read_text(encoding="utf-8-sig")
            .splitlines()
            if "weights/v8.1/" in line
        }
        self.engine = ex.Renderer(self.routes, torch.device("cpu"))

    def mode(self, name):
        key = ex.route(name)
        if key.startswith("java-"):
            key = key.replace("java-", "new-")
        return key, (key.endswith("-item") and not net8.protected.search(name))

    @torch.inference_mode()
    def __call__(self, inputs):
        groups = defaultdict(list)
        for n in inputs:
            groups[self.mode(n)].append(n)
        out = {}
        for (key, move), members in groups.items():
            if key not in self.routes:
                rec = h.load_from_src(ROOT / "weights/v8.1", key + ".pt", self.weights[key])
                self.routes[key] = (rec, "contour" if key.endswith("-item") else "locked")
            for start in range(0, len(members), 32):
                names = members[start : start + 32]
                x = [inputs[n] for n in names]
                imgs = self.engine.batch(key, x, names, move)
                self.calls += len(x)
                out.update((n, canonical(i)) for n, i in zip(names, imgs, strict=True))
        return out
