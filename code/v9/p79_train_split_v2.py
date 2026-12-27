"""P7.9 split_v2 clean GPU trainer (strict 4-route separation, same validation_v2 for apples-to-apples).

Trains on the verified P7.9 `train_v2.csv.gz` (all 472 flagged rows pixel-verified clean
against validation_v2/test_v2 on Colab) and evaluates on the exact P2 `validation_v2.csv.gz`
for direct comparison against frozen V8.1 and P7.2 baselines.

Requires CUDA GPU (refuses to silently fall back to CPU).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import pathlib
import sys
import time
from collections import Counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import export8
import net8
import p4_data
import p61_series as p61
import p6_train as p6
import p7_clean_data as cd
import p7_train_clean as ptc

SEED = 41093
ROUTES_V2_CFG = {
    "gt5-item": dict(steps=512, lr=2.5e-5, wrap=False, mirror=False, distill_w=0.12, pair_w=0.06, ema=0.992),
    "new-item": dict(steps=512, lr=2.5e-5, wrap=False, mirror=False, distill_w=0.12, pair_w=0.06, ema=0.992),
    "gt5-block": dict(steps=384, lr=2.0e-5, wrap=True, mirror=True, distill_w=0.12, pair_w=0.04, ema=0.992),
    "new-block": dict(steps=512, lr=2.0e-5, wrap=True, mirror=True, distill_w=0.12, pair_w=0.04, ema=0.992),
}


def _load_gz_csv(path: pathlib.Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _decode_png(raw: bytes, size: int) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "PNG" or im.size != (size, size) or getattr(im, "n_frames", 1) != 1:
                return None
            return np.array(im.convert("RGBA"))
    except Exception:
        return None


def prepare_v2_route_cache(src_dir: pathlib.Path, out_zip: pathlib.Path, split_dir: pathlib.Path) -> dict:
    """Build verified `pairs_v2.zip` storing PNG bytes keyed by SHA-256 + annotated manifests."""
    tr_rows = _load_gz_csv(split_dir / "train_v2.csv.gz")
    va_rows = _load_gz_csv(split_dir / "validation_v2.csv.gz")

    sources = {
        "A": ("26.4.jar", "Faithful.32x.-.26.4.zip"),
        "B": ("mods.zip", "GTNH-Faithful-x32.v2.2.1.zip"),
    }
    seen_sha: set[str] = set()
    kept_tr: list[dict] = []
    kept_va: list[dict] = []
    skipped = Counter()

    with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as out:
        for grp, (lo_name, hi_name) in sources.items():
            with ZipFile(src_dir / lo_name) as zlo, ZipFile(src_dir / hi_name) as zhi:
                lo_set = set(zlo.namelist())
                hi_set = set(zhi.namelist())
                for split_name, rows, dst in [("train", tr_rows, kept_tr), ("validation", va_rows, kept_va)]:
                    for r in rows:
                        if r["group"] != grp:
                            continue
                        p = r["path"]
                        rt = export8.route(p).replace("java-", "new-")
                        if export8.policy(p) != "model":
                            skipped[f"{split_name}_bypass"] += 1
                            continue
                        if not rt.endswith("-" + r["category"]):
                            skipped[f"{split_name}_cat_mismatch"] += 1
                            continue
                        if p not in lo_set or p not in hi_set:
                            skipped[f"{split_name}_missing_zip"] += 1
                            continue
                        raw_lo = zlo.read(p)
                        raw_hi = zhi.read(p)
                        if _decode_png(raw_lo, 16) is None or _decode_png(raw_hi, 32) is None:
                            skipped[f"{split_name}_bad_png"] += 1
                            continue
                        h_lo = _sha256_bytes(raw_lo)
                        h_hi = _sha256_bytes(raw_hi)
                        for h, raw in ((h_lo, raw_lo), (h_hi, raw_hi)):
                            if h not in seen_sha:
                                out.writestr(h, raw)
                                seen_sha.add(h)
                        rr = dict(r)
                        rr["route"] = rt
                        rr["lr"] = h_lo
                        rr["hr"] = h_hi
                        dst.append(rr)

        # Recompute l3 inverse-size weight cleanly on kept_tr
        sz = Counter(r["l3"] for r in kept_tr)
        for r in kept_tr:
            r["weight"] = f"{1.0 / sz[r['l3']]:.12g}"

        # Hard zero-leak assertions on exact decoded PNG SHA-256
        for field in ("l3", "lr", "hr", "path"):
            ov = {r[field] for r in kept_tr if r.get(field)} & {r[field] for r in kept_va if r.get(field)}
            if ov:
                raise ValueError(f"LEAK detected in pairs_v2 on {field}: {len(ov)}")

        out.writestr("_meta_train_v2.json", json.dumps(kept_tr))
        out.writestr("_meta_val_v2.json", json.dumps(kept_va))

    info = {
        "unique_pngs": len(seen_sha),
        "train_total": len(kept_tr),
        "val_total": len(kept_va),
        "train_by_route": dict(Counter(r["route"] for r in kept_tr)),
        "val_by_route": dict(Counter(r["route"] for r in kept_va)),
        "skipped": dict(skipped),
    }
    print("Prepared pairs_v2.zip:", json.dumps(info, indent=2), flush=True)
    return info


def _batches_v2(z: ZipFile, rows: list[dict], route: str):
    subset = [r for r in rows if r["route"] == route]

    def _tensor(field: str, size: int) -> torch.Tensor:
        arrs = [_decode_png(z.read(r[field]), size) for r in subset]
        t = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 255.0
        t[:, :3] *= t[:, 3:]
        return t

    x = _tensor("lr", 16)
    y = _tensor("hr", 32)
    for r, solid in zip(subset, (x[:, 3] == 1).all((1, 2)).tolist()):
        r["tile"] = solid and p4_data.tile(r["path"])
        r["tex_tile"] = p6.is_textured_tile(r, torch.empty(4, 16, 16))
    for r, xi in zip(subset, x):
        r["tex_tile"] = p6.is_textured_tile(r, xi)
    return subset, x, y


def train_route_v2(route: str, pairs_v2_zip: pathlib.Path, out_dir: pathlib.Path, steps_override: int | None = None) -> dict:
    assert torch.cuda.is_available(), "CUDA GPU required for P7.9 split_v2 training!"
    device = torch.device("cuda:0")
    cfg = dict(ROUTES_V2_CFG[route])
    if steps_override is not None:
        cfg["steps"] = steps_override

    with ZipFile(pairs_v2_zip) as z:
        tr_all = json.loads(z.read("_meta_train_v2.json").decode("utf-8"))
        va_all = json.loads(z.read("_meta_val_v2.json").decode("utf-8"))
        train = _batches_v2(z, tr_all, route)
        val = _batches_v2(z, va_all, route)

    # Zero-leak assertion within route
    for field in ("l3", "lr", "hr", "path"):
        ov = {r[field] for r in train[0] if r.get(field)} & {r[field] for r in val[0] if r.get(field)}
        if ov:
            raise ValueError(f"Route {route} leak on {field}: {len(ov)}")

    groups = p61.build_same_shape_pairs(train)
    n_rec = sum(1 for r in train[0] if r.get("source") != "p2_train")
    print(
        f"\n=== P7.9 SPLIT_V2 TRAIN: {route} | train={len(train[0])} (recovered={n_rec}) "
        f"val={len(val[0])} pair_groups={len(groups)} cfg={cfg} ===",
        flush=True,
    )

    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    teacher = net8.restore(p4_data.record(route), device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    net = net8.restore(p4_data.record(route), device)
    ema_net = net8.restore(p4_data.record(route), device).eval()

    ref, ref_each = ptc.evaluate_clean(teacher, val, route, False, 0.0, device)
    print(
        f"  base V8.1 ({route}): fam={ref['family_mae']:.4f} mae={ref['mae']:.4f} "
        f"edge={ref['edge']:.4f} seam={ref['seam']:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"], eta_min=cfg["lr"] * 0.08)

    best_fam, best_rec, best_entry, history = None, None, None, []
    t0 = time.monotonic()
    eval_every = max(64, cfg["steps"] // 8)
    for step in range(1, cfg["steps"] + 1):
        net.train()
        rows, x, y = p6.sample(train, step, cfg["mirror"], device)
        prior = F.interpolate(x, scale_factor=2, mode="nearest")
        permit = net8.permissions([r["path"] for r in rows], device)
        opt.zero_grad(set_to_none=True)
        pred, _ = p6.forward_wrap(net, x, rows, cfg["wrap"])
        loss_main = p6.p6_loss(pred, x, y, 0.0, step / cfg["steps"])
        with torch.no_grad():
            t_pred = teacher(x, prior)
        loss_dist = ptc.selective_distill_loss(pred, t_pred, x, y, prior, permit)
        pp = p61.sample_pairs(train, groups, step, device)
        loss_pair = p61.pair_consistency_loss(net, pp[0], pp[1]) if pp is not None else pred[0].new_zeros(())
        loss = loss_main + cfg["distill_w"] * loss_dist + cfg["pair_w"] * loss_pair
        if not torch.isfinite(loss) or loss < 0:
            raise ArithmeticError(f"invalid loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        ptc.ema_update(ema_net, net, cfg["ema"])

        if step % eval_every == 0 or step == cfg["steps"]:
            sc_s, each_s = ptc.evaluate_clean(ema_net, val, route, cfg["wrap"], 0.0, device)
            sc_b, _ = ptc.evaluate_clean(ema_net, val, route, cfg["wrap"], 0.35, device)
            entry = dict(
                step=step,
                elapsed=round(time.monotonic() - t0, 1),
                strict_fam=round(sc_s["family_mae"], 4),
                strict_mae=round(sc_s["mae"], 4),
                strict_edge=round(sc_s["edge"], 4),
                strict_det=round(sc_s["detail"], 4),
                strict_seam=round(sc_s["seam"], 4),
                strict_alpha=round(sc_s["alpha"], 4),
                strict_extra=round(sc_s["extra_colors"], 2),
                fixed_blend_mae=round(sc_b["mae"], 4),
                better=sum(a < b for a, b in zip(each_s, ref_each)),
                worse=sum(a > b for a, b in zip(each_s, ref_each)),
            )
            history.append(entry)
            print(
                f"  ema@{step:4d}: fam={entry['strict_fam']:.4f} mae={entry['strict_mae']:.4f} "
                f"edge={entry['strict_edge']:.4f} fblend={entry['fixed_blend_mae']:.4f} "
                f"+{entry['better']}/-{entry['worse']} ({entry['elapsed']}s)",
                flush=True,
            )
            if best_fam is None or sc_s["family_mae"] < best_fam:
                best_fam = sc_s["family_mae"]
                best_rec = ema_net.record()
                best_entry = entry

    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    run_dir = out_dir / route
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / f"{route}-p79v2.pt"
    torch.save(dict(route=route, cfg=cfg, score=best_entry, net=best_rec), ckpt_path)
    rep = dict(
        route=route,
        gpu=torch.cuda.get_device_name(0),
        peak_vram_mb=peak_mb,
        train=len(train[0]),
        train_recovered=n_rec,
        val=len(val[0]),
        cfg=cfg,
        baseline=ref,
        best=best_entry,
        history=history,
    )
    (run_dir / "metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, required=True)
    ap.add_argument("--pairs-v2", type=pathlib.Path, required=True)
    ap.add_argument("--split-dir", type=pathlib.Path, default=ROOT / "reports/v9/p79/split_v2")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--routes", type=str, default="gt5-item,new-item")
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    if not args.pairs_v2.exists():
        args.pairs_v2.parent.mkdir(parents=True, exist_ok=True)
        prepare_v2_route_cache(args.src, args.pairs_v2, args.split_dir)

    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)
    summary = {}
    for rt in [x.strip() for x in args.routes.split(",") if x.strip()]:
        summary[rt] = train_route_v2(rt, args.pairs_v2, args.out, args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
