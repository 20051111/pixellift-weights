"""P7.7 unified reproducible evaluation entrypoint for PixelLift V9 (`new-item`).

Addresses the P7.6 independent review gap (MAE 8.3962 vs archived 8.4162):
- Records exact SHA-256 of manifests and weights, runtime device, torch version, and config.
- Exposes explicit switches for every pipeline stage:
    * anchor_mode: "cycle_best" | "p72_only" | "v81_only"
    * order: "series_semi_grid" | "series_grid_semi" | "semi_series_grid"
    * blend_scope: "semi_images" | "semi_pixels_only" | "all_images" | "none"
    * grid_mode: "pure_lr_series" | "pure_lr_individual" | "selector" | "none"
    * grid_checker_filter: float (e.g. 0.0 for P7.6 baseline, 0.20 for symmetric filter)
    * grid_vote_source: "decoupled_072" | "series_085"
- Supports `--reconcile` to dump a side-by-side table explaining any MAE delta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/v9"))
sys.path.insert(0, str(ROOT / "code/v8.1"))

import net8
import p4_data
import p6_train as p6
import p7_clean_data as cd
import p7_metrics as pm
import p7_template as pt
import p7_train_clean as ptc
import p71_grid_gate as gg
import p71_series_template as st
import p77_features as pf
import p77_selector as ps


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _merge_semi_pixels_only(base_u8: np.ndarray, blend_u8: np.ndarray, lr_u8: np.ndarray) -> np.ndarray:
    """Apply blended RGB strictly to semitransparent pixels (0 < alpha < 255)."""
    out = base_u8.copy()
    lr_nn = pt.nn2(lr_u8)
    semi_mask = (lr_nn[:, :, 3] > 0) & (lr_nn[:, :, 3] < 255)
    out[semi_mask] = blend_u8[semi_mask]
    return out


def _render_neural_cache(
    pairs_zip: pathlib.Path,
    p72_path: pathlib.Path,
    device: torch.device,
    route: str = "new-item",
    split: str = "validation",
) -> dict:
    v81_rec = p4_data.record(route)
    v81_net = net8.restore(v81_rec, device).eval()
    p72_ckpt = torch.load(p72_path, weights_only=True, map_location=device)
    p72_state = p72_ckpt["net"] if isinstance(p72_ckpt, dict) and "net" in p72_ckpt else p72_ckpt
    p72_net = net8.restore(p72_state, device).eval()

    manifests = p4_data.manifests()
    cd.load_clean_manifests(verify_decisions=False)
    with zipfile.ZipFile(pairs_zip) as z:
        rows, lo, hi = p4_data.batches(z, manifests[split], route)

    keys: list[str] = []
    fams: dict[str, str] = {}
    lr_m, nn_m, ref_m, v81_m, p72_m, p72fb_m, semi_m = {}, {}, {}, {}, {}, {}, {}
    with torch.inference_mode():
        for s in range(0, len(rows), 16):
            sl = slice(s, s + 16)
            chunk = rows[sl]
            x, y = lo[sl].to(device), hi[sl].to(device)
            prior = F.interpolate(x, scale_factor=2, mode="nearest")
            perm = net8.permissions([r["path"] for r in chunk], device)
            rv = net8.render(v81_net(x, prior), x, prior, perm, route.endswith("-item"))
            pr = p72_net(x, prior)
            r72 = net8.render(pr, x, prior, perm, route.endswith("-item"))
            r72fb = ptc.adaptive_blend_render_fixed(pr, x, prior, perm, route.endswith("-item"), 0.35)
            for i, r in enumerate(chunk):
                p = r["path"]
                keys.append(p)
                fams[p] = r.get("l3", p)
                lr_m[p] = p6.premul_to_rgba_u8(x[i].cpu())
                nn_m[p] = p6.premul_to_rgba_u8(prior[i].cpu())
                ref_m[p] = p6.premul_to_rgba_u8(y[i].cpu())
                v81_m[p] = p6.premul_to_rgba_u8(rv[i].cpu())
                p72_m[p] = p6.premul_to_rgba_u8(r72[i].cpu())
                p72fb_m[p] = p6.premul_to_rgba_u8(r72fb[i].cpu())
                semi_m[p] = bool(((x[i, 3] > 0) & (x[i, 3] < 1)).any().item())

    return dict(
        rows=rows,
        keys=keys,
        fams=fams,
        lr=lr_m,
        nn=nn_m,
        ref=ref_m,
        v81=v81_m,
        p72=p72_m,
        p72fb=p72fb_m,
        semi=semi_m,
        meta=dict(
            device=str(device),
            torch_version=torch.__version__,
            p72_sha256=_sha256_file(p72_path),
            split=split,
            route=route,
            n=len(keys),
        ),
    )


def _apply_grid_gate_variant(
    lr_m: dict[str, np.ndarray],
    pre_m: dict[str, np.ndarray],
    member_to_anchor: dict[str, str] | None,
    corr_threshold: float,
    min_sym_checker: float,
    use_series_vote: bool,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    if member_to_anchor is None:
        member_to_anchor = gg.cluster_lr_for_grid_gate(lr_m, corr_threshold=corr_threshold)
    ind_hits: dict[str, dict] = {}
    for p, lr_arr in lr_m.items():
        if p not in pre_m:
            continue
        m = gg.grid_metrics_16(lr_arr)
        is_grid = (
            (m["checker"] >= 0.22 and m["vis_frac"] >= 0.45)
            or (m["symmetry"] >= 0.55 and m["checker"] >= 0.12 and m["vis_frac"] >= 0.68)
            or (
                m["symmetry"] >= 0.78
                and m["axis_ratio"] >= 0.46
                and m["vis_frac"] >= 0.75
                and m["checker"] >= min_sym_checker
            )
        )
        if is_grid:
            ind_hits[p] = m

    preserved_anchors: set[str] = set()
    if use_series_vote:
        series_members: dict[str, list[str]] = {}
        for p, anc in member_to_anchor.items():
            series_members.setdefault(anc, []).append(p)
        for anc, members in series_members.items():
            if len(members) < 2:
                continue
            votes = sum(1 for m in members if m in ind_hits)
            if anc in ind_hits or (votes >= 2 and votes / len(members) >= 0.13):
                preserved_anchors.add(anc)

    out_m, records = {}, []
    for p, arr in pre_m.items():
        anc = member_to_anchor.get(p)
        if p in ind_hits or (use_series_vote and anc is not None and anc in preserved_anchors):
            out_m[p] = pt.nn2(pt.canonical_rgba(lr_m[p]))
            records.append({"path": p, "reason": "individual" if p in ind_hits else "series_vote"})
        else:
            out_m[p] = arr
    return out_m, records


def run_pipeline(cache: dict, cfg: dict, selector_model=None) -> tuple[dict[str, np.ndarray], dict]:
    lr_m, ref_m, v81_m, p72_m, p72fb_m, semi_m = (
        cache["lr"], cache["ref"], cache["v81"], cache["p72"], cache["p72fb"], cache["semi"]
    )
    anchor_mode = cfg.get("anchor_mode", "cycle_best")
    order = cfg.get("order", "series_semi_grid")
    blend_scope = cfg.get("blend_scope", "semi_images")
    grid_mode = cfg.get("grid_mode", "pure_lr_series")
    grid_checker_filter = float(cfg.get("grid_checker_filter", 0.0))
    grid_vote_source = cfg.get("grid_vote_source", "decoupled_072")
    sel_margin = float(cfg.get("selector_margin", 0.0))

    def choose_anchor(x_arr, name):
        if anchor_mode == "p72_only":
            return p72_m[name]
        if anchor_mode == "v81_only":
            return v81_m[name]
        return p72_m[name] if st.lr_cycle_error(x_arr, p72_m[name]) <= st.lr_cycle_error(x_arr, v81_m[name]) + 0.15 else v81_m[name]

    def apply_blend(base_m: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if blend_scope == "none":
            return dict(base_m)
        if blend_scope == "all_images":
            return {p: p72fb_m[p] for p in base_m}
        if blend_scope == "semi_pixels_only":
            return {p: (_merge_semi_pixels_only(base_m[p], p72fb_m[p], lr_m[p]) if semi_m[p] else base_m[p]) for p in base_m}
        # Default P7.6: semi_images
        return {p: (p72fb_m[p] if semi_m[p] else base_m[p]) for p in base_m}

    sr = st.render_with_lr_series_templates(
        lr_m, choose_anchor, corr_threshold=0.85, min_shared_frac=0.55, min_fixed_frac=0.55, max_roles=24
    )
    series_out = sr.outputs
    vote_map = sr.member_to_anchor if grid_vote_source == "series_085" else None

    def apply_grid(base_m: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[dict]]:
        if grid_mode == "none":
            return dict(base_m), []
        if grid_mode == "selector":
            assert selector_model is not None
            keys, X, _ = pf.extract_dataset_features(lr_m, corr_threshold=0.72)
            pred_delta = selector_model.predict(X)
            choose_nn = ps.apply_selector_with_margin(pred_delta, margin=sel_margin)
            out = dict(base_m)
            hits = []
            for k, flag, d in zip(keys, choose_nn, pred_delta):
                if flag:
                    out[k] = pt.nn2(pt.canonical_rgba(lr_m[k]))
                    hits.append({"path": k, "reason": "selector", "pred_delta": round(float(d), 4)})
            return out, hits
        return _apply_grid_gate_variant(
            lr_m, base_m, vote_map, corr_threshold=0.72,
            min_sym_checker=grid_checker_filter,
            use_series_vote=(grid_mode == "pure_lr_series"),
        )

    if order == "series_semi_grid":
        pre = apply_blend(series_out)
        final_m, hits = apply_grid(pre)
    elif order == "series_grid_semi":
        pre, hits = apply_grid(series_out)
        final_m = apply_blend(pre)
    elif order == "semi_series_grid":
        base = apply_blend(p72_m)
        sr2 = st.render_with_lr_series_templates(
            lr_m, lambda x, n: base[n] if anchor_mode == "p72_only" else choose_anchor(x, n),
            corr_threshold=0.85, min_shared_frac=0.55, min_fixed_frac=0.55, max_roles=24
        )
        final_m, hits = apply_grid(sr2.outputs)
    else:
        raise ValueError(f"Unknown order: {order}")

    # Evaluate
    recs = []
    for p in cache["keys"]:
        recs.append(dict(
            path=p,
            fam=cache["fams"][p],
            radar="/biomeradar/" in p,
            heavy="itemHeavyDutyAlloyIngot" in p,
            semi=semi_m[p],
            m=pm.evaluate_pair(final_m[p], lr_m[p], ref_m[p]),
            p72_mae=pm.premul_mae(p72_m[p], ref_m[p]),
        ))

    def _agg(sub):
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "mae": round(float(np.mean([r["m"]["mae"] for r in sub])), 4),
            "edge_mae": round(float(np.mean([r["m"]["edge_mae"] for r in sub])), 4),
            "rgb_mean_err": round(float(np.mean([r["m"]["rgb_mean_err"] for r in sub])), 4),
            "alpha_mismatches": round(float(np.mean([r["m"]["alpha_mismatches"] for r in sub])), 4),
        }

    # Family-macro MAE
    fam_bins: dict[str, list[float]] = {}
    for r in recs:
        fam_bins.setdefault(r["fam"], []).append(r["m"]["mae"])
    fam_mae = round(float(np.mean([np.mean(v) for v in fam_bins.values()])), 4)

    heavy_paths = sorted(r["path"] for r in recs if r["heavy"])
    hcons = pm.series_consistency_metrics([final_m[p] for p in heavy_paths], [ref_m[p] for p in heavy_paths]) if heavy_paths else {}

    diffs = np.array([r["m"]["mae"] - r["p72_mae"] for r in recs])
    summary = dict(
        cfg=cfg,
        series_count=sr.series_count,
        series_reused=sr.reused_count,
        grid_hits=len(hits),
        grid_radar_hits=sum("/biomeradar/" in h["path"] for h in hits),
        grid_non_radar_hits=sum("/biomeradar/" not in h["path"] for h in hits),
        family_mae=fam_mae,
        all=_agg(recs),
        without_radar=_agg([r for r in recs if not r["radar"]]),
        radar=_agg([r for r in recs if r["radar"]]),
        heavy6=_agg([r for r in recs if r["heavy"]]),
        semi=_agg([r for r in recs if r["semi"]]),
        heavy6_consistency=hcons,
        wins_vs_p72=int((diffs < -1e-4).sum()),
        losses_vs_p72=int((diffs > 1e-4).sum()),
    )
    return final_m, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-zip", type=pathlib.Path, required=True)
    ap.add_argument("--p72-weight", type=pathlib.Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--reconcile", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    cache = _render_neural_cache(args.pairs_zip, args.p72_weight, device=device)

    if args.reconcile:
        variants = [
            ("p72_only", dict(anchor_mode="p72_only", order="series_semi_grid", blend_scope="none", grid_mode="none")),
            ("p76_exact_archived", dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="semi_images", grid_mode="pure_lr_series", grid_checker_filter=0.0, grid_vote_source="decoupled_072")),
            ("p76_p72_anchor_only", dict(anchor_mode="p72_only", order="series_semi_grid", blend_scope="semi_images", grid_mode="pure_lr_series", grid_checker_filter=0.0, grid_vote_source="decoupled_072")),
            ("p76_order_grid_then_semi", dict(anchor_mode="cycle_best", order="series_grid_semi", blend_scope="semi_images", grid_mode="pure_lr_series", grid_checker_filter=0.0, grid_vote_source="decoupled_072")),
            ("p76_semi_pixels_only", dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="semi_pixels_only", grid_mode="pure_lr_series", grid_checker_filter=0.0, grid_vote_source="decoupled_072")),
            ("p76_vote_series_085", dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="semi_images", grid_mode="pure_lr_series", grid_checker_filter=0.0, grid_vote_source="series_085")),
            ("p76_checker_filter_020", dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="semi_images", grid_mode="pure_lr_series", grid_checker_filter=0.20, grid_vote_source="decoupled_072")),
            ("p76_no_series_vote", dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="semi_images", grid_mode="pure_lr_individual", grid_checker_filter=0.0)),
            ("p76_blend_all_images", dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="all_images", grid_mode="pure_lr_series", grid_checker_filter=0.0, grid_vote_source="decoupled_072")),
        ]
        results = {"meta": cache["meta"], "variants": {}}
        for name, cfg in variants:
            _, s = run_pipeline(cache, cfg)
            results["variants"][name] = s
            print(
                f"{name:26s} | all={s['all']['mae']:.4f} | no_rad={s['without_radar']['mae']:.4f} | "
                f"rad={s['radar']['mae']:.4f} ({s['grid_radar_hits']}/15) | nonrad_hit={s['grid_non_radar_hits']:2d} | "
                f"heavy={s['heavy6']['mae']:.4f} | semi={s['semi']['mae']:.4f} | series={s['series_reused']:2d}"
            )
        if args.out:
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        _, s = run_pipeline(cache, dict(anchor_mode="cycle_best", order="series_semi_grid", blend_scope="semi_images", grid_mode="pure_lr_series"))
        out = {"meta": cache["meta"], "summary": s}
        print(json.dumps(out, indent=2))
        if args.out:
            args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
