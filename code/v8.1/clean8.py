"""Automated training-set dirty-sample filter & visual audit for PixelLift V8.

Strictly operates on the TRAIN split only; validation and test splits are never modified.
Two complementary detectors:
  1) Bilinear 16->32 vs Target 32x32: SSIM + 3D RGB color histogram Bhattacharyya similarity.
  2) V7 reverse filtering: run trained V7 models on all train pairs and flag top-K% highest loss.
"""
from pathlib import Path
import csv, json, math, zipfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import net7
from data8 import GROUPS, data
from eval8 import legacy, straight

def _gauss_window(size=7, sigma=1.5, channels=4, device='cpu'):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    return w2d

@torch.no_grad()
def batch_ssim(a, b, win=None):
    """Per-sample SSIM on premultiplied RGBA tensors in [0, 1], shape (B, 4, H, W)."""
    c = a.shape[1]
    if win is None:
        win = _gauss_window(7, 1.5, c, a.device)
    pad = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=pad, groups=c)
    mu_b = F.conv2d(b, win, padding=pad, groups=c)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = (F.conv2d(a * a, win, padding=pad, groups=c) - mu_a2).clamp_min(0.0)
    sig_b2 = (F.conv2d(b * b, win, padding=pad, groups=c) - mu_b2).clamp_min(0.0)
    sig_ab = F.conv2d(a * b, win, padding=pad, groups=c) - mu_ab
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_ab + c1) * (2 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    ssim_map = num / den.clamp_min(1e-8)
    return ssim_map.mean((1, 2, 3)).clamp(-1.0, 1.0)

@torch.no_grad()
def batch_hist_sim(a, b, bins=4):
    """3D RGB color histogram Bhattacharyya similarity in [0, 1] over visible pixels."""
    B = a.shape[0]
    n_bins = bins ** 3
    def hist3d(t):
        alpha = t[:, 3]
        rgb = (t[:, :3] / alpha[:, None].clamp_min(1 / 255)).clamp(0, 1)
        q = (rgb * bins).long().clamp(0, bins - 1)
        idx = (q[:, 0] * (bins * bins) + q[:, 1] * bins + q[:, 2]).reshape(B, -1)
        vis = (alpha > 0.25).float().reshape(B, -1)
        h = torch.zeros((B, n_bins), device=t.device, dtype=torch.float32)
        h.scatter_add_(1, idx, vis)
        tot = h.sum(1, keepdim=True)
        return h / tot.clamp_min(1.0), tot.squeeze(1)

    ha, ta = hist3d(a)
    hb, tb = hist3d(b)
    bc = torch.sqrt((ha * hb).clamp_min(0.0)).sum(1).clamp(0.0, 1.0)
    # If both have no visible pixels, similarity is 1; if only one does, similarity is 0.
    both_empty = (ta < 1.0) & (tb < 1.0)
    one_empty = (ta < 1.0) ^ (tb < 1.0)
    bc = torch.where(both_empty, torch.ones_like(bc), bc)
    bc = torch.where(one_empty, torch.zeros_like(bc), bc)
    # Mild penalty if visible pixel coverage area differs drastically
    area_ratio = torch.minimum(ta, tb) / torch.maximum(ta, tb).clamp_min(1.0)
    area_ratio = torch.where(both_empty, torch.ones_like(area_ratio), area_ratio)
    return (bc * (0.8 + 0.2 * area_ratio)).clamp(0.0, 1.0)

@torch.no_grad()
def v7_per_sample_loss(pred, y, win):
    """Per-sample perceptual/structural loss for V7 reverse filtering (higher = dirtier)."""
    diff = (pred - y).abs()
    l1 = diff.mean((1, 2, 3))
    edge = 0.5 * (diff.diff(dim=2).abs().mean((1, 2, 3)) + diff.diff(dim=3).abs().mean((1, 2, 3)))
    dssim = (1.0 - batch_ssim(pred, y, win)) * 0.5
    return 0.45 * l1 + 0.25 * edge + 0.30 * dssim

def _match_user_rule(item, rules):
    if not rules:
        return False
    pid = str(item['id'])
    path_l = item['path'].lower()
    for r in rules:
        s = str(r).strip()
        if not s:
            continue
        if s.lstrip('#') == pid or s.lower() in path_l:
            return True
    return False

@torch.no_grad()
def audit_and_clean(ds, base, seeds, meta, device, clean_cfg, out_dir):
    """Evaluate all TRAIN samples via (1) Bilinear SSIM+Hist and (2) V7 Loss, save audit sheets, and filter TRAIN."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enable = bool(clean_cfg.get('enable', True))
    v7_pct = float(clean_cfg.get('v7_top_pct', 5.0))
    struct_pct = float(clean_cfg.get('struct_bottom_pct', 5.0))
    min_ssim = float(clean_cfg.get('min_ssim', 0.25))
    min_hist = float(clean_cfg.get('min_hist', 0.35))
    combine = str(clean_cfg.get('combine', 'union')).lower()
    max_drop_pct = float(clean_cfg.get('max_drop_pct', 15.0))
    drop_extra = list(clean_cfg.get('drop_extra') or [])
    keep_extra = list(clean_cfg.get('keep_extra') or [])

    win = _gauss_window(7, 1.5, 4, device)
    records = []
    preview_cache = {}
    gid_counter = 0

    for g in GROUPS:
        rows = ds[g, 'train']
        if not rows:
            continue
        d = data(rows, device)
        n = len(rows)

        # 1) Bilinear 16->32 structural & color histogram comparison
        ssim_list, hist_list = [], []
        for s in range(0, n, 128):
            sl = slice(s, s + 128)
            up = F.interpolate(d.x[sl], scale_factor=2, mode='bilinear', align_corners=False)
            ssim_list.append(batch_ssim(up, d.y[sl], win).cpu())
            hist_list.append(batch_hist_sim(up, d.y[sl]).cpu())
        ssim_all = torch.cat(ssim_list).numpy()
        hist_all = torch.cat(hist_list).numpy()
        struct_all = 0.65 * ssim_all + 0.35 * hist_all

        # 2) V7 reverse filtering on full train set
        v7_preds = {}
        if seeds and meta and g in meta:
            for tag in ('transfer', 'scratch'):
                if (g, tag) in seeds and tag in meta[g]:
                    v7_preds[tag] = legacy(seeds[g, tag], meta[g][tag]['mode'], d)
        if not v7_preds:
            v7_preds['V6'] = legacy(*base[g], d)

        v7_losses_by_tag = {}
        for tag, pred in v7_preds.items():
            ls = []
            for s in range(0, n, 128):
                sl = slice(s, s + 128)
                ls.append(v7_per_sample_loss(pred[sl], d.y[sl], win).cpu())
            v7_losses_by_tag[tag] = torch.cat(ls).numpy()

        # Use min across V7 candidates (if BOTH transfer and scratch fail hard, sample is truly dirty)
        loss_stack = np.stack(list(v7_losses_by_tag.values()), axis=0)
        v7_loss_all = loss_stack.min(axis=0)
        primary_pred = v7_preds.get('transfer', next(iter(v7_preds.values())))

        # Per-group quantile thresholds (protects small groups and ensures every group gets cleaned)
        v7_thr = float(np.quantile(v7_loss_all, max(0.0, min(1.0, 1.0 - v7_pct / 100.0)))) if v7_pct > 0 else float('inf')
        st_thr = float(np.quantile(struct_all, max(0.0, min(1.0, struct_pct / 100.0)))) if struct_pct > 0 else float('-inf')

        # Build group records
        g_recs = []
        for idx, r in enumerate(rows):
            gid_counter += 1
            f_struct = bool(struct_all[idx] <= st_thr or ssim_all[idx] < min_ssim or hist_all[idx] < min_hist)
            f_v7 = bool(v7_loss_all[idx] >= v7_thr)
            # Composite suspicion score for ranking worst-first (higher = more suspicious)
            s_rank = float((1.0 - struct_all[idx]) * 0.5 + min(1.5, v7_loss_all[idx] * 4.0) * 0.5)
            item = dict(
                id=gid_counter,
                group=g,
                idx=idx,
                path=r[0],
                tint_group=str(r[3]),
                ssim=float(ssim_all[idx]),
                hist_sim=float(hist_all[idx]),
                struct_score=float(struct_all[idx]),
                v7_loss=float(v7_loss_all[idx]),
                flag_struct=f_struct,
                flag_v7=f_v7,
                suspicion=s_rank,
            )
            g_recs.append(item)

        # Decide automatic drops with per-group safety cap
        auto_candidates = []
        for item in g_recs:
            hit = (item['flag_struct'] and item['flag_v7']) if combine == 'intersection' else (item['flag_struct'] or item['flag_v7'])
            if hit:
                auto_candidates.append(item)
        max_auto = max(0, int(math.floor(n * max_drop_pct / 100.0)))
        auto_candidates.sort(key=lambda x: x['suspicion'], reverse=True)
        auto_drop_ids = {x['id'] for x in auto_candidates[:max_auto]}

        for item in g_recs:
            reasons = []
            if item['flag_struct']:
                reasons.append('struct')
            if item['flag_v7']:
                reasons.append('v7_loss')
            dropped = enable and (item['id'] in auto_drop_ids)
            if _match_user_rule(item, drop_extra):
                dropped = True
                reasons.append('manual_drop')
            if _match_user_rule(item, keep_extra):
                dropped = False
                reasons.append('manual_keep')
            item['dropped'] = bool(dropped)
            item['reason'] = '+'.join(reasons) if reasons else 'clean'
            records.append(item)

        # Cache top suspicious previews for this group so we can render visual sheets without keeping full GPU tensors
        top_local = sorted(g_recs, key=lambda x: (not x['dropped'], -x['suspicion']))[:40]
        if top_local:
            idxs = torch.tensor([x['idx'] for x in top_local], device=device, dtype=torch.long)
            up_b = F.interpolate(d.x[idxs], scale_factor=2, mode='bilinear', align_corners=False)
            nn_np = straight(d.nearest[idxs])
            up_np = straight(up_b)
            v7_np = straight(primary_pred[idxs])
            tg_np = straight(d.y[idxs])
            for k, item in enumerate(top_local):
                preview_cache[item['id']] = (nn_np[k], up_np[k], v7_np[k], tg_np[k])

        del d, v7_preds, primary_pred
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # Sort global audit list worst-first
    records_sorted = sorted(records, key=lambda x: (not x['dropped'], -x['suspicion']))

    # Write full audit_train.csv
    with (out_dir / 'audit_train.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'group', 'path', 'dropped', 'reason', 'ssim', 'hist_sim', 'struct_score', 'v7_loss', 'flag_struct', 'flag_v7'])
        for r in records_sorted:
            w.writerow([
                r['id'], r['group'], r['path'], int(r['dropped']), r['reason'],
                round(r['ssim'], 4), round(r['hist_sim'], 4), round(r['struct_score'], 4),
                round(r['v7_loss'], 5), int(r['flag_struct']), int(r['flag_v7']),
            ])

    # Write drop_list.txt for quick inspection
    dropped_rows = [r for r in records_sorted if r['dropped']]
    (out_dir / 'drop_list.txt').write_text(
        '\n'.join(f"#{r['id']}  [{r['group']}]  {r['reason']:14s}  SSIM={r['ssim']:.2f} Hist={r['hist_sim']:.2f} V7={r['v7_loss']:.3f}  {r['path']}"
                  for r in dropped_rows),
        encoding='utf-8',
    )

    # Render visual contact sheets (up to 100 worst samples, 10 per sheet)
    show_list = [r for r in records_sorted if r['id'] in preview_cache][:100]
    sheet_paths = []
    cols_lbl = ['Input 16x (NN)', 'Bilinear 32x', 'V7 Output', 'Target 32x']
    for start in range(0, len(show_list), 10):
        chunk = show_list[start:start + 10]
        W, H = 980, 44 + len(chunk) * 116
        canvas = Image.new('RGB', (W, H), '#131d26')
        pen = ImageDraw.Draw(canvas)
        pen.text((14, 12), 'Rank / Group / Status / Metrics', fill='#90ead4')
        for j, lbl in enumerate(cols_lbl):
            pen.text((400 + j * 142, 12), lbl, fill='#90ead4')
        for k, r in enumerate(chunk):
            y0 = 44 + k * 116
            pen.line((10, y0 - 4, W - 10, y0 - 4), fill='#2c3e4d')
            tag_color = '#ff8b7b' if r['dropped'] else '#90ead4'
            status = 'DROP' if r['dropped'] else 'KEEP'
            pen.text((14, y0 + 6), f"#{r['id']} [{status}] {r['group']} ({r['reason']})", fill=tag_color)
            pen.text((14, y0 + 30), Path(r['path']).name[:44], fill='white')
            pen.text((14, y0 + 54), f"SSIM {r['ssim']:.3f} | Hist {r['hist_sim']:.3f} | V7Loss {r['v7_loss']:.4f}", fill='#c2d4e0')
            pen.text((14, y0 + 78), r['path'][:52], fill='#7f98ab')
            imgs = preview_cache[r['id']]
            for j, arr_img in enumerate(imgs):
                x0 = 400 + j * 142
                pic = Image.fromarray(arr_img).resize((96, 96), Image.Resampling.NEAREST)
                pen.rectangle((x0, y0 + 6, x0 + 95, y0 + 101), fill='#4b5b6b')
                canvas.paste(pic, (x0, y0 + 6), pic)
        sp = out_dir / f'audit-worst-{start // 10 + 1:02}.png'
        canvas.save(sp)
        sheet_paths.append(sp)

    # Build cleaned dataset copy (train filtered, val & test untouched)
    cleaned_ds = {}
    summary = {'config': clean_cfg, 'groups': {}, 'total_train_before': 0, 'total_train_dropped': 0, 'total_train_after': 0}
    drop_by_group = {g: {r['idx'] for r in records if r['group'] == g and r['dropped']} for g in GROUPS}
    for g in GROUPS:
        cleaned_ds[g, 'val'] = ds[g, 'val']
        cleaned_ds[g, 'test'] = ds[g, 'test']
        orig_train = ds[g, 'train']
        dset = drop_by_group[g]
        kept = [row for i, row in enumerate(orig_train) if i not in dset]
        if not kept:
            raise RuntimeError(f'分组 {g} 清洗后训练集为空，请调低剔除比例')
        cleaned_ds[g, 'train'] = kept
        g_items = [r for r in records if r['group'] == g]
        summary['groups'][g] = {
            'before': len(orig_train),
            'dropped': len(dset),
            'after': len(kept),
            'flag_struct': sum(r['flag_struct'] for r in g_items),
            'flag_v7': sum(r['flag_v7'] for r in g_items),
            'flag_both': sum(r['flag_struct'] and r['flag_v7'] for r in g_items),
        }
        summary['total_train_before'] += len(orig_train)
        summary['total_train_dropped'] += len(dset)
        summary['total_train_after'] += len(kept)

    (out_dir / 'audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"训练集自动清洗完成: 原 {summary['total_train_before']} 张 -> 剔除 {summary['total_train_dropped']} 张 -> 保留 {summary['total_train_after']} 张 (验证集/测试集保持原样)", flush=True)
    for g in GROUPS:
        gs = summary['groups'][g]
        print(f"  {g:10s}: {gs['before']:4d} -> 踢 {gs['dropped']:3d} (结构命中 {gs['flag_struct']}, V7高Loss {gs['flag_v7']}, 双命中 {gs['flag_both']}) -> 留 {gs['after']:4d}", flush=True)
    return cleaned_ds, summary, sheet_paths
