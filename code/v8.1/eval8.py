import numpy as np
import torch
from torch.nn import functional as F
import net8, net7, mix, export8
from sr_v2 import metrics, METRICS, Data
from score7 import placement, details
from data8 import motion

MODES = ('locked', 'contour')

def normalize(n):
    return n.replace('/textures/block/', '/textures/blocks/').replace('/textures/item/', '/textures/items/')

def straight(a):
    return torch.cat([a[:, :3] / a[:, 3:].clamp_min(1 / 255), a[:, 3:]], 1).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

def premul(x, device):
    a = torch.from_numpy(np.stack(x)).permute(0, 3, 1, 2).to(device).float() / 255
    a[:, :3] *= a[:, 3:]
    return a

@torch.no_grad()
def infer(net, d, anim=False):
    out = {k: [] for k in MODES}
    permission = net8.permissions(d.names, d.x.device)
    for start in range(0, len(d.names), 64):
        s = slice(start, start + 64)
        pred = net(d.x[s], d.nearest[s])
        out['locked'].append(net8.render(pred, d.x[s], d.nearest[s], permission[s], False))
        if not anim:
            out['contour'].append(net8.render(pred, d.x[s], d.nearest[s], permission[s], True))
    out['locked'] = torch.cat(out['locked'])
    out['contour'] = out['locked'] if anim else torch.cat(out['contour'])
    return out

def legacy(rec, mode, d):
    if mode == 'nearest':
        return d.nearest
    model = net7.build(rec, d.x.device).eval()
    from score7 import predict
    return predict(model, d, [mode])[mode]

@torch.no_grad()
def previous(g, d, base, seeds, meta):
    p = legacy(*base[g], d)
    result = {'V6': p}
    if not seeds:
        return result
    ns = list(map(normalize, d.names))
    x = straight(d.x)
    prev = {'base': straight(p)}
    for k in ('transfer', 'scratch'):
        prev[k] = straight(legacy(seeds[g, k], meta[g][k]['mode'], d))
    aa = []
    for i, n in enumerate(ns):
        r = export8.plan(n, x[i], None)
        a = export8.nn2(x[i]) if r['action'] != 'model' else mix.finish(r, {k: y[i] for k, y in prev.items()})[0]
        aa.append(a)
    result['V71'] = premul(aa, d.x.device)
    return result

def probes(g, diagnostic, cfg, device, seed):
    syn = motion(cfg['probe'], seed, g.endswith('item'), device)
    rows = diagnostic.get(g, [])
    if not rows:
        return syn, None
    return syn, tuple(Data([('animation', r[j], r[j + 1]) for r in rows], device) for j in [0, 2])

def stability(pair, a, b):
    x, y = pair
    still = (y.y - x.y).abs().amax(1) < .5 / 255
    valid = still & (x.y[:, 3] > .999)
    delta = b - a
    return dict(
        drift=float(255 * (delta[:, :3].abs().mean(1) * valid).sum() / valid.sum().clamp_min(1)),
        temporal=float(255 * (delta - (y.y - x.y)).abs().mean()),
    )

def drift(net, probe, base=None):
    out = {}
    for tag, q in zip(('synthetic', 'animation'), probe):
        if q is None:
            continue
        preds = [infer(net, d, True)['locked'] if net is not None else legacy(*base, d) for d in q]
        out.update({tag + '_' + k: float(v) for k, v in stability(q, *preds).items()})
    return out

def measure(p, d):
    dot, gap, col = details(p)
    td, tg, tc = details(d.y)
    row = {k: float(v) for k, v in zip(METRICS, metrics(p, d.y).mean(0).tolist())}
    row.update(
        placement=float(placement(p, d.y).mean()),
        dots=float((dot & ~td).flatten(1).float().sum(1).mean()),
        gaps=float((gap & ~tg).flatten(1).float().sum(1).mean()),
        extra_colours=float((col - tc).clamp_min(0).mean()),
        split=float((net7.tile_bits(p).unflatten(1, (4, 4)).diff(dim=2).abs().amax((1, 2)) > 8 / 255).float().mean()),
        alpha_changes=float((p[:, 3] != d.nearest[:, 3]).float().sum((1, 2)).mean()),
        input_error=float((F.avg_pool2d(p, 2) - d.x).abs().mean() * 255),
    )
    return row

def judge(v, refs):
    w = {
        'placement': (.34, 1.), 'mae': (.19, 1.), 'edge': (.19, 1.), 'dots': (.065, 2.),
        'gaps': (.065, 4.), 'texture': (.06, 1.), 'input_error': (.045, 3.), 'extra_colours': (.045, 20.),
    }
    ratios = {k: float(sum(weight * (v[t] + eps) / (b[t] + eps) for t, (weight, eps) in w.items())) for k, b in refs.items()}
    if not np.isfinite(list(v.values())).all():
        raise FloatingPointError('非有限指标')
    reasons = []
    for k, b in refs.items():
        if ratios[k] > .995:
            reasons.append(k + '/overall')
        if v['placement'] > b['placement'] * .995:
            reasons.append(k + '/placement')
        for t, floor, limit in [('mae', .05, .01), ('edge', .05, .01), ('alpha', .03, .01),
                                ('dots', .12, .08), ('gaps', .4, .05), ('extra_colours', 1, .04)]:
            if v[t] > b[t] + max(floor, b[t] * limit):
                reasons.append(k + '/' + t)
    for t in ['synthetic_drift', 'animation_drift', 'animation_temporal']:
        if t in v and t in refs['V6'] and v[t] > refs['V6'][t] + max(.08, refs['V6'][t] * .07):
            reasons.append(t)
    return dict(reject=reasons, rank=float(max(ratios.values())), ratios=ratios)

@torch.no_grad()
def validate(net, val, probe, refs):
    net.eval()
    a = infer(net, val)
    temporal = drift(net, probe)
    rows = {}
    for mode, p in a.items():
        v = {**measure(p, val), **temporal}
        rows[mode] = dict(mode=mode, values=v, **judge(v, refs))
    return rows

def order(row):
    return (bool(row['reject']), float(row['rank']))
