"""Constrained V8.1 post-training (numerically stable, anti-speckle, exact local palette)."""
import re
import torch
from torch import nn
from torch.nn import functional as F
import net7 as old
from model_v4 import palette
from net7 import tile_bits, layout_ids

class Artist(old.Refiner):
    def __init__(self, w, d):
        super().__init__(w, d)
        self.delta = nn.Sequential(nn.Conv2d(w, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 56, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x, prior):
        f = self.core.features(x, prior)
        shape = self.structure(f)
        colour = self.colour(f)
        aux = F.pixel_shuffle(self.aux(f), 2).float()
        raw = prior + F.pixel_shuffle(self.core.tail(f), 2).float() + torch.cat((colour[:, :3], shape[:, :1]), 1)
        z = self.delta(f).float()
        corr = F.pixel_shuffle(z[:, :40], 2)
        alpha = aux[:, :1] + shape[:, 1:] + 5 * (raw[:, 3:].detach().clamp(0, 1) - .5) + corr[:, :1]
        pal = palette(x)
        binary = ((prior[:, 3:] < .001) | (prior[:, 3:] > .999)).all((2, 3), keepdim=True)
        hint = torch.where(binary, raw[:, :3] / raw[:, 3:].clamp(.15, 1.), raw[:, :3])
        dist = (pal[:, :3] - hint.clamp(0, 1).unsqueeze(2)).abs().mean(1)
        raw_logits = (aux[:, 1:10] + colour[:, 3:12] + corr[:, 1:] - 4 * dist).clamp(-30.0, 30.0)
        allowed = torch.where(binary, pal[:, 3] > .999, (pal[:, 3] - prior[:, 3:]).abs() < .001)
        # Guarantee at least one valid candidate per pixel (center pixel index 0 in 3x3 palette = index 4 in row-major,
        # fallback to max-alpha neighbor so masked_fill(-inf) can NEVER produce all -inf -> NaN).
        has_any = allowed.any(dim=1, keepdim=True)
        fallback = (pal[:, 3] == pal[:, 3].amax(dim=1, keepdim=True))
        allowed = torch.where(has_any, allowed, fallback)
        logits = raw_logits.masked_fill(~allowed, -torch.inf)
        table = bits(x)
        joint = (self.layout(f).float() + z[:, 40:] + .45 * torch.einsum('bchw,kc->bkhw', tile_bits(alpha).clamp(-5, 5), table)).clamp(-30.0, 30.0)
        return logits, joint, alpha, raw, pal, allowed

    def record(self):
        return dict(type='v8', size=list(self.size), model={k: v.detach().cpu() for k, v in self.state_dict().items()})

def bits(x):
    return ((torch.arange(16, device=x.device)[:, None] >> torch.arange(4, device=x.device)) & 1).float()

def restore(rec, device):
    if rec['type'] not in ('v7', 'v8'):
        rec = old.inherit(rec).record()
    m = Artist(*rec['size'])
    missing, extra = m.load_state_dict(rec['model'], strict=False)
    if extra or any(not k.startswith('delta.') or rec['type'] == 'v8' for k in missing):
        raise ValueError('模型结构不匹配')
    return m.to(device=device, memory_format=torch.channels_last)

# Protect overlays, multi-part components, armor, rectangular covers/casings/panels from silhouette shifting
protected = re.compile(
    r'overlay|mask|_glow|/parts/|/armor/|/armour/|/layers?/|/toolhead|/multitool|/materialicons/|_broken|/ctm/|/connected|/icons?/|cover_|casing|interface|controller|panel',
    re.I,
)

def permissions(names, device):
    return torch.tensor([not bool(protected.search(n)) for n in names], device=device, dtype=torch.bool)[:, None, None, None]

@torch.no_grad()
def render(pred, x, prior, permit, move):
    logits, joint, _, _, pal = pred[:5]
    rgb = pal[:, :3].gather(2, logits.argmax(1)[:, None, None].expand(-1, 3, 1, -1, -1)).squeeze(2)
    a = prior[:, 3:]
    if move:
        binary = ((a < .001) | (a > .999)).all((2, 3), keepdim=True)
        src = x[:, 3:]
        edge = (F.max_pool2d(src, 3, 1, 1) + F.max_pool2d(-src, 3, 1, 1)) > .5
        prob, idx = joint.softmax(1).max(1)
        hard = F.pixel_shuffle(bits(x)[idx].permute(0, 3, 1, 2), 2)
        safe = permit & binary & F.interpolate(edge.float() * (prob[:, None] > .60), scale_factor=2).bool()
        proposal = torch.where(safe, hard, a)
        adj = F.avg_pool2d(proposal, 3, 1, 1, count_include_pad=False)
        bad = ((proposal > a) & (adj < .25)) | ((proposal < a) & (adj > .82))
        proposal = torch.where(bad, a, proposal)
        proposal[:, :, 0, :] = a[:, :, 0, :]
        proposal[:, :, -1, :] = a[:, :, -1, :]
        proposal[:, :, :, 0] = a[:, :, :, 0]
        proposal[:, :, :, -1] = a[:, :, :, -1]
        area = lambda z: z.sum((1, 2, 3), keepdim=True)
        ok = (area(proposal.minimum(a)) >= .90 * area(proposal.maximum(a))) & ((area(a) - area(proposal)).abs() <= .05 * area(a))
        a = torch.where(ok, proposal, a)
    rgb = torch.where(a > 0, rgb, torch.zeros_like(rgb))
    return torch.cat([rgb, a], 1)

def residual(z):
    w = tile_bits(z).unflatten(1, (z.shape[1], 4))
    return w - w.mean(2, keepdim=True)

def sharpness(t):
    p = F.pad(t, (1, 1, 1, 1), mode='replicate')
    l, r, u, d = p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:], p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]
    norm = lambda z: z.abs().amax(1)
    a, b = norm(l + r - 2 * t), norm(u + d - 2 * t)
    diag = norm(p[:, :, :-2, :-2] + p[:, :, 2:, 2:] - 2 * t)
    anti = norm(p[:, :, :-2, 2:] + p[:, :, 2:, :-2] - 2 * t)
    return torch.stack([a, b, diag, anti, a.minimum(b).minimum(diag).minimum(anti)], 1)

def speckle_score(t):
    """Differentiable proxy for isolated single-pixel dots (minimum diff to 4-connected neighbors)."""
    p = F.pad(t, (1, 1, 1, 1), mode='replicate')
    nbrs = [p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:], p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]]
    diffs = torch.stack([(n - t).abs().mean(1) for n in nbrs], dim=1)
    return diffs.amin(dim=1)

def loss(pred, x, y, n, k, progress):
    logits, joint, alpha, raw, pal, allowed = pred
    temp = 1.10 - .25 * progress
    py = y[:, 3:]
    # Exact multi-positive cross-entropy restricted strictly to allowed candidates (guaranteed >= 0).
    distance = (pal[:, :3] - y[:, :3, None]).abs().mean(1).masked_fill(~allowed, 4.0)
    best = distance.amin(1, keepdim=True)
    match = (distance <= best + 1 / 255) & allowed
    visible = (py[:, 0] > .999) & match.any(1)
    weights = visible.float() * torch.exp(-3 * best[:, 0].clamp(0, 4.0))
    logp = F.log_softmax(logits, dim=1)
    # Safe logsumexp over positive classes: substitute a valid mask on non-visible pixels so 0 * (-inf) never produces NaN
    safe_match = torch.where(visible[:, None], match, allowed)
    pos_logp = logp.masked_fill(~safe_match, -torch.inf).logsumexp(1)
    ce = (-pos_logp).clamp_min(0.0)
    colour = (weights * ce).sum() / weights.sum().clamp_min(1.0)

    prob = F.softmax(logits / temp, dim=1)
    soft = (prob[:, None] * pal[:, :3]).sum(2)
    hard = pal[:, :3].gather(2, logits.argmax(1)[:, None, None].expand(-1, 3, 1, -1, -1)).squeeze(2)
    rgb = soft + (hard - soft).detach() * (.20 + .45 * progress)

    mask = F.pixel_shuffle(torch.einsum('bkhw,kc->bchw', joint.softmax(1), bits(x)), 2)
    binary = (((x[:, 3:] < .001) | (x[:, 3:] > .999)).all((2, 3), keepdim=True) &
              ((py < .001) | (py > .999)).all((2, 3), keepdim=True))
    a = torch.where(binary, mask, F.interpolate(x[:, 3:], scale_factor=2))
    p = torch.cat([torch.where(binary, rgb * a, rgb), a], 1)

    ids = layout_ids(py)
    moving = ((ids != 0) & (ids != 15)).float()
    shape = (F.cross_entropy(joint, ids, reduction='none') * (1 + 4 * moving) * binary[:, 0]).mean()
    shape = shape + .25 * (F.binary_cross_entropy_with_logits(alpha, py, reduction='none') * binary).mean()

    dy = residual(y)
    place = ((residual(p) - dy).abs() * (1 + 2 * (dy.abs().amax(2, keepdim=True) > .035))).mean()
    err = p - y
    edge = (err.diff(dim=2).abs().mean() + err.diff(dim=3).abs().mean()) * .5
    detail = (sharpness(p) - sharpness(y)).abs().mean()
    # Explicit anti-speckle penalty: penalize isolated dots that don't exist in target
    anti_dot = F.relu(speckle_score(p) - speckle_score(y) - 0.015).mean()
    cycle = (F.avg_pool2d(p, 2) - x).abs().mean()

    static = p.new_zeros(())
    if n:
        delta = lambda z: z[n:2 * n] - z[:n]
        same = delta(y).abs().amax(1, keepdim=True) < .5 / 255
        static = ((delta(p) - delta(y)).abs() * (1 + 3 * same.float())).mean()
    if k:
        i = 2 * n
        static = static + .3 * (mask[i:i + k] - mask[i + k:i + 2 * k]).abs().mean()
    anchor = (raw - y).abs().mean()
    return (.16 * colour + .10 * shape + .16 * err.abs().mean() + .22 * place + .12 * edge +
            .05 * detail + .12 * anti_dot + .11 * cycle + .12 * static + .04 * anchor)
