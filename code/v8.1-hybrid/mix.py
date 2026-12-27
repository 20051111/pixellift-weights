"""V7.1 conservative texture routing and exact local palette projection."""
import numpy as np
import re, hashlib

GLASS = 'assets/appliedenergistics2/textures/blocks/blockmolecularassembler.png'
GLASS_HASH = '7a0e457689b72601d2fa2977ea6cd07fa46821cd753139193371b7382427e2a1'

def pick(r):
    n = r['name'].lower()
    if r['action'] != 'model':
        return r['action']
    if r['anim'] or r['x'].shape[:2] != (16, 16) or r['key'].startswith('java-') or not re.search('/textures/(blocks?|items?)/', n):
        return 'legacy'
    if re.search(r'/(display|digits?|numbers?|letters?|symbols?|glyphs?)/|/(digit|number|glyph|letter)[_0-9.-]', n):
        return 'nearest'
    if n == GLASS and hashlib.sha256(r['x'].tobytes()).hexdigest() == GLASS_HASH:
        return 'glass'
    if re.search(r'overlay|_glow|_mask|/parts/|/armor/|armour|toolhead|multitool|_broken|/batter|itembat|/nutella|/heiseidream|/block_tin[.]', n):
        return 'base'
    if re.search(r'/triggers/|/log[^/]*top|/mushroom|/bark|/leaves|/wood[^/]*top', n):
        return 'scratch'
    if re.search(r'planks?|wood|forest|/log|stone|gravel|sand|/dirt|grass|marble', n):
        return 'natural'
    return 'transfer'

def local(x, y):
    nn = x.repeat(2, 0).repeat(2, 1)
    out = nn.copy()
    a = nn[:, :, 3]
    active = (a > 0) & (y[:, :, 3] > 0)
    pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode='edge')
    pal = np.stack([pad[i:i + 16, j:j + 16] for i, j in [(1, 1), (0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (0, 2), (2, 0), (2, 2)]], axis=2).reshape(256, 9, 4)
    rgb = y.reshape(16, 2, 16, 2, 4).transpose(0, 2, 1, 3, 4).reshape(256, 4, 4).astype(np.int32)
    diff = rgb[:, :, None, :3] - pal[:, None, :, :3]
    cost = np.einsum('...i,...i->...', diff, diff)
    cost += ((pal[:, None, :, 3] != pal[:, None, :1, 3]) * 1000000).astype(np.int32)
    k = cost.argmin(2)
    best = pal[np.arange(256)[:, None], k]
    pred = best.reshape(16, 16, 2, 2, 4).transpose(0, 2, 1, 3, 4).reshape(32, 32, 4)
    active &= (np.max(np.abs(pred[:, :, :3].astype(np.int16) - y[:, :, :3]), 2) <= 44)
    out[active] = pred[active]
    pooled = out[:, :, :3].reshape(16, 2, 16, 2, 3).mean((1, 3))
    restore = (np.abs(pooled - x[:, :, :3]).mean(2) > 42).repeat(2, 0).repeat(2, 1)
    out[restore] = nn[restore]
    return out

def drift(x, p):
    a = p[:, :, :3].reshape(16, 2, 16, 2, 3).mean((1, 3))
    mask = x[:, :, 3] > 0
    return float(np.abs(a - x[:, :, :3]).mean(2)[mask].mean()) if mask.any() else 0.0

def finish(r, predictions):
    x = r['x']
    rule = pick(r)
    nn = x.repeat(2, 0).repeat(2, 1)
    if rule == 'nearest':
        return nn, 'nearest'
    if rule == 'legacy':
        return predictions['base'], 'V6'
    if rule == 'glass':
        raw = predictions['scratch']
        out = nn.copy()
        for start, stop in [(6, 10), (20, 26)]:
            box = np.s_[start:stop, start:stop]
            mask = raw[box][:, :, 3] > 0
            if np.array_equal(mask, np.fliplr(np.eye(stop - start, dtype=bool))):
                out[box][~mask] = 0
        return out, 'scratch/highlights'
    if rule == 'natural':
        opts = [(local(x, predictions[m]), m) for m in ('transfer', 'scratch')]
        out, mode = min(opts, key=lambda item: drift(x, item[0]))
    else:
        mode = rule
        out = local(x, predictions[mode])
    if drift(x, out) > 16:
        return nn, 'nearest/drift'
    if np.array_equal(out, nn):
        return nn, 'nearest/' + mode
    return out, mode + '/palette'
