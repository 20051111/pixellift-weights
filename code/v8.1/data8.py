from pathlib import Path
import io, csv, hashlib, zipfile, json, re, subprocess
from collections import defaultdict, Counter
import torch
import numpy as np
from PIL import Image
from sr_v2 import Data
from tint_v4 import pattern, compatible_pairs
from geo import geometry

HERE = Path(__file__).resolve().parent
GROUPS = ['gt5-block', 'gt5-item', 'new-block', 'new-item']
GT5_NS = {'gregtech', 'bartworks', 'miscutils', 'goodgenerator', 'tectech', 'ggfab', 'kekztech', 'gtnhlanth'}

def group(n):
    ns = n.split('/')[1].lower()
    return ('gt5' if ns in GT5_NS else 'new') + '-' + ('block' if '/textures/block/' in n else 'item')

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def locate(cache, home, n, s):
    p = cache / (n + '.zip')
    if p.is_file() and digest(p) == s['sha256']:
        return p
    p = home / 'pinned' / (n + '-' + s['commit'] + '.zip')
    prev = home.parent / 'PixelLiftV7' / 'pinned' / p.name
    p.parent.mkdir(parents=True, exist_ok=True)
    repo = s['repo']
    if not re.fullmatch(r'(?:Ethryan/GTNH-Faithful-Textures|GTNewHorizons/[A-Za-z0-9_.-]+)', repo) or not re.fullmatch(r'[0-9a-f]{40}', s['commit']):
        raise ValueError(repo)
    def check(path):
        with zipfile.ZipFile(path) as z:
            if z.comment.decode('ascii') != s['commit']:
                raise ValueError('模组提交号不匹配 ' + n)
    if prev.is_file():
        check(prev)
        return prev
    if not p.exists():
        print('原缓存不存在或校验不符，按固定提交恢复', repo, s['commit'][:9], flush=True)
        tmp = p.with_suffix('.part')
        subprocess.run([
            'curl', '-fLsS', '--proto', '=https', '--proto-redir', '=https',
            '--retry', '3', '--max-time', '420', '--max-filesize', '500000000',
            '-o', str(tmp), 'https://codeload.github.com/' + repo + '/zip/' + s['commit']
        ], check=True)
        check(tmp)
        tmp.replace(p)
    check(p)
    return p

def index(z, mod):
    prefix = z.namelist()[0].split('/')[0] + '/' + ('src/main/resources/' if mod else '')
    return {n[len(prefix):]: n for n in z.namelist() if n.startswith(prefix + 'assets/') and n.endswith('.png')}

def pixels(z, k, size, strip=False):
    if z.getinfo(k).file_size > 4 << 20:
        raise ValueError(k)
    with Image.open(io.BytesIO(z.read(k))) as im:
        if im.width != size or im.height % size or im.height > size * (128 if strip else 1) or getattr(im, 'n_frames', 1) != 1:
            raise ValueError(k)
        x = np.array(im.convert('RGBA'))
        x[x[:, :, 3] == 0] = 0
        return x.reshape(-1, size, size, 4) if strip else x

def anim(z, k, size):
    arr = pixels(z, k, size, True)
    meta = json.loads(z.read(k + '.mcmeta').decode('utf-8-sig'))['animation']
    if set(meta) - {'frametime', 'frames', 'interpolate'}:
        raise ValueError
    dt = meta.get('frametime', 1)
    schedule = meta.get('frames') or range(len(arr))
    if not 2 <= len(schedule) <= 256:
        raise ValueError
    times = tuple((f, dt) if isinstance(f, int) else (f['index'], f.get('time', dt)) for f in schedule)
    if any(i < 0 or i >= len(arr) or d < 1 for i, d in times):
        raise ValueError
    return arr, times, meta.get('interpolate', False)

def key(a):
    return pattern(a) or hashlib.sha256(a.tobytes()).digest()

def load_data(cache, home, out, folder=HERE):
    meta = json.loads((folder / 'sources.json').read_text(encoding='utf-8'))
    rows = defaultdict(list)
    owner = {}
    with (folder / 'pairs.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            p = r['partition']
            if p not in ('train', 'val', 'test'):
                continue
            if owner.setdefault(r['group'], p) != p:
                raise ValueError('换色组跨集合')
            rows[r['repo']].append(r)
    ds = defaultdict(list)
    used = set()
    extra = []
    seen = set()
    with zipfile.ZipFile(locate(cache, home, 'gtft', meta['gtft'])) as hi:
        high = index(hi, False)
        for repo in meta:
            if repo == 'gtft':
                continue
            with zipfile.ZipFile(locate(cache, home, repo, meta[repo])) as lo:
                low = index(lo, True)
                for r in rows[repo]:
                    n = r['path']
                    path = n.replace('/textures/item/', '/textures/items/').replace('/textures/block/', '/textures/blocks/')
                    x = pixels(lo, low[path], 16)
                    y = pixels(hi, high[path], 32)
                    used.update((key(x), key(y)))
                    ds[group(n), r['partition']].append((n, x, y, r['group']))
                for path in sorted(low.keys() & high.keys()):
                    if not re.fullmatch(r'assets/[^/]+/textures/(?:blocks|items)/.+\.png', path):
                        continue
                    l, h = low[path], high[path]
                    if l + '.mcmeta' not in lo.NameToInfo or h + '.mcmeta' not in hi.NameToInfo:
                        continue
                    try:
                        x, tx, ix = anim(lo, l, 16)
                        y, ty, iy = anim(hi, h, 32)
                        if tx != ty or ix != iy or len(x) != len(y) or not 2 <= len(x) <= 128:
                            continue
                        a = x.astype('f') / 255
                        b = y.astype('f') / 255
                        a[..., :3] *= a[..., 3:]
                        b[..., :3] *= b[..., 3:]
                        down = b.reshape(-1, 16, 2, 16, 2, 4).mean((2, 4))
                        if np.abs(down - a).mean((1, 2, 3)).max() > .095 or np.max(np.abs(np.diff(a, axis=0))) < .01:
                            continue
                        if path in seen:
                            continue
                        seen.add(path)
                        extra.append((path, x, y, tx))
                    except (ValueError, TypeError, KeyError, AttributeError, OSError, IndexError):
                        continue
            print('数据', repo, len(rows[repo]), flush=True)
    added = defaultdict(list)
    audit = []
    audit_motion = defaultdict(list)
    buckets = Counter()
    for path, x, y, tx in extra:
        ids = {key(u) for u in (*x, *y)}
        if used & ids:
            continue
        used.update(ids)
        seq = [i for i, _ in tx]
        g = group(path.replace('/textures/blocks/', '/textures/block/').replace('/textures/items/', '/textures/item/'))
        pairs = [(x[i], y[i], x[j], y[j]) for i, j in zip(seq, seq[1:] + seq[:1]) if i != j]
        if not pairs:
            continue
        chosen = pairs[::max(1, (len(pairs) + 15) // 16)][:16]
        buckets[g] += 1
        diag = (buckets[g] % 5 == 0)
        (audit_motion if diag else added)[g].extend(chosen)
        audit.append([g, path, len(chosen), 'diagnostic' if diag else 'train'])
    with (out / 'animation_train.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'path', 'transitions', 'V8_use'])
        w.writerows(audit)
    print('通过筛选的真实动画序列', len(audit), '训练帧对', sum(len(z) for z in added.values()),
          '诊断帧对', sum(len(z) for z in audit_motion.values()), flush=True)
    return ds, added, audit_motion

def synthetic(n, seed, item):
    rng = np.random.default_rng(seed + 18047)
    x, y = geometry(n, seed, item)
    cx = rng.integers(2, 13, (n, 1, 1))
    cy = rng.integers(3, 13, (n, 1, 1))
    colour = rng.integers(18, 237, (n, 1, 1, 4), dtype='uint8')
    colour[..., 3] = 255
    def render(a, step):
        size = a.shape[1]
        v, u = (np.indices((size, size), dtype='f') + .5) * (16 / size)
        hit = (u - cx - step) ** 2 + (v - cy) ** 2 < 3.6
        return np.where(hit[..., None], colour, a)
    return render(x, 0), render(y, 0), render(x, 1), render(y, 1)

def data(rows, device):
    return Data([r[:3] for r in rows], device)

def motion(n, seed, item, device, real=()):
    xs, ys, xt, yt = synthetic(n, seed, item)
    samples = list(zip(xs, ys, xt, yt))
    if real:
        rng = np.random.default_rng(seed)
        samples.extend(real[i] for i in rng.integers(len(real), size=n // 2))
    return tuple(Data([('pair', r[j], r[j + 1]) for r in samples], device) for j in (0, 2))

class TrainSet:
    def __init__(self, rows, device):
        self.d = data(rows, device)
        freq = Counter(r[3] for r in rows)
        self.weights = torch.tensor([freq[r[3]] ** -.5 for r in rows], device=device)
        self.pairs = torch.tensor(compatible_pairs([r[:3] for r in rows]), device=device, dtype=torch.long)
    def plan(self, steps, batch, gen):
        return torch.multinomial(self.weights, steps * batch, True, generator=gen).view(steps, batch)

def minibatch(train, ids, seq, gen, geo_only=False):
    b = len(ids)
    device = ids.device
    n = b // 2 if geo_only else b // 8
    k = 0 if geo_only or not len(train.pairs) else b // 16
    draw = lambda top, count: torch.randint(top, (count,), generator=gen, device=device)
    idx = draw(len(seq[0].names), n)
    parts = [d.batch(idx, 'nearest') for d in seq]
    if k:
        m = train.pairs[draw(len(train.pairs), k)].T.flatten()
        parts.append(train.d.batch(m, 'nearest'))
    if not geo_only:
        parts.append(train.d.batch(ids[2 * (k + n):], 'nearest', gen))
    x, prior, y = (torch.cat(q) for q in zip(*parts))
    if not geo_only and b >= 16:
        z = b // 16
        phase = draw(4, z)
        pix = y[-z:].reshape(z, 4, 16, 2, 16, 2).permute(0, 3, 5, 1, 2, 4).reshape(z, 4, 4, 16, 16)
        x[-z:] = pix[torch.arange(z, device=device), phase]
        prior[-z:] = torch.nn.functional.interpolate(x[-z:], scale_factor=2, mode='nearest')
    ch = torch.cat((torch.randperm(3, device=device, generator=gen), ids.new_tensor([3])))
    return x[:, ch], prior[:, ch], y[:, ch], n, k
