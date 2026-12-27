"""PixelLift V8.1 + V7.1 Hybrid Resource-Pack Exporter.

Routing summary:
  - UI / GUI / Inventory / Buttons / HUD / Symbols : Nearest 2x (hard pixel edges)
  - Fonts / Colormaps / Shaders / Fixed Animations : Byte-exact original
  - Static 16x16 Items (new-item, gt5-item)        : V8.1 Artist (exact 3x3 palette + safe contour)
  - Static 16x16 Blocks (new-block, gt5-block)     : V7.1 Hybrid (local 3x3 palette + drift guard)
  - Animated / Non-16x16 / Java Vanilla            : V6 Baseline (smooth temporal consistency)
"""
from pathlib import Path
from collections import Counter
import sys, io, os, gc, re, json, hashlib, zipfile, fcntl
import numpy as np
import torch
import export8 as ex
import mix, net8

V81_RUN = 'c54c2ca01d2188ba'
V7_RUN = '3bb7a90925197c86'
V6_SHA = 'e568ec41b8d95a199702081681c25bd8b59ed5ec4de84058649ba57b5f698d1d'
V81_ITEM_HASH = {
    'gt5-item': 'b1f4400d2a51a0a42e6cfec2f1a47c267de7011fda9fb3292538abca067fb6c5',
    'new-item': 'e6f78ac26a7dfc33c7c7dd209b2750ab04c83ac72f19cd502e270ee5d9691b78',
}
BLOCK_GROUPS = ('gt5-block', 'new-block')
ITEM_GROUPS = ('gt5-item', 'new-item')
DEFAULT_V7_MODES = {
    'gt5-block': {'transfer': 'ink', 'scratch': 'ink'},
    'new-block': {'transfer': 'ink', 'scratch': 'ink_move'},
}

def load_from_src(src, rel_name, expected_sha=None):
    src = Path(src)
    if src.is_dir():
        p = src / rel_name
        if not p.is_file():
            raise FileNotFoundError(f'目录 {src} 中缺少 {rel_name}')
        raw = p.read_bytes()
    else:
        with zipfile.ZipFile(src) as z:
            if rel_name not in z.NameToInfo:
                raise FileNotFoundError(f'压缩包 {src.name} 中缺少 {rel_name}')
            if z.getinfo(rel_name).file_size > 400 * 2 ** 20:
                raise ValueError(f'权重条目过大: {rel_name}')
            raw = z.read(rel_name)
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f'权重 SHA-256 校验不匹配: {rel_name} (请确认使用对应批次文件)')
    return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)

def load_v7_meta(v7_meta_path=None):
    if v7_meta_path and Path(v7_meta_path).is_file():
        return json.loads(Path(v7_meta_path).read_text(encoding='utf-8'))
    return None

class Hybrid8171:
    """Combines V8.1 items + V7.1 blocks + V6 baseline with strict alpha/palette guardrails."""
    def __init__(self, v8_src, v7_cands_src, device, v7_meta=None, verify_hashes=True):
        self.device = device
        # 1) Load V6 baseline routes from V8 model package/dir (baseline.pt)
        base = load_from_src(v8_src, 'baseline.pt', V6_SHA if verify_hashes else None)
        self.base_engine = ex.Renderer(base, device)

        # 2) Load V8.1 item candidates (gt5-item, new-item)
        v8_routes = dict(base)
        for g in ITEM_GROUPS:
            rec = load_from_src(v8_src, f'{g}/candidate.pt', V81_ITEM_HASH[g] if verify_hashes else None)
            v8_routes[g] = (rec, 'contour')
        self.v8_engine = ex.Renderer(v8_routes, device)

        # 3) Load V7 transfer & scratch candidates for blocks (gt5-block, new-block)
        self.v7_engines = {}
        for tag in ('transfer', 'scratch'):
            routes = dict(base)
            for g in BLOCK_GROUPS:
                expected = None
                mode = DEFAULT_V7_MODES[g][tag]
                if v7_meta and g in v7_meta and tag in v7_meta[g]:
                    mode = v7_meta[g][tag].get('mode', mode)
                    if verify_hashes:
                        expected = v7_meta[g][tag].get('sha256')
                rec = load_from_src(v7_cands_src, f'{g}/{tag}/best.pt', expected)
                routes[g] = (rec, mode)
            self.v7_engines[tag] = ex.Renderer(routes, device)

    def _is_v8_item(self, r):
        return (
            r['action'] == 'model'
            and not r['anim']
            and r['x'].shape[:2] == (16, 16)
            and r['key'] in ITEM_GROUPS
            and bool(re.search(r'/textures/(blocks?|items?)/', r['name'], re.I))
        )

    def _is_v71_block(self, r):
        return (
            r['action'] == 'model'
            and not r['anim']
            and r['x'].shape[:2] == (16, 16)
            and r['key'] in BLOCK_GROUPS
            and bool(re.search(r'/textures/(blocks?|items?)/', r['name'], re.I))
        )

    def process(self, records):
        v8_tasks = []
        v7_buckets = {'base': [], 'transfer': [], 'scratch': []}
        legacy_tasks = []

        for r in records:
            if r['action'] != 'model':
                r['result'] = r['x'] if r['action'].startswith('keep') else ex.nn2(r['x'])
                r['chosen'] = r['action']
                r['movable'] = False
                continue

            if self._is_v8_item(r):
                v8_tasks.append(r)
            elif self._is_v71_block(r):
                r['_pred'] = {}
                rule = mix.pick(r)
                r['_rule'] = rule
                needs = {'natural': ['transfer', 'scratch'], 'glass': ['scratch'], 'legacy': ['base'], 'nearest': []}.get(rule, [rule])
                for tag in needs:
                    v7_buckets[tag].append(r)
            else:
                legacy_tasks.append(r)

        # A) Run V8.1 on static 16x16 items
        if v8_tasks:
            self.v8_engine.process(v8_tasks)
            for r in v8_tasks:
                r['chosen'] = 'v8.1/' + ('contour' if r.get('movable') else 'locked')

        # B) Run V7.1 on static 16x16 blocks
        for tag, items in v7_buckets.items():
            if not items:
                continue
            eng = self.base_engine if tag == 'base' else self.v7_engines[tag]
            copies = [dict(r) for r in items]
            eng.process(copies)
            for r, c in zip(items, copies):
                r['_pred'][tag] = c['result']

        for r in records:
            if '_pred' not in r:
                continue
            pred = r.pop('_pred')
            r.pop('_rule', None)
            result, mode = mix.finish(r, pred)
            r['result'] = result
            r['chosen'] = 'v7.1/' + mode
            r['movable'] = (mode == 'scratch/highlights')

        # C) Run V6 baseline on animations, Java vanilla, and non-16x16 sprites
        if legacy_tasks:
            self.base_engine.process(legacy_tasks)
            for r in legacy_tasks:
                r['chosen'] = 'v6/' + r.get('chosen', 'base')
                r['movable'] = False

def export_hybrid(home, v8_src, v7_cands_src, source_pack, gtnh_input=None, v7_meta_path=None, verify_hashes=True):
    home = Path(home)
    source_pack = Path(source_pack)
    gtnh_input = Path(gtnh_input) if gtnh_input else None

    last = home / 'PixelLiftV5' / 'last.json'
    if last.is_file():
        try:
            sha = ex.read(last)['release']['sha256']
            if ex.digest(source_pack) != sha:
                raise ValueError('所选 Modernity 主包与原 V5 记录不一致，请提供原始 16x Modernity 29x ZIP（勿选旧成品）。')
        except (KeyError, ValueError, TypeError) as e:
            if '不一致' in str(e):
                raise

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = True
        print('GPU:', torch.cuda.get_device_name(), flush=True)
    else:
        print('设备: CPU（建议使用 GPU 运行时加速）', flush=True)

    v7_meta = load_v7_meta(v7_meta_path)
    tag = ex.digest(source_pack)[:12] + '-' + (ex.digest(gtnh_input)[:16] if gtnh_input else 'modernity-only')
    folder = home / 'PixelLiftFinal' / f'V8.1-V7.1-{V81_RUN[:8]}' / tag
    folder.mkdir(parents=True, exist_ok=True)
    print('输出工作目录:', folder, flush=True)

    ex.KEY = f'V8.1-V7.1-{V81_RUN[:8]}'
    with (folder / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有相同的混搭导出任务在运行，请勿重复启动。')
        engine = Hybrid8171(v8_src, v7_cands_src, device, v7_meta=v7_meta, verify_hashes=verify_hashes)
        print('权重校验通过: 物品=V8.1, 方块=V7.1, 动画/原版=V6, UI=最近邻2x', flush=True)
        game = ex.run_pack(source_pack, gtnh_input, engine, folder)
        # Rename output ZIP cleanly to Modernity-GTNH-V8.1-V7.1-2x.zip
        final_pack = folder / f'Modernity-GTNH-V8.1-V7.1-2x-{V81_RUN[:8]}.zip'
        if game != final_pack:
            game.replace(final_pack)
            game = final_pack
        del engine
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        report = folder / f'V8.1-V7.1-coverage-report-{V81_RUN[:8]}.zip'
        with zipfile.ZipFile(report, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(folder.iterdir()):
                if p.suffix in ('.csv', '.json'):
                    z.write(p, p.name)
        print(f'完整游戏材质包生成成功: {game.name} ({game.stat().st_size / 1048576:.1f} MiB)', flush=True)
        print(f'覆盖与路由报告: {report.name}', flush=True)
        print('HYBRID_GAME ' + str(game), flush=True)
        return game

if __name__ == '__main__':
    home = Path(sys.argv[1])
    v8_src = Path(sys.argv[2])
    v7_cands = Path(sys.argv[3])
    src_pack = Path(sys.argv[4])
    gtnh_in = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    v7_meta = Path(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else None
    export_hybrid(home, v8_src, v7_cands, src_pack, gtnh_in, v7_meta)
