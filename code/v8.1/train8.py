from pathlib import Path
import sys, json, hashlib, time, zipfile, os, io, fcntl, gc, csv, random, re
import numpy as np
import torch
from PIL import Image, ImageDraw
from data8 import GROUPS, digest, data, load_data
from stage import source_record, read, save, load, dump, archive, asnet, lane, backup
from eval8 import previous, probes, drift, measure, infer, order, placement, metrics, straight
from score7 import panel
from sr_v2 import Data
import export8, clean8

HERE = Path(__file__).resolve().parent

FOCUS_TEXTURES = ['assets/' + p + '.png' for p in (
    'appliedenergistics2/textures/blocks/BlockMolecularAssembler',
    'appliedenergistics2/textures/blocks/controller/BlockController_Red',
    'tinker/textures/items/parts/ardite_hammer_head',
    'forestry/textures/items/triggers/lowSoil',
    'appliedenergistics2/textures/blocks/interface/BlockInterfaceAlternate_White',
    'natura/textures/blocks/ghostwood_planks',
    'emt/textures/items/armor/armor_quantum_chest',
    'witchery/textures/blocks/log_alder_top',
    'sciencenotleisure/textures/blocks/honey_still',
    'miscutils/textures/blocks/SwirlBigBlue',
    'ic2/textures/blocks/cf/blockWall.red',
)]

def data_check(ds, refs):
    counts = {g: {s: len(ds[g, s]) for s in ['train', 'val', 'test']} for g in GROUPS}
    if min(min(a.values()) for a in counts.values()) < 1:
        raise ValueError('数据分组缺失')
    if refs and counts != refs:
        raise ValueError('数据数量不匹配 ' + str(counts))
    return counts

def make_refs(g, ds, diag, device, cfg, base, seeds, meta):
    val = data(ds[g, 'val'], device)
    probe = probes(g, diag, cfg, device, cfg['seed'] * 11 + GROUPS.index(g))
    old = previous(g, val, base, seeds, meta)
    refs = {k: measure(p, val) for k, p in old.items()}
    refs['V6'].update(drift(None, probe, base[g]))
    return val, probe, refs

def choose_stage(out, stats):
    lock = out / 'screen.json'
    if lock.exists():
        return read(lock)
    win = {g: min(stats[g], key=lambda k: order(stats[g][k])) for g in GROUPS}
    dump(lock, win)
    return win

@torch.no_grad()
def test(out, ds, selected, base, seeds, meta, device, cfg):
    report = {}
    with (out / 'test.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'path', 'version', 'mae', 'alpha', 'edge', 'placement'])
        for i, g in enumerate(GROUPS):
            d = data(ds[g, 'test'], device)
            old = previous(g, d, base, seeds, meta)
            rec = selected[g]
            v8 = asnet(load(out / g / 'candidate.pt'), device).eval()
            imgs = infer(v8, d)
            cand = imgs[rec['mode']]
            ref = old['V6']
            series = {'Nearest': d.nearest, **old, 'V8-trial': cand, 'Selected': cand if rec['use'] else ref}
            row = {'n': len(d.names), 'selected': 'V8' if rec['use'] else 'V6'}
            for k, p in series.items():
                values = measure(p, d)
                row[k] = values
                scores = torch.cat([metrics(p, d.y)[:, :3], placement(p, d.y)[:, None]], 1).cpu().tolist()
                w.writerows((g, n, k, *v) for n, v in zip(d.names, scores))
            probe = probes(g, {g: []}, cfg, device, cfg['seed'] * 911 + i)
            row['stress_V8'] = drift(v8, probe)
            row['stress_V6'] = drift(None, probe, base[g])
            q = probe[0][0]
            row['stress_V8']['placement'] = float(placement(infer(v8, q)[rec['mode']], q.y).mean())
            row['stress_V6']['placement'] = float(placement(previous(g, q, base, {}, meta)['V6'], q.y).mean())
            panel(out / (g + '-test.png'), d, {**series, 'Target': d.y})
            report[g] = row
            print('测试', g, '入选', row['selected'], 'MAE V6/V8:', round(row['V6']['mae'], 3), '/', round(row['V8-trial']['mae'], 3),
                  '排布 V6/V8:', round(row['V6']['placement'], 3), '/', round(row['V8-trial']['placement'], 3), flush=True)
    dump(out / 'test.json', report)
    return report

@torch.no_grad()
def review_modernity(out, selected, base, seeds, meta, device, home):
    source = home / 'PixelLiftV5' / 'github' / 'release.zip'
    if not source.is_file():
        print('未找到原版 Modernity 缓存，跳过真实材质预览（不影响训练报告）', flush=True)
        return
    extra_path = home / 'PixelLift-GTNH-input.zip'
    extra_zip = zipfile.ZipFile(extra_path) if extra_path.is_file() else None
    try:
        with zipfile.ZipFile(source) as main:
            origins, _ = export8.merge(main, extra_zip)
            def raw(n):
                z = main if origins[n] == 'Modernity' else extra_zip
                return z.read(n)
            rows = []
            used = set()
            def take(n, auto=False):
                if n in used or n not in origins:
                    return False
                used.add(n)
                try:
                    x = export8.arr(raw(n))
                    if x.shape[:2] != (16, 16) or not x[:, :, 3].any():
                        return False
                    r = export8.plan(n, x, raw(n + '.mcmeta') if n + '.mcmeta' in origins else None)
                    if r['action'] != 'model' or r['key'] not in GROUPS or r['anim']:
                        return False
                    if auto and (x[:, :, 3] > 0).sum() < 12:
                        return False
                    r['origin'] = origins[n]
                    rows.append(r)
                    return True
                except Exception:
                    return False
            for name in FOCUS_TEXTURES:
                alt = name.replace('/blocks/', '/block/').replace('/items/', '/item/')
                for cand in (name, alt):
                    if take(cand):
                        break
            pool = [n for n in sorted(origins) if re.match(r'^assets/[^/]+/textures/(blocks?|items?)/.+[.]png$', n, re.I) and export8.policy(n) == 'model']
            random.Random(712).shuffle(pool)
            for origin, num in [('Modernity', 3), ('GTNH', 1)]:
                if origin == 'GTNH' and extra_zip is None:
                    continue
                for g in GROUPS:
                    got = 0
                    for n in [p for p in pool if origins[p] == origin and export8.route(p) == g][:120]:
                        if take(n, True):
                            got += 1
                        if got >= num:
                            break
            if not rows:
                return
            for i, r in enumerate(rows, 1):
                r['id'] = i
            tiles = {}
            for g in GROUPS:
                rr = [r for r in rows if r['key'] == g]
                if not rr:
                    continue
                d = Data([(r['name'], r['x'], export8.nn2(r['x'])) for r in rr], device)
                old = previous(g, d, base, seeds, meta)
                v6_arr = straight(old['V6'])
                v71_arr = straight(old['V71']) if 'V71' in old else None
                v8 = asnet(load(out / g / 'candidate.pt'), device).eval()
                v8_arr = straight(infer(v8, d)[selected[g]['mode']])
                for idx, r in enumerate(rr):
                    nn = export8.nn2(r['x'])
                    v6 = v6_arr[idx]
                    v71 = v71_arr[idx] if v71_arr is not None else v6
                    y = v8_arr[idx]
                    sel_img = y if selected[g]['use'] else v6
                    tiles[r['id']] = [nn, v6, v71, y, sel_img]
            audit = []
            with zipfile.ZipFile(out / 'review-pixels.zip', 'w', zipfile.ZIP_DEFLATED) as rawz:
                for r in rows:
                    i = r['id']
                    nn, _, _, y, _ = tiles[i]
                    a = nn[:, :, 3] > 0
                    b = y[:, :, 3] > 0
                    pal_fn = lambda img: set(map(tuple, img[img[:, :, 3] > 0, :3].tolist()))
                    if pal_fn(y) - pal_fn(nn):
                        raise RuntimeError('发现原调色板外颜色 ' + r['name'])
                    audit.append(dict(
                        id=i, name=r['name'], origin=r['origin'], route=r['key'],
                        trial_alpha_add=int((b & ~a).sum()), trial_alpha_remove=int((a & ~b).sum()),
                        trial_colours=len(pal_fn(y)), original_colours=len(pal_fn(nn)),
                        changed=int(np.any(y != nn, 2)[a | b].sum()),
                        selected='V8' if selected[r['key']]['use'] else 'V6',
                    ))
                    for k, p in zip(['Nearest', 'V6', 'V71', 'V8-trial', 'Selected'], tiles[i]):
                        rawz.writestr(f'{i:02}/{k}.png', export8.encode(p))
            dump(out / 'review.json', audit)
            labels = ['Nearest', 'V6', 'V7.1', 'V8 trial', 'Selected']
            for start in range(0, len(rows), 6):
                block = rows[start:start + 6]
                canvas = Image.new('RGB', (960, 46 + len(block) * 150), '#14232e')
                pen = ImageDraw.Draw(canvas)
                for j, lbl in enumerate(labels):
                    pen.text((235 + j * 143, 13), lbl, fill='#90ead4')
                for k, r in enumerate(block):
                    i = r['id']
                    t = 46 + k * 150
                    pen.text((12, t + 14), '%02d  %s / %s' % (i, r['origin'], r['key']), fill='#90ead4')
                    pen.text((12, t + 44), Path(r['name']).name[:30], fill='white')
                    pen.text((12, t + 74), audit[i - 1]['selected'] + ' selected', fill='#b3cada')
                    for j, p in enumerate(tiles[i]):
                        left = 235 + j * 143
                        pic = Image.fromarray(p).resize((128, 128), Image.Resampling.NEAREST)
                        pen.rectangle((left, t, left + 127, t + 127), fill='#4b5b6b')
                        canvas.paste(pic, (left, t), pic)
                canvas.save(out / f'review-{start // 6 + 1:02}.png')
            print('真实 Modernity 材质预览完成，共', len(rows), '张（零越界色校验通过）', flush=True)
    finally:
        if extra_zip is not None:
            extra_zip.close()

def pipeline(home, model, candidate_path, device, cfg, folder=HERE, mirror=None, audit_only=False):
    home = Path(home)
    folder = Path(folder)
    meta = read(folder / 'validation.json') if (folder / 'validation.json').is_file() else {}
    par = read(folder / 'model.json')
    base = source_record(model, 'routes.pt', par['weights_sha256'])
    seeds = {}
    if candidate_path and meta:
        for g in GROUPS:
            for tag in ['transfer', 'scratch']:
                seeds[g, tag] = source_record(candidate_path, f'{g}/{tag}/best.pt', meta[g][tag]['sha256'])
    tags = ['transfer', 'scratch'] if seeds else ['base']
    conf = dict(
        settings=cfg, init=tags, parent=par['key'],
        files={p.name: digest(p) for p in sorted(folder.iterdir()) if p.suffix in ('.json', '.py', '.csv')},
    )
    uid = hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()[:16]
    work = home / 'PixelLiftV8'

    if audit_only:
        audit_dir = work / 'audit' / uid
        audit_dir.mkdir(exist_ok=True, parents=True)
        print('V8 数据筛选模式，输出目录:', audit_dir, flush=True)
        ds, _, _ = load_data(home / 'PixelLiftV5' / 'github', work, audit_dir, folder)
        data_check(ds, read(folder / 'counts.json') if (folder / 'counts.json').exists() else None)
        _, summary, _ = clean8.audit_and_clean(ds, base, seeds, meta, device, cfg.get('clean', {}), audit_dir)
        audit_zip = audit_dir / f'V8-data-audit-{uid}.zip'
        archive(audit_zip, {
            p.name: p for p in sorted(audit_dir.iterdir())
            if p.is_file() and p.suffix in ('.png', '.csv', '.json', '.txt')
        })
        print('V8_AUDIT ' + str(audit_dir), flush=True)
        return audit_dir

    out = work / 'runs' / uid
    out.mkdir(exist_ok=True, parents=True)
    remote = Path(mirror) / uid if mirror else None
    print('V8 编号', uid, '权重起点', tags, '结果目录', out, flush=True)
    if (out / 'complete.json').exists():
        done = read(out / 'complete.json')
        if all((out / k).is_file() and digest(out / k) == v for k, v in done.items()):
            print('已完成，直接复用结果', flush=True)
            return out
    dump(out / 'settings.json', dict(**conf, torch=str(torch.__version__), device=str(device)))
    ds, added, diag = load_data(home / 'PixelLiftV5' / 'github', work, out, folder)
    counts = data_check(ds, read(folder / 'counts.json') if (folder / 'counts.json').exists() else None)
    dump(out / 'counts_raw.json', counts)

    # Automated two-way training-set cleaning (val & test untouched)
    ds, clean_summary, _ = clean8.audit_and_clean(ds, base, seeds, meta, device, cfg.get('clean', {}), out / 'audit')
    clean_counts = {g: {s: len(ds[g, s]) for s in ['train', 'val', 'test']} for g in GROUPS}
    dump(out / 'counts.json', clean_counts)
    print('清洗后训练配对', {g: clean_counts[g]['train'] for g in GROUPS}, '真实动画诊断帧对', {g: len(diag[g]) for g in GROUPS}, flush=True)

    refs = {}
    context = {}
    stats = {g: {} for g in GROUPS}
    for g in GROUPS:
        val, probe, ref = make_refs(g, ds, diag, device, cfg, base, seeds, meta)
        refs[g] = ref
        context[g] = (val, probe)
        print(g, '验证基线排布误差', {k: round(v['placement'], 3) for k, v in ref.items()}, flush=True)
    dump(out / 'baseline.json', refs)

    def run(g, tag, limit):
        val, probe = context[g]
        seed = cfg['seed'] + GROUPS.index(g) * 137 + tags.index(tag) * 31001
        init = seeds[g, tag] if seeds else base[g][0]
        row = lane(g, tag, init, ds[g, 'train'], added[g], val, probe, refs[g], device, cfg, seed, out, limit, remote)
        stats[g][tag] = row
        dump(out / 'validation.json', stats)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    for tag in tags:
        for g in GROUPS:
            run(g, tag, cfg['screen'])
    win = choose_stage(out, stats)
    print('第一阶段筛选完成，长训胜出起点:', win, flush=True)
    selected = {}
    for g in GROUPS:
        tag = win[g]
        run(g, tag, cfg['max_steps'])
        best = stats[g][tag]
        state = load(out / g / tag / 'latest.pt')
        if state['best'] != best:
            raise ValueError('最佳断点不匹配')
        save(out / g / 'candidate.pt', state['winner'])
        del state
        selected[g] = dict(
            tag=tag, step=best['step'], mode=best['mode'],
            use=bool(not best['reject'] and clean_counts[g]['val'] >= 25),
            reject=best['reject'], hash=digest(out / g / 'candidate.pt'),
        )
        dump(out / 'selection.json', selected)

    test_rows = test(out, ds, selected, base, seeds, meta, device, cfg)
    review_modernity(out, selected, base, seeds, meta, device, home)
    total = sum(v['n'] for v in test_rows.values())
    summary = dict(
        run=uid, n=total, initialization=tags,
        clean=dict(before=clean_summary['total_train_before'], dropped=clean_summary['total_train_dropped'], after=clean_summary['total_train_after']),
        selected={g: 'V8' if selected[g]['use'] else 'V6' for g in GROUPS},
    )
    eval_tags = ['V6', 'V71', 'V8-trial', 'Selected'] if seeds else ['V6', 'V8-trial', 'Selected']
    summary['weighted'] = {
        tag: {m: float(sum(v[tag][m] * v['n'] for v in test_rows.values()) / total)
              for m in ('mae', 'edge', 'placement', 'alpha', 'dots', 'gaps', 'extra_colours')}
        for tag in eval_tags
    }
    dump(out / 'summary.json', summary)
    modelpack = out / f'V8-model-{uid}.zip'
    report = out / f'V8-report-{uid}.zip'
    save(out / 'baseline.pt', base)
    archive(modelpack, {
        **{g + '/candidate.pt': out / g / 'candidate.pt' for g in GROUPS},
        **{n: out / n for n in ['summary.json', 'selection.json', 'settings.json', 'baseline.pt']},
        **{'code/' + p.name: p for p in sorted(folder.glob('*.py'))},
    })
    archive(report, {
        str(p.relative_to(out)): p for p in out.rglob('*')
        if (p.suffix in ('.json', '.csv', '.png', '.txt') and p.name != 'complete.json') or p.name == 'review-pixels.zip'
    })
    if remote:
        for p in (modelpack, report):
            backup(p, remote / p.name)
    dump(out / 'complete.json', {p.name: digest(p) for p in [modelpack, report]})
    print('=== V8 训练总结 ===', flush=True)
    for g in GROUPS:
        s = selected[g]
        print(f"  {g:10s} | 胜出:{s['tag']:8s} | 最佳步:{s['step']:5d} | 模式:{s['mode']:7s} | 自动验收:{'通过(V8)' if s['use'] else '保留V6 ' + str(s['reject'])}", flush=True)
    print('测试集加权均值:', json.dumps(summary['weighted'], ensure_ascii=False), flush=True)
    return out

if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('请在原 GPU 运行时中执行')
    home = Path('/content')
    work = home / 'PixelLiftV8'
    work.mkdir(exist_ok=True)
    mode = sys.argv[1]
    with (work / 'training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有 V8 任务在运行，请勿重复启动。')
        torch.set_num_threads(3)
        print('GPU', torch.cuda.get_device_name(), 'BF16', torch.cuda.is_bf16_supported(), flush=True)
        cfg = read(HERE / 'config.json')
        out = pipeline(
            home,
            Path(sys.argv[2]),
            Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None,
            torch.device('cuda'),
            cfg,
            mirror=Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None,
            audit_only=(mode == 'audit'),
        )
        if mode == 'train':
            print('V8_RESULT ' + str(out), flush=True)
