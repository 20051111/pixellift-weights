"""Audit pinned archives and reconstruct the P0 output index. No weights loaded."""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from audit_gtnh import sha

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / 'v8.1-hybrid'), str(CODE / 'v7')]
import export8 as ex
import mix

PACKS = {
    'Modernity-29x-2d265ed.zip': 'af8cc4dee95ff99650d329e353abf10431c2fcf6d780d1124291c01d65f2b908',
    'PixelLift-GTNH-input.zip': 'd0a1b489da2c8736d4dd7707fbf3dcb5ca0780cfc6bbe1340ed46b6f8c22bddd',
    'Modernity-GTNH-V8.1-V7.1-2x-c54c2ca0.zip': '2442ca877827424de4bcd9382f9d42410da628b68ee2785f2a1558611ea61615',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def branch(r):
    if r['action'] != 'model':
        return r['action']
    if r['anim'] or r['x'].shape[:2] != (16, 16) or r['key'].startswith('java-'):
        return 'V6'
    if not re.search(r'/textures/(blocks?|items?)/', r['name'], re.I):
        return 'V6'
    if r['key'].endswith('-item'):
        return 'V8.1'
    return 'V7.1/' + mix.pick(r)


def signature(x):
    # Equal pixel partitions up to recolouring. Ignore RGB under zero alpha.
    t = x.copy()
    t[t[:, :, 3] == 0] = 0
    labels = {}
    pixels = t.reshape(-1, 4).view('<u4').ravel().tolist()
    ids = bytes(labels.setdefault(p, len(labels)) for p in pixels)
    return digest(ids + t[:, :, 3].tobytes())


def audit(main, extra, out, dest):
    origins, status = ex.merge(main, extra)
    if ex.index(out) != set(origins):
        raise ValueError('Pack paths differ from exporter union')
    png = [n for n in origins if ex.ispng(n)]
    if png != [n for n in out.namelist() if ex.ispng(n)]:
        raise ValueError('Unexpected PNG order')
    src = {'GTNH': extra, 'Modernity': main}
    for n in origins:
        if not ex.ispng(n) and src[origins[n]].read(n) != out.read(n):
            raise ValueError('Changed non-PNG: ' + n)
    s = dict(sha256=PACKS, entries=len(origins), png=len(png),
             non_png_identical=len(origins)-len(png), origins=Counter(origins[n] for n in png),
             gtnh_path_resolution=Counter(status.values()), actions=Counter(), inferred_routes=Counter(),
             size=Counter(), changed_vs_nn=0, alpha_changed=0, metadata_animation=0,
             static16_model=Counter(), unreadable=[], unexpected_alpha=[], nn_mismatch=[])
    fields = ('path source route action inferred width height animated frames side_sha256 '
              'input_sha256 output_sha256 input_rgba family changed alpha_delta').split()
    with (dest / 'index.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(fields)
        for i, n in enumerate(png):
            if i % 10000 == 0:
                print(i, n, flush=True)
            origin = origins[n]
            a, b = src[origin].read(n), out.read(n)
            side = n + '.mcmeta'
            meta = src[origins[side]].read(side) if side in origins else None
            try:
                x = ex.arr(a)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                if a != b:
                    raise ValueError(n)
                s['unreadable'].append(n)
                writer.writerow([n, origin, '', 'keep_unreadable', 'keep_unreadable',
                                 '', '', '', '', digest(meta) if meta is not None else '',
                                 digest(a), digest(b), '', '', '', ''])
                continue
            r = ex.plan(n, x, meta)
            action, route = r['action'], branch(r)
            h, w = x.shape[:2]
            th, tw = r['tile']
            s['actions'][action] += 1
            s['inferred_routes'][route] += 1
            s['metadata_animation'] += int(r['anim'])
            changed = alpha = 0
            if action.startswith('keep'):
                if a != b:
                    raise ValueError('Changed protected asset: ' + n)
                s['size']['unchanged_bytes'] += 1
            else:
                with Image.open(io.BytesIO(b)) as im:
                    if im.format != 'PNG' or im.size != (2*w, 2*h):
                        raise ValueError('Unexpected size: ' + n)
                    y = np.array(im.convert('RGBA'))
                s['size']['double'] += 1
                for row in range(0, h, 128):
                    diff = ex.nn2(x[row:row+128]) != y[2*row:2*(row+128)]
                    changed += int(diff.any(axis=2).sum())
                    alpha += int(diff[:, :, 3].sum())
                if alpha and route not in ('V8.1', 'V7.1/glass'):
                    s['unexpected_alpha'].append(n)
                if changed and action != 'model':
                    s['nn_mismatch'].append(n)
                s['changed_vs_nn'] += int(changed > 0)
                s['alpha_changed'] += int(alpha > 0)
            family = ''
            if (h, w) == (16, 16) and not r['anim'] and action == 'model':
                s['static16_model'][origin] += 1
                family = signature(x)
            writer.writerow([n, origin, r['key'], action, route, w, h, int(r['anim']),
                             h*w//(th*tw), digest(meta) if meta is not None else '',
                             digest(a), digest(b), digest(x.tobytes()), family, changed, alpha])
    s['index_sha256'] = sha(dest / 'index.csv')
    (dest / 'baseline.json').write_text(json.dumps(s, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    paths = [args.packs / name for name in PACKS]
    for path in paths:
        if sha(path) != PACKS[path.name]:
            raise ValueError('Wrong archive: ' + path.name)
    args.dest.mkdir(exist_ok=True, parents=True)
    with ZipFile(paths[0]) as main, ZipFile(paths[1]) as extra, ZipFile(paths[2]) as out:
        for z in (main, extra, out):
            if z.testzip() is not None:
                raise ValueError(z.filename)
        audit(main, extra, out, args.dest)
