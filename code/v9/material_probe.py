"""Input-only inventory of colour links. No training or runtime tints."""
import argparse
import csv
import io
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from audit_gtnh import sha


def probe(packs, dest):
    report = json.loads((dest / 'baseline.json').read_text(encoding='utf-8'))
    if sha(dest / 'index.csv') != report['index_sha256']:
        raise ValueError('Index mismatch')
    groups = defaultdict(dict)
    with (dest / 'index.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if not r['family']:
                continue
            gt = re.fullmatch(r'assets/gregtech/textures/items/materialicons/(.+)/(ingot|plate|stick|dust)[.]png', r['path'])
            ic = re.fullmatch(r'assets/ic2/textures/items/resources/item(Ingot|Plate|Dust)(Bronze|Copper|Tin)[.]png', r['path'])
            if gt:
                groups['GT/' + gt[1]][gt[2]] = r
            if ic:
                groups['IC2/' + ic[2]][ic[1].lower()] = r
    result = {}
    with ZipFile(packs / 'Modernity-29x-2d265ed.zip') as m, ZipFile(packs / 'PixelLift-GTNH-input.zip') as g:
        for key, rows in sorted(groups.items()):
            if len(rows) != (3 if key.startswith('IC2/') else 4):
                continue
            palettes = {}
            for form, r in rows.items():
                z = m if r['source'] == 'Modernity' else g
                raw = z.read(r['path'])
                with Image.open(io.BytesIO(raw)) as im:
                    x = im.convert('RGBA')
                    if hashlib.sha256(x.tobytes()).hexdigest() != r['input_rgba']:
                        raise ValueError(r['path'])
                    palettes[form] = {rgb[:3] for _, rgb in x.getcolors(256) if rgb[3]}
            union = set.union(*palettes.values())
            result[key] = dict(forms={name: len(v) for name, v in palettes.items()},
                               sources=sorted({r['source'] for r in rows.values()}),
                               shared_rgb=len(set.intersection(*palettes.values())),
                               union_rgb=len(union), grayscale=all(a == b == c for a,b,c in union))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    data = probe(args.packs, args.dest)
    (args.dest / 'material-probe.json').write_text(json.dumps(data, indent=2, sort_keys=True)+'\n', encoding='utf-8')
