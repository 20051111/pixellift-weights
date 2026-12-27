"""Quantify collisions between Modernity and GTNH before using the old baseline."""
import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from audit_gtnh import sha


def pixels(raw):
    with Image.open(io.BytesIO(raw)) as img:
        return img.size, img.convert('RGBA').tobytes()


def compare(main, extra):
    counts = Counter()
    for name in sorted(set(main.namelist()) & set(extra.namelist())):
        if not name.lower().endswith('.png'):
            continue
        a, b = main.read(name), extra.read(name)
        if a == b:
            label = 'same_bytes'
        else:
            size_a, x = pixels(a)
            size_b, y = pixels(b)
            if size_a != size_b:
                label = 'different_size'
            elif x == y:
                label = 'same_rgba_only'
            else:
                label = 'different_rgba'
        side = name + '.mcmeta'
        meta = [z.read(side) if side in z.NameToInfo else None for z in (main, extra)]
        counts[label] += 1
        counts['different_metadata'] += int(meta[0] != meta[1])
        counts['same_rgba_and_metadata'] += int(label.startswith('same_') and meta[0] == meta[1])
        counts['total'] += 1
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    baseline = json.loads((args.dest / 'baseline.json').read_text(encoding='utf-8'))
    paths = [args.packs / name for name in ('Modernity-29x-2d265ed.zip', 'PixelLift-GTNH-input.zip')]
    for p in paths:
        if sha(p) != baseline['sha256'][p.name]:
            raise ValueError(p)
    with ZipFile(paths[0]) as m, ZipFile(paths[1]) as g:
        data = compare(m, g)
    if data['total'] != baseline['gtnh_path_resolution']['Modernity']:
        raise ValueError('Inconsistent overlap')
    (args.dest / 'overlap.json').write_text(json.dumps(data, indent=2, sort_keys=True)+'\n', encoding='utf-8')
