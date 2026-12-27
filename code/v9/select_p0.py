"""Select P0 cases by input only. Requires the CSV from freeze_p0.py."""
import argparse
import io
from zipfile import ZipFile

from PIL import Image
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_gtnh import sha

# Strict path cues within block directories. Evaluate in this order.
GROUPS = {
    'casing': r'casing|machine[_-]?hull',
    'panel': r'panel|frame|border',
    'pipe': r'pipe|cable|conduit|wire[_.]',
    'brick': r'brick|grid',
    'ore': r'(?:^|[/_])ore(?!berr|chid)|ore[.]png$|metalblock|block(?:iron|copper|gold|steel|tin|silver)',
    'nature': r'leaves|leaf|sapling|flower|grass|bark|log[_./]|mushroom|fern',
}
SOURCES = ('GTNH', 'Modernity')


def rank(r):
    return hashlib.sha256(('PixelLift/P0/1/' + r['path']).encode()).digest()


def classify(r):
    path = r['path'].lower()
    if r['action'] in ('ui_2x', 'symbol_2x') and 8 <= min(
        int(r['height']), int(r['width'])
    ) and max(int(r['height']), int(r['width'])) <= 256:
        return 'ui'
    if r['action'] != 'model' or r['width'] != '16':
        return None
    if not re.search(r'/textures/(blocks?|items?)/', path):
        return None
    if r['animated'] == '1' and 2 <= int(r['frames']) <= 64 and int(r['height']) == 16*int(r['frames']):
        return 'animation'
    if not r['family'] or r['route'].startswith('java-'):
        return None
    name = path.split('/')[-1]
    if 'overlay' in name:
        return 'overlay'
    if r['route'].endswith('-item'):
        if 'ingot' in name and not re.search('hot|double|triple|quad|quint|mold|cast|block|dust|mini|nugget|shape|form|plate', name):
            return 'ingot'
        return None
    if name in ('default.png', 'original.png', 'itembox.png', 'basic.png'):
        return None
    if re.search(r'core[.]png$|ladder|oreberr|orechid|/crops/|mask|glow|overlay|/ctm/|_ctm|placeholder|unused|broken|particl', path):
        return None
    tail = re.split(r'/textures/blocks?/', path)[-1]
    for label, regex in GROUPS.items():
        if re.search(regex, tail):
            return label


def select(rows):
    pool = defaultdict(list)
    for r in rows:
        label = classify(r)
        if label:
            pool[label, r['source']].append(r)
    chosen = []
    seen_rgba, seen_family = set(), set()
    for group in [*GROUPS, 'ingot', 'overlay', 'ui', 'animation']:
        target = 12 if group in GROUPS else 6
        start = len(chosen)
        for source in SOURCES:
            required = target//2 if source == 'GTNH' else target-(len(chosen)-start)
            mods = Counter()
            count = 0
            options = sorted(pool[group, source], key=rank)
            if group == 'ingot':
                # Include known same-pattern variants in each source, chosen from LR alone.
                pattern = r'/(?:itemIngot(?:Bronze|Silver|Tin)|(?:Cobaltum|Magnesium)Ingot)[.]png$'
                options.sort(key=lambda r: not re.search(pattern, r['path']))
            if group == 'ui' and source == 'Modernity':
                options.sort(key=lambda r: not r['path'].endswith('/gui/container/inventory.png'))
            for cap in ([required] if group == 'ingot' else [1, 2, required]):
                for r in options:
                    mod = r['path'].split('/')[1]
                    if mods[mod] >= cap or r['input_rgba'] in seen_rgba:
                        continue
                    if r['family'] and r['family'] in seen_family and group != 'ingot':
                        continue
                    chosen.append(dict(case=f'P0-{len(chosen)+1:03}', group=group, **r))
                    seen_rgba.add(r['input_rgba'])
                    seen_family.add(r['family'])
                    mods[mod] += 1
                    count += 1
                    if count == required:
                        break
                if count == required:
                    break
            if count != required and source == 'Modernity':
                raise ValueError((group, source, count, required))
    return chosen


def ingot_check(chosen, archive):
    # Test only equality of colour partitions, never require equal palettes.
    result = defaultdict(list)
    with ZipFile(archive) as pack:
        for r in chosen:
            if r['group'] != 'ingot':
                continue
            raw = pack.read(r['path'])
            if hashlib.sha256(raw).hexdigest() != r['output_sha256']:
                raise ValueError(r['path'])
            with Image.open(io.BytesIO(raw)) as im:
                data = im.convert('RGBA').tobytes()
            labels = {}
            pattern = []
            for i in range(0, len(data), 4):
                px = data[i:i+4] if data[i+3] else b''
                pattern.append(labels.setdefault(px, len(labels)))
            key = hashlib.sha256(json.dumps(pattern).encode() + data[3::4]).hexdigest()
            result[r['family']].append((r['case'], key))
    return [dict(cases=[case for case, _ in items],
                 output_partitions=len(set(key for _, key in items)))
            for items in result.values() if len(items) > 1]


def main(dest, packs):
    report = json.loads((dest / 'baseline.json').read_text(encoding='utf-8'))
    if sha(dest / 'index.csv') != report['index_sha256']:
        raise ValueError('Index changed')
    if report['nn_mismatch'] or report['unexpected_alpha'] or report['unreadable'] != [
        'assets/dreamcraft/textures/blocks/blockPixieDust.png'
    ]:
        raise ValueError('Check audit exceptions before freezing')
    with (dest / 'index.csv').open(encoding='utf-8', newline='') as f:
        chosen = select(csv.DictReader(f))
    with (dest / 'cases.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(chosen[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(chosen)
    groups = {}
    for group in sorted({r['group'] for r in chosen}):
        cases = [r for r in chosen if r['group'] == group]
        groups[group] = dict(n=len(cases), sources=Counter(r['source'] for r in cases),
                             changed_vs_nn=sum(int(r['changed']) > 0 for r in cases),
                             changed_alpha=sum(int(r['alpha_delta']) > 0 for r in cases))
    pack = packs / 'Modernity-GTNH-V8.1-V7.1-2x-c54c2ca0.zip'
    summary = dict(ingot_families=ingot_check(chosen, pack), groups=groups, cases_sha256=sha(dest / 'cases.csv'),
                   n=len(chosen), routes=Counter(r['inferred'] for r in chosen))
    (dest / 'cases.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest', type=Path)
    parser.add_argument('packs', type=Path)
    args = parser.parse_args()
    main(args.dest, args.packs)
