"""Read-only P0 check. Run from the archive root with Python 3.10+ and Pillow."""
import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

EXPECTED = 'd0a1b489da2c8736d4dd7707fbf3dcb5ca0780cfc6bbe1340ed46b6f8c22bddd'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(name):
    return re.sub(r'/textures/(block|item)s/', r'/textures/\1/', name)


def audit(archive):
    digest = sha(archive)
    if digest != EXPECTED:
        raise ValueError('Unexpected GTNH input SHA-256')
    weights = {}
    for line in Path('weights/SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        want, _, _, path = line.split(maxsplit=3)
        weights[path] = sha(Path(path))
        if weights[path] != want:
            raise ValueError(path)
    v7 = json.loads(Path('reports/v7/validation.json').read_text(encoding='utf-8'))
    candidates = {}
    for group in ('gt5-block', 'new-block'):
        for tag in ('transfer', 'scratch'):
            ref = v7[group][tag]
            name = f'{group}/{tag}/best.pt'
            candidates[name] = dict(mode=ref['mode'], sha256=ref['sha256'],
                                     in_manifest=ref['sha256'] in weights.values())
    with ZipFile(archive) as z:
        names = set(z.namelist())
        if len(names) != len(z.infolist()) or z.testzip() is not None:
            raise ValueError('Duplicate path or bad CRC')
        src = json.loads(z.read('sources.json'))
        png = {n for n in names if n.lower().endswith('.png')}
        meta = {n for n in names if n.endswith('.png.mcmeta') or n.endswith('.PNG.mcmeta')}
        if set(src['files']) != png:
            raise ValueError('PNG and source inventory differ')
        counts = Counter()
        pixels = set()
        bad = {}
        invalid_meta = []
        by_path = defaultdict(list)
        for n in sorted(png):
            by_path[canonical(n)].append(n)
            anim = False
            if n + '.mcmeta' in meta:
                try:
                    obj = json.loads(z.read(n + '.mcmeta').decode('utf-8-sig'))
                    if not isinstance(obj, dict):
                        raise ValueError
                    anim = 'animation' in obj
                except ValueError:
                    invalid_meta.append(n)
            try:
                with Image.open(io.BytesIO(z.read(n))) as image:
                    x = image.convert('RGBA')
            except (OSError, ValueError) as exc:
                bad[n] = str(exc)
                continue
            counts['decoded'] += 1
            counts['animation_key'] += int(anim)
            if x.size != (16, 16):
                continue
            counts['16x16'] += 1
            if anim or n in invalid_meta or not x.getbbox():
                continue
            counts['visible_16x16_no_animation_key'] += 1
            pixels.add(hashlib.sha256(x.tobytes()).hexdigest())
            match = re.search(r'/textures/(blocks?|items?)/', n, re.I)
            category = match[1].lower().rstrip('s') if match else 'other'
            counts['visible_16x16_' + category] += 1
        examples = []
        for path in sorted(Path('reports/v8.1').glob('*-test.txt')):
            for name in path.read_text(encoding='utf-8-sig').splitlines():
                if name:
                    examples.append(dict(example=name, exact=name in png,
                                         possible_paths=by_path[canonical(name)]))
        return dict(release='gtnh-input-v1', sha256=digest, bytes=archive.stat().st_size,
                    zip_entries=len(names), crc_ok=True, weights=weights,
                    v7_block_dependencies=candidates, png=len(png), metadata=len(meta),
                    orphan_metadata=sorted(n for n in meta if n[:-7] not in png),
                    input_jars=len(src['inputJars']), source_duplicate_records=len(src['duplicates']),
                    source_errors=src['errors'], bad_png=bad, invalid_metadata=invalid_meta,
                    counts=counts, unique_visible_16x16_rgba=len(pixels),
                    v81_path_examples=examples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), ensure_ascii=False, sort_keys=True, indent=2))
