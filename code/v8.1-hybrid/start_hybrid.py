"""Colab launcher for PixelLift V8.1 + V7.1 Hybrid Exporter."""
import sys, os, json, shutil, signal, zipfile, subprocess
from pathlib import Path
from google.colab import files
from IPython.display import display

PKG = Path(__file__).resolve().parent
HOME = Path('/content')
WORK = HOME / 'PixelLiftFinal'
CODE = WORK / 'workcode'
WORK.mkdir(parents=True, exist_ok=True)

V81_KEY = 'c54c2ca01d2188ba'
V7_KEY = '3bb7a90925197c86'
NEEDED_PY = ['pixel_edges.py', 'model_v4.py', 'net7.py']

def ask_upload(msg):
    print(msg, flush=True)
    up = files.upload()
    if len(up) != 1:
        raise ValueError('一次请选择一个文件')
    return Path(next(iter(up))).resolve()

def find_first(candidates):
    for p in candidates:
        p = Path(p)
        if p.exists():
            return p
    return None

def locate_inputs():
    v8_run = HOME / 'PixelLiftV8' / 'runs' / V81_KEY
    v7_run = HOME / 'PixelLiftV7' / 'runs' / V7_KEY
    v8_zip_name = f'V8-model-{V81_KEY}.zip'
    v7_zip_name = f'V7-candidates-{V7_KEY}.zip'

    # 1) V8.1 weights (contains baseline.pt + V8.1 item candidates + legacy code)
    if (v8_run / 'baseline.pt').is_file() and (v8_run / 'new-item' / 'candidate.pt').is_file() and (v8_run / 'gt5-item' / 'candidate.pt').is_file():
        v8_src = v8_run
    else:
        v8_src = find_first([v8_run / v8_zip_name, HOME / v8_zip_name, WORK / v8_zip_name])
        if not v8_src:
            v8_src = ask_upload(f'未在当前运行时找到 V8.1 权重，请上传本地的 {v8_zip_name}')

    # 2) V7 block candidates (gt5-block & new-block transfer/scratch)
    has_v7_dir = all((v7_run / g / s / 'best.pt').is_file() for g in ('gt5-block', 'new-block') for s in ('transfer', 'scratch'))
    if has_v7_dir:
        v7_cands = v7_run
    else:
        v7_cands = find_first([v7_run / v7_zip_name, HOME / v7_zip_name, WORK / v7_zip_name])
        if not v7_cands:
            v7_cands = ask_upload(f'未在当前运行时找到 V7 候选权重，请上传本地的 {v7_zip_name}')

    # 3) Optional V7 validation.json (auto-detected if present)
    v7_meta = find_first([
        v7_run / 'validation.json',
        HOME / 'PixelLiftV8' / 'workcode' / 'validation.json',
    ])

    # 4) Original Modernity 29x 16x pack
    source = find_first([HOME / 'PixelLiftV5' / 'github' / 'release.zip', HOME / 'Modernity-29x-2d265ed.zip'])
    if not source:
        source = ask_upload('请上传原始 16x Modernity-29x-*.zip（请勿上传 V5 成品）')

    # 5) Optional GTNH original textures pack (PixelLift-GTNH-input.zip)
    gtnh_in = ''
    use_gtnh = bool(globals().get('USE_GTNH_FALLBACK', True))
    if use_gtnh:
        gp = find_first([HOME / 'PixelLift-GTNH-input.zip', WORK / 'PixelLift-GTNH-input.zip'])
        if not gp:
            gp = ask_upload('请上传用 PixelLift-GTNH.html 提取的 PixelLift-GTNH-input.zip（如果只想导出 Modernity 主包，把第一行 USE_GTNH_FALLBACK 改为 False 即可）')
        gtnh_in = str(gp)
    else:
        print('已关闭 GTNH 原版补图，仅导出 Modernity 主包。', flush=True)

    return v8_src, v7_cands, source, gtnh_in, (str(v7_meta) if v7_meta else '')

def prepare_code(v8_src):
    CODE.mkdir(parents=True, exist_ok=True)
    for p in PKG.iterdir():
        if p.suffix in ('.py', '.md'):
            shutil.copyfile(p, CODE / p.name)

    # Locate legacy helper modules (pixel_edges.py, model_v4.py, net7.py)
    search_dirs = [
        CODE,
        HOME / 'PixelLiftV8' / 'workcode',
        HOME / 'PixelLiftV5' / 'code',
    ]
    if (HOME / 'PixelLiftV7').is_dir():
        search_dirs.extend(p.parent for p in sorted((HOME / 'PixelLiftV7').glob('*/net7.py')))

    # Also extract from V8-model-*.zip if v8_src is a zip!
    if Path(v8_src).is_file() and zipfile.is_zipfile(v8_src):
        with zipfile.ZipFile(v8_src) as z:
            for n in NEEDED_PY:
                for cand in (n, 'code/' + n):
                    if cand in z.NameToInfo and not (CODE / n).is_file():
                        (CODE / n).write_bytes(z.read(cand))

    for n in NEEDED_PY:
        if not (CODE / n).is_file():
            src = find_first([d / n for d in search_dirs])
            if not src:
                raise FileNotFoundError(f'缺少基础模块 {n}，请确认 V8-model-{V81_KEY}.zip 完整或在原 Colab 运行。')
            shutil.copyfile(src, CODE / n)

def dl(path):
    print('准备下载:', path, flush=True)
    try:
        files.download(str(path))
    except Exception as ex:
        print('浏览器未自动下载，请从 Colab 左侧文件栏手动下载:', path, ex)

def show_buttons(items):
    try:
        import ipywidgets as ui
        btns = []
        for label, p in items.items():
            b = ui.Button(description=label, layout=ui.Layout(width='190px'))
            b.on_click(lambda _, q=p: dl(q))
            btns.append(b)
        display(ui.HBox(btns))
    except Exception:
        pass

def main():
    v8_src, v7_cands, source, gtnh_in, v7_meta = locate_inputs()
    prepare_code(v8_src)
    print('输入核对完成:', flush=True)
    print('  V8.1 物品权重:', v8_src, flush=True)
    print('  V7   方块权重:', v7_cands, flush=True)
    print('  Modernity原包:', source, flush=True)
    print('  GTNH 补图包  :', gtnh_in or '(未启用)', flush=True)

    log = WORK / 'hybrid_export.log'
    args = [sys.executable, '-u', str(CODE / 'hybrid_export.py'), str(HOME), str(v8_src), str(v7_cands), str(source), gtnh_in, v7_meta]
    result = None
    with log.open('a', encoding='utf-8') as f:
        proc = subprocess.Popen(args, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                f.write(line)
                f.flush()
                if line.startswith('HYBRID_GAME '):
                    result = Path(line.split(' ', 1)[1].strip())
            if proc.wait() != 0 or result is None or not result.is_file():
                raise RuntimeError('导出中断或失败，已完成的分片已保留，可直接重跑本单元格续跑。')
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()

    report = result.parent / f'V8.1-V7.1-coverage-report-{V81_KEY[:8]}.zip'
    if globals().get('SAVE_TO_DRIVE', False):
        from google.colab import drive
        drive.mount('/content/drive')
        dst_dir = Path('/content/drive/MyDrive/PixelLiftFinal')
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result, dst_dir / result.name)
        if report.is_file():
            shutil.copyfile(report, dst_dir / report.name)
        print('已同步保存到 Google 云盘:', dst_dir / result.name, flush=True)

    dl(result)
    items = {'重新下载完整游戏包': result}
    if report.is_file():
        items['下载覆盖与路由报告'] = report
    show_buttons(items)

main()
