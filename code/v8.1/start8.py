"""Colab launcher for PixelLift V8 (audit / train / export). Never touches V5/V6/V7 files."""
import sys, os, json, shutil, signal, zipfile, hashlib, subprocess
from pathlib import Path
from google.colab import files
from IPython.display import display, Image

PKG = Path(__file__).resolve().parent
HOME = Path('/content')
WORK = HOME / 'PixelLiftV8'
CODE = WORK / 'workcode'
WORK.mkdir(parents=True, exist_ok=True)

V7_KEY = '3bb7a90925197c86'
V5_KEY = '9c46362e016aa92f'

NEEDED_PY = ['sr_v2.py', 'pixel_edges.py', 'model_v4.py', 'tint_v4.py', 'net7.py', 'score7.py']
NEEDED_DATA = ['pairs.csv', 'sources.json']
NEEDED_V7_META = ['model.json', 'validation.json', 'counts.json']

def ask_upload(msg):
    print(msg, flush=True)
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError('一次请选择一个文件')
    return Path(next(iter(uploaded))).resolve()

def find_file(name, search_dirs):
    for d in search_dirs:
        p = Path(d) / name
        if p.is_file():
            return p
    return None

def prepare_workcode():
    CODE.mkdir(parents=True, exist_ok=True)
    for p in PKG.iterdir():
        if p.suffix in ('.py', '.json', '.md'):
            shutil.copyfile(p, CODE / p.name)

    cfg_path = CODE / 'config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    clean = cfg.setdefault('clean', {})
    if 'CLEAN_ENABLE' in globals():
        clean['enable'] = bool(globals()['CLEAN_ENABLE'])
    if 'V7_TOP_PCT' in globals():
        clean['v7_top_pct'] = float(globals()['V7_TOP_PCT'])
    if 'STRUCT_BOTTOM_PCT' in globals():
        clean['struct_bottom_pct'] = float(globals()['STRUCT_BOTTOM_PCT'])
    if 'FILTER_COMBINE' in globals():
        clean['combine'] = str(globals()['FILTER_COMBINE'])
    if 'DROP_EXTRA' in globals():
        clean['drop_extra'] = list(globals()['DROP_EXTRA'])
    if 'KEEP_EXTRA' in globals():
        clean['keep_extra'] = list(globals()['KEEP_EXTRA'])
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')

    v7_code_dirs = [p.parent for p in sorted((HOME / 'PixelLiftV7').glob('*/net7.py'))] if (HOME / 'PixelLiftV7').is_dir() else []
    v7_run_dirs = [HOME / 'PixelLiftV7' / 'runs' / V7_KEY]
    if (HOME / 'PixelLiftV7' / 'runs').is_dir():
        v7_run_dirs.extend(p for p in sorted((HOME / 'PixelLiftV7' / 'runs').iterdir()) if p.is_dir() and p not in v7_run_dirs)
    v5_code_dirs = [HOME / 'PixelLiftV5' / 'code']
    v5_run_dirs = [HOME / 'PixelLiftV5' / 'runs' / V5_KEY]

    missing_code = [n for n in NEEDED_PY + NEEDED_DATA if not find_file(n, [CODE, *v7_code_dirs, *v5_code_dirs, *v5_run_dirs])]
    if missing_code:
        zpath = ask_upload('当前运行时缺少基础代码文件 ' + str(missing_code) + '，请上传 PixelLift-V7-Train.zip')
        with zipfile.ZipFile(zpath) as z:
            for n in NEEDED_PY + NEEDED_DATA:
                if n in z.NameToInfo:
                    (CODE / n).write_bytes(z.read(n))
    for n in NEEDED_PY + NEEDED_DATA:
        if not (CODE / n).is_file():
            src = find_file(n, [*v7_code_dirs, *v5_code_dirs, *v5_run_dirs])
            if not src:
                raise FileNotFoundError('未找到必需文件 ' + n)
            shutil.copyfile(src, CODE / n)

    missing_meta = [n for n in NEEDED_V7_META if not find_file(n, [CODE, *v7_run_dirs])]
    if missing_meta:
        zpath = ask_upload('未在当前运行时找到 V7 报告元数据，请上传 V7-report-' + V7_KEY + '.zip')
        with zipfile.ZipFile(zpath) as z:
            for n in NEEDED_V7_META:
                if n in z.NameToInfo:
                    (CODE / n).write_bytes(z.read(n))
    for n in NEEDED_V7_META:
        if not (CODE / n).is_file():
            src = find_file(n, v7_run_dirs)
            if src:
                shutil.copyfile(src, CODE / n)
    print('代码与元数据就绪:', CODE, flush=True)

def locate_v7_weights():
    run = HOME / 'PixelLiftV7' / 'runs' / V7_KEY
    mname = f'V7-model-{V7_KEY}.zip'
    cname = f'V7-candidates-{V7_KEY}.zip'
    if (run / 'routes.pt').is_file():
        model = run
    else:
        model = find_file(mname, [run, HOME, WORK]) or ask_upload('未找到 V7 基线权重，请上传 ' + mname)
    all_cands = all((run / g / s / 'best.pt').is_file()
                    for g in ['gt5-block', 'gt5-item', 'new-block', 'new-item'] for s in ['transfer', 'scratch'])
    if all_cands:
        cands = run
    else:
        cands = find_file(cname, [run, HOME, WORK]) or ask_upload('未找到 V7 候选权重，请上传 ' + cname)
    return model, cands

def run_sub(script, args, prefix):
    log = WORK / (Path(script).stem + '.log')
    result = None
    print('日志文件:', log, flush=True)
    with log.open('a', encoding='utf-8') as f:
        proc = subprocess.Popen(
            [sys.executable, '-u', str(CODE / script), *map(str, args)],
            cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                f.write(line)
                f.flush()
                if line.startswith(prefix):
                    result = Path(line[len(prefix):].strip())
            if proc.wait() != 0 or result is None:
                raise RuntimeError('运行中断或出错，请保留当前 L4 运行时并查看上方最后几行报错（重跑本单元格即可续跑）。')
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
    return result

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

def run_audit():
    prepare_workcode()
    model, cands = locate_v7_weights()
    audit_dir = run_sub('train8.py', ['audit', model, cands, ''], 'V8_AUDIT ')
    zpath = next(audit_dir.glob('V8-data-audit-*.zip'))
    print(f'筛查完成！已导出可疑样本拼图与清单: {zpath.name} ({zpath.stat().st_size / 1048576:.1f} MiB)')
    print('扫一眼下方拼图后，确认无误直接把第一行 MODE 改成 "train" 重跑本单元格即可自动剔除并开训。')
    dl(zpath)
    show_buttons({'下载数据筛查包 (拼图+清单)': zpath})
    for pic in sorted(audit_dir.glob('audit-worst-*.png'))[:5]:
        print(pic.name)
        display(Image(filename=str(pic)))

def run_train():
    prepare_workcode()
    model, cands = locate_v7_weights()
    mirror = ''
    if globals().get('BACKUP_TO_DRIVE', False):
        from google.colab import drive
        drive.mount('/content/drive')
        mirror = '/content/drive/MyDrive/PixelLiftV8'
        Path(mirror).mkdir(parents=True, exist_ok=True)
        print('已启用云盘断点同步:', mirror, flush=True)
    if shutil.disk_usage(WORK).free < 2 * 2 ** 30:
        print('提示: 当前可用磁盘空间不足 2 GiB，请留意容量。', flush=True)
    out = run_sub('train8.py', ['train', model, cands, mirror], 'V8_RESULT ')
    (WORK / 'latest_run.txt').write_text(str(out), encoding='utf-8')
    uid = out.name
    rep = out / f'V8-report-{uid}.zip'
    mod = out / f'V8-model-{uid}.zip'
    print(f'训练完成！报告: {rep.name} ({rep.stat().st_size / 1048576:.1f} MiB), 模型: {mod.name} ({mod.stat().st_size / 1048576:.1f} MiB)')
    dl(rep)
    show_buttons({'下载 V8 报告 (发给AI复核)': rep, '下载 V8 权重 (本地留存)': mod})
    for pic in sorted(list(out.glob('review-*.png')) + list(out.glob('*-test.png'))):
        print(pic.name)
        display(Image(filename=str(pic)))

def run_export():
    prepare_workcode()
    ptr = WORK / 'latest_run.txt'
    if ptr.is_file() and (Path(ptr.read_text().strip()) / 'baseline.pt').is_file():
        run_dir = Path(ptr.read_text().strip())
    else:
        zpath = ask_upload('请上传 V8-model-*.zip')
        run_dir = WORK / 'restored' / hashlib.sha256(zpath.read_bytes()).hexdigest()[:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if not n.startswith('/') and '..' not in n.split('/'):
                    target = run_dir / n
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(n))
    source = HOME / 'PixelLiftV5' / 'github' / 'release.zip'
    if not source.is_file():
        source = ask_upload('请选择原始 Modernity-29x-*.zip（非旧成品）')
    extra = HOME / 'PixelLift-GTNH-input.zip'
    extra_arg = str(extra) if extra.is_file() else ''
    forced = ','.join(globals().get('FORCE_V8_GROUPS', []))
    game = run_sub('export8.py', [HOME, run_dir, source, extra_arg, forced], 'V8_GAME ')
    dl(game)
    show_buttons({'重新下载完整游戏包': game, '下载覆盖与处理报告': game.parent / 'V8-coverage-report.zip'})

mode = str(globals().get('MODE', 'train')).lower().strip()
if mode == 'audit':
    run_audit()
elif mode == 'export':
    run_export()
else:
    run_train()
