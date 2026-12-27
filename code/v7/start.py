# Launched in the original Colab notebook with runpy.run_path.
import sys,subprocess,signal,json,os,hashlib,zipfile,shutil
from pathlib import Path
from google.colab import files
from IPython.display import display,Image

CODE=Path(__file__).resolve().parent
HOME=Path('/content')
WORK=HOME/'PixelLiftV7'
WORK.mkdir(exist_ok=True)
META=json.loads((CODE/'parent.json').read_text())
def upload(prompt):
    print(prompt,flush=True)
    names=files.upload()
    if len(names)!=1:raise ValueError('请选择一个 ZIP')
    return Path(next(iter(names))).resolve()
def get_parent():
    d=HOME/'PixelLiftV6'/'runs'/(META['parent']+'-'+META['key'])
    n='V6-model-'+META['key']+'.zip'
    for p in [d/'routes.pt',d/n,HOME/n,WORK/'input'/n]:
        if p.is_file():return p
    return upload('请上传 '+n+'。可从 254 MB 总包中单独取出。')
def call(name,args,prefix):
    log=WORK/(name+'.log')
    result=None
    print('日志',log,flush=True)
    with log.open('a',encoding='utf-8') as stream:
        child=subprocess.Popen([sys.executable,'-u',str(CODE/name),*map(str,args)],cwd=CODE,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,start_new_session=True)
        try:
            for line in child.stdout:
                print(line,end='',flush=True)
                stream.write(line)
                stream.flush()
                if line.startswith(prefix):result=Path(line[len(prefix):].strip())
            if child.wait()!=0 or not result:
                raise RuntimeError('请保留当前运行时，查看上方错误。中断后可以重跑当前单元。')
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                child.wait()
    return result
def download(p):
    print('下载路径',p,flush=True)
    try:files.download(str(p))
    except Exception as ex:print('请从左侧文件栏另存',ex)
def buttons(entries):
    try:
        import ipywidgets as ui
        group=[]
        for label,p in entries.items():
            button=ui.Button(description=label,layout=ui.Layout(width='155px'))
            button.on_click(lambda b,q=p:download(q))
            group.append(button)
        display(ui.HBox(group))
    except Exception:pass

def launch():
    if shutil.disk_usage(WORK).free<2*2**30:print('提示：当前磁盘空间不足 2 GiB，请留意容量。')
    out=call('train7.py',[get_parent()],'V7_RESULT ')
    (WORK/'latest_run.txt').write_text(str(out))
    summary=json.loads((out/'summary.json').read_text())
    print('最终选择',summary['selected'])
    entries={label:out/('V7-'+role+'-'+out.name+'.zip') for label,role in [('下载模型','model'),('下载报告','report'),('下载候选权重','candidates')]}
    for p in entries.values():print(p,round(p.stat().st_size/1048576,1),'MiB')
    download(entries['下载模型'])
    buttons(entries)
    for p in sorted(out.glob('*-test.png')):
        print(p.name)
        display(Image(filename=str(p)))

def make_pack():
    pointer=WORK/'latest_run.txt'
    if pointer.is_file() and (Path(pointer.read_text())/'routes.pt').is_file():
        run=Path(pointer.read_text())
    else:
        f=upload('选择 V7-model-*.zip')
        run=WORK/'restored'/hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        run.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(f) as z:
            for n in ['model.json','routes.pt']:
                if z.getinfo(n).file_size>500*2**20:raise ValueError('权重文件过大')
                (run/n).write_bytes(z.read(n))
    origin=HOME/'PixelLiftV5'/'github'/'release.zip'
    if not origin.exists():origin=upload('选择原始 Modernity-29x-*.zip，不能用旧成品。')
    extra=HOME/'PixelLift-GTNH-input.zip'
    if not extra.exists():extra=upload('选择上一版 GTNH 离线助手生成的 PixelLift-GTNH-input.zip。只读取资源和来源清单。')
    game=call('export7.py',[run,origin,extra],'V7_GAME ')
    download(game)
    buttons({'覆盖报告':game.parent/'V7-coverage.zip','再次下载主包':game})
if globals().get('EXPORT_ONLY',False):make_pack()
else:launch()
