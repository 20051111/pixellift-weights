from net7 import torch,build,variants,F,deployed
# PixelLift V7. Full resource-pack overlay, offline inference.
from pathlib import Path
from collections import defaultdict,Counter
from PIL import Image,ImageDraw
import io, json, hashlib, zipfile, os, csv, re, gc, tempfile, fcntl, shutil
import numpy as np
from functools import lru_cache

KEY='V7'
GT5={'gregtech','bartworks','miscutils','goodgenerator','tectech','ggfab','kekztech','gtnhlanth'}
HOME=Path('/content')
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def safe(n):
    return not (n.startswith('/') or any(c in n for c in ('\\',':','\x00')) or '..' in n.split('/'))
def ispng(n):return n.lower().endswith('.png')
def route(n):
    t=n.lower().split('/')
    ns=t[1] if len(t)>2 else ''
    kind='item' if any(k in ('items','item','armor','armour','tools','icons') for k in t[2:-1]) else 'block'
    return ('java' if ns=='minecraft' else 'gt5' if ns in GT5 else 'new')+'-'+kind
def policy(n):
    t=n.lower().split('/')
    dirs=set(t[:-1])
    if n.lower()=='pack.png' or dirs & {'colormap','colormaps','lightmap','lightmaps','color','font','fonts','shaders','lut','noise','mipmap','mipmaps'}:return 'keep_data'
    if dirs & {'gui','guis','gui2','ui','hud','interface','nei','inventory','container','containers','buttons','widgets','modularui','screens','screen','menu','menus'}:
        if 'blocks' not in dirs and 'block' not in dirs:return 'ui_2x'
    if re.match(r'^(gui|inventory|slot|button|widget|background|tooltip|window|panel|hud)[_\d.-]',t[-1]) and not dirs & {'blocks','items'}:return 'ui_2x'
    if t[-1].endswith(('_n.png','_s.png','_e.png')):return 'aux_2x'
    return 'model'
def arr(b):
    with Image.open(io.BytesIO(b)) as im:
        if im.format!='PNG' or getattr(im,'n_frames',1)!=1 or im.width*im.height>16777216:raise ValueError('unsupported PNG')
        return np.array(im.convert('RGBA'))
def encode(x):
    f=io.BytesIO()
    Image.fromarray(x).save(f,format='PNG',compress_level=2)
    return f.getvalue()
def nn2(x):return np.repeat(np.repeat(x,2,axis=0),2,axis=1)
class Renderer:
    def __init__(self,routes,device):
        self.routes,self.device=routes,device
        self.nets={}
    @torch.inference_mode()
    def batch(self,key,frames,movable=True):
        rec,mode=self.routes[key]
        if not movable:mode=mode.removesuffix('_move')
        if mode=='nearest':return [nn2(x) for x in frames]
        if key not in self.nets:self.nets[key]=build(rec,self.device)
        x=torch.from_numpy(np.stack(frames)).to(self.device).float().permute(0,3,1,2)/255
        x[:,:3]*=x[:,3:]
        prior=F.interpolate(x,scale_factor=2,mode='nearest')
        pred=variants(self.nets[key],x,prior)[mode]
        if not torch.isfinite(pred).all():raise ArithmeticError('模型输出异常 '+key)
        pixels=deployed(prior,pred,mode)
        a=pixels[:,3:]
        rgb=pixels[:,:3]/a.clamp_min(1/255)
        out=torch.cat([rgb,a],1).clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu().numpy()
        for i,x0 in enumerate(frames):
            mask=(out[i,:,:,3]==0)&(nn2(x0)[:,:,3]==0)
            if mask.any():out[i][mask]=nn2(x0)[mask]
        return list(out)
    def tiled(self,key,x):
        h,w=x.shape[:2]
        out=np.empty((h*2,w*2,4),np.uint8)
        for i in range(0,h,160):
            for j in range(0,w,160):
                a,b=max(i-64,0),max(j-64,0)
                end,right=min(i+160,h),min(j+160,w)
                y=self.batch(key,[x[a:end+64,b:right+64]],False)[0]
                out[i*2:end*2,j*2:right*2]=y[(i-a)*2:(end-a)*2,(j-b)*2:(right-b)*2]
        return out
    def process(self,records):
        queues=defaultdict(list)
        def flush(k):
            q=queues[k]
            if not q:return
            frames=[e[3] for e in q]
            for (r,y,x,frame),p in zip(q,self.batch(k[0],frames,k[3])):
                h,w=frame.shape[:2]
                r['result'][2*y:2*(y+h),2*x:2*(x+w)]=p
            q.clear()
        for r in records:
            x=r['x']
            if r['action']!='model':
                r['result']=x if r['action'].startswith('keep') else nn2(x)
                continue
            r['result']=np.empty((x.shape[0]*2,x.shape[1]*2,4),dtype=np.uint8)
            h,w=r['tile']
            r['movable']=may_move(r,self.routes)
            k=r['key'],h,w,r['movable']
            for i in range(0,x.shape[0],h):
                for j in range(0,x.shape[1],w):
                    frame=x[i:i+h,j:j+w]
                    if max(h,w)>224:
                        r['result'][i*2:(i+h)*2,j*2:(j+w)*2]=self.tiled(k[0],frame)
                    else:
                        queues[k].append((r,i,j,frame))
                        if len(queues[k])>=min(192,max(1,49152//(h*w))):flush(k)
        for k in queues:flush(k)

def may_move(r,routes):
    x=r['x']
    return (r['action']=='model' and routes[r['key']][1].endswith('_move') and x.shape[:2]==(16,16)
            and not r['anim'] and bool(re.search(r'/textures/(blocks?|items?)/',r['name'],re.I))
            and np.all((x[:,:,3]==0)|(x[:,:,3]==255)))

def plan(name,x,side):
    h,w=x.shape[:2]
    p=policy(name)
    frame=(h,w)
    anim=False
    if side is not None:
        try:
            obj=json.loads(side.decode('utf-8-sig'))
            if 'animation' in obj:
                anim=True
                a=obj['animation']
                if not isinstance(a,dict):raise ValueError
                tw=int(a.get('width',w))
                th=int(a.get('height',tw))
                if tw<1 or th<1 or w%tw or h%th:raise ValueError
                frame=(th,tw)
                if 'width' in a or 'height' in a:
                    # A fixed frame size cannot be silently doubled in older mod loaders.
                    p='keep_fixed_animation'
            if obj.get('texture',{}).get('mipmaps'):p='keep_mipmaps'
        except (TypeError,AttributeError,ValueError,OverflowError):p='keep_bad_metadata'
    if not anim and h>w and h%w==0 and re.search('/textures/(blocks?|items?)/',name,re.I):
        frame=(w,w)
    if not x[:,:,3].any():p='keep_transparent'
    if p=='model' and (h*w>4194304 or h*w//(frame[0]*frame[1])>10000):p='large_2x'
    return dict(x=x,key=route(name),action=p,tile=frame,anim=anim,name=name)

def index(z):
    names=z.namelist()
    if any(not safe(n) for n in names) or len(names)!=len(set(names)):raise ValueError('不安全或重复的 ZIP 路径')
    return set(names)
def merge(main,extra):
    base=index(main)
    fallback=index(extra)
    if json.loads(main.read('pack.mcmeta').decode('utf-8-sig'))['pack']['pack_format']!=1:raise ValueError('需要原版 1.7.10 主包')
    origins={n:'Modernity' for n in main.namelist()}
    status={}
    for n in sorted(fallback):
        if not (n.startswith('assets/') and ispng(n) and len(n.split('/'))>=3):continue
        if n in base:
            status[n]='Modernity'
            continue
        status[n]='GTNH'
        origins[n]='GTNH'
        side=n+'.mcmeta'
        if side in fallback and side not in base:origins[side]='GTNH'
    if not status:raise ValueError('未找到 GTNH 原图，请重新选择 mods 目录。')
    return origins,status

def writecsv(p,header,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
def run_pack(source,inputfile,renderer,out):
    out.mkdir(exist_ok=True,parents=True)
    pieces=out/'parts'
    pieces.mkdir(exist_ok=True)
    pack=out/('Modernity-GTNH-V7-2x-'+KEY+'.zip')
    with zipfile.ZipFile(source) as main,zipfile.ZipFile(inputfile) as extra:
        origins,status=merge(main,extra)
        manifest=json.loads(extra.read('sources.json'))
        sourceby=manifest['files']
        if set(sourceby)!=set(status):raise ValueError('原图清单与上传包不匹配')
        writecsv(out/'coverage.csv',['path','jar_or_folder','winner'],((n,sourceby[n],s) for n,s in status.items()))
        (out/'sources.json').write_bytes(extra.read('sources.json'))
        print('GTNH 原图',len(status),'其中 Modernity 已覆盖',len(status)-sum(s=='GTNH' for s in status.values()),'补入',sum(s=='GTNH' for s in status.values()),flush=True)
        def raw(n):
            z=main if origins[n]=='Modernity' else extra
            if z.getinfo(n).file_size>256*2**20:raise ValueError('条目过大 '+n)
            return z.read(n)
        pngs=[n for n in origins if ispng(n)]
        print('合计 PNG',len(pngs),'正在生成，UI 使用最近邻 2×',flush=True)
        rows=[]
        cols=['path','source','action','route','mode','width','height','frames','animated','diff_vs_nn_pixels','note']
        for start in range(0,len(pngs),1024):
            batch=pngs[start:start+1024]
            shard=pieces/f'{start:06}.zip'
            if shard.exists():
                with zipfile.ZipFile(shard) as z:
                    if set(z.namelist())==set(batch+['part.json']) and not z.testzip():
                        rows.extend(json.loads(z.read('part.json')))
                        print('复用进度',len(rows),flush=True)
                        continue
            part=[]
            tmp=shard.with_suffix('.partial')
            with zipfile.ZipFile(tmp,'w') as z:
                pending=[]
                def flush():
                    if not pending:return
                    renderer.process(pending)
                    for r in pending:
                        n,x,y=r['name'],r['x'],r['result']
                        h,w=x.shape[:2]
                        action=r['action']
                        keep=action.startswith('keep')
                        nn=x if keep else nn2(x)
                        if nn.shape!=y.shape or (not r.get('movable') and not np.array_equal(nn[:,:,3],y[:,:,3])):raise ValueError('透明度异常 '+n)
                        changed=int(np.any(nn!=y,axis=2).sum())
                        if action!='model' and changed:raise ValueError('界面颜色异常 '+n)
                        z.writestr(n,raw(n) if keep else encode(y))
                        key=r['key'] if action=='model' else ''
                        th,tw=r['tile']
                        part.append([n,origins[n],action,key,(renderer.routes[key][1] if r.get('movable') else renderer.routes[key][1].removesuffix('_move')) if key else '',w,h,h*w//(th*tw),int(r['anim']),changed,'alpha changed' if not np.array_equal(nn[:,:,3],y[:,:,3]) else ''])
                    pending.clear()
                pixels=0
                for n in batch:
                    b=raw(n)
                    try:x=arr(b)
                    except (OSError,ValueError,SyntaxError,Image.DecompressionBombError) as e:
                        z.writestr(n,b)
                        part.append([n,origins[n],'keep_unreadable','','',0,0,0,0,0,str(e)])
                        continue
                    side=n+'.mcmeta'
                    pending.append(plan(n,x,raw(side) if side in origins else None))
                    pixels+=x.shape[0]*x.shape[1]
                    if pixels>=1400000:
                        flush()
                        pixels=0
                flush()
                z.writestr('part.json',json.dumps(part))
            tmp.replace(shard)
            rows.extend(part)
            print('进度',len(rows),'/',len(pngs),flush=True)
        writecsv(out/'all.csv',cols,rows)
        writecsv(out/'skipped.csv',cols,(r for r in rows if r[2]!='model'))
        writecsv(out/'unchanged.csv',cols,(r for r in rows if r[2]=='model' and r[9]==0))
        tmp=pack.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as dest:
            for n in origins:
                if not ispng(n):dest.writestr(n,raw(n))
            for start in range(0,len(pngs),1024):
                with zipfile.ZipFile(pieces/f'{start:06}.zip') as z:
                    for n in pngs[start:start+1024]:dest.writestr(n,z.read(n))
        print('校验路径、尺寸、原始元数据和 ZIP 完整性…',flush=True)
        with zipfile.ZipFile(tmp) as final:
            if set(origins)!=index(final) or final.testzip():raise ValueError('ZIP 校验失败')
            for n in origins:
                if not ispng(n) and raw(n)!=final.read(n):raise ValueError('非 PNG 内容被改动 '+n)
            for n,_,action,_,_,w,h,*_ in rows:
                if action.startswith('keep'):
                    if final.read(n)!=raw(n):raise ValueError(n)
                else:
                    with final.open(n) as stream:
                        if Image.open(stream).size!=(2*w,2*h):raise ValueError('尺寸错误 '+n)
        tmp.replace(pack)
        counts={s:dict(Counter(r[2] for r in rows if r[1]==s)) for s in ('Modernity','GTNH')}
        counts.update(png=len(rows),model_changed=sum(r[9]>0 for r in rows),archive_sha256=digest(pack),v7=KEY,modernity_sha256=digest(source),gtnh_input_sha256=digest(inputfile),duplicate_paths=len(manifest.get('duplicates',[])),scan_errors=manifest.get('errors',[]))
        (out/'summary.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2))
        print('输出统计',counts['Modernity'],counts['GTNH'],flush=True)
    return pack


def export(home,run,source,inputfile):
    global KEY
    meta=read(run/'model.json')
    KEY=meta['key']
    if meta['format']!='PixelLift-V7-1' or digest(run/'routes.pt')!=meta['weights_sha256']:raise ValueError('V7 权重校验不符')
    if not re.fullmatch('[a-f0-9]{16}',KEY):raise ValueError('编号异常')
    last=home/'PixelLiftV5'/'last.json'
    if last.exists() and read(last)['release']['sha256']!=digest(source):raise ValueError('请提供原版 Modernity 29x')
    if not last.exists() and digest(source)!='af8cc4dee95ff99650d329e353abf10431c2fcf6d780d1124291c01d65f2b908':raise ValueError('无 V5 记录时需要已核实的 2d265ed 主包')
    routes=torch.load(run/'routes.pt',map_location='cpu',weights_only=True)
    folder=home/'PixelLiftV7'/'merged'/KEY/(digest(source)[:12]+'-'+digest(inputfile)[:16])
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        renderer=Renderer(routes,torch.device('cuda'))
        game=run_pack(source,inputfile,renderer,folder)
        report=folder/'V7-coverage.zip'
        with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
            for p in folder.iterdir():
                if p.suffix in ('.csv','.json'):z.write(p,p.name)
        print('V7_GAME '+str(game),flush=True)

if __name__=='__main__':
    import sys
    export(Path('/content'),*map(Path,sys.argv[1:]))
