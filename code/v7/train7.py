import sys,os,io,time,json,zipfile,math,hashlib,csv,gc,shutil,fcntl
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from net7 import Refiner,build,inherit,objective
from data7 import HERE,GROUPS,TrainSet,data,load_data,motion,minibatch,digest
from score7 import placement,evaluate,judge,MODES,predict,panel,metrics

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf-8')
    tmp.replace(p)
def save(p,d):
    tmp=p.with_suffix('.partial')
    torch.save(d,tmp)
    tmp.replace(p)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def archive(p,entries):
    tmp=p.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,src in entries.items():z.write(src,name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():raise IOError('打包失败 '+str(p))
    tmp.replace(p)

def model_bytes(path):
    if path.suffix=='.pt':return path.read_bytes()
    def unpack(src,depth):
        with zipfile.ZipFile(src) as z:
            if 'routes.pt' in z.NameToInfo and z.getinfo('routes.pt').file_size<400*2**20:return z.read('routes.pt')
            if depth==0:
                for n in z.namelist():
                    if n.endswith('V6-model-d17f7a96764b.zip') and z.getinfo(n).file_size<400*2**20:return unpack(io.BytesIO(z.read(n)),1)
        raise ValueError('请选择本轮 V6-model-d17f7a96764b.zip 或含它的总包')
    return unpack(path,0)

def parent(path,meta):
    raw=model_bytes(path)
    if hashlib.sha256(raw).hexdigest()!=meta['weights_sha256']:raise ValueError('权重与 V6 报告不一致')
    routes=load(io.BytesIO(raw))
    for g in GROUPS:
        if routes[g][1]!=meta['modes'][g]:raise ValueError(g)
    return routes

def train(stage,net,dataset,seq,val,probe,baseline,folder,cfg,seed,device):
    folder.mkdir(exist_ok=True,parents=True)
    done=folder/'done.json'
    if done.exists():
        rec=read(done)
        if digest(folder/'best.pt')!=rec['sha256']:raise ValueError('校验失败 '+str(folder))
        print('复用已完成阶段',folder.parent.name,stage,rec['epoch'],flush=True)
        return rec
    warm=stage=='foundation'
    trans=stage=='transfer'
    epochs=cfg[stage]
    batch=cfg['batch']
    epochs_check=cfg['check']
    steps=cfg['pre_steps'] if warm else max(cfg['min_steps'],math.ceil(len(dataset.d.names)/(.75*batch)))
    net=net.to(device=device,memory_format=torch.channels_last)
    if trans:
        original=list(net.core.head.parameters())+list(net.core.blocks[:-4].parameters())+list(net.core.tail.parameters())+list(net.aux.parameters())
        ids=set(map(id,original))
        groups=[dict(params=original,peak=1.2e-5),dict(params=[p for p in net.parameters() if id(p) not in ids],peak=9e-5)]
    else:groups=[dict(params=net.parameters(),peak=2.4e-4 if warm else 8e-5)]
    opt=torch.optim.AdamW(groups,weight_decay=1e-4,fused=device.type=='cuda')
    latest=folder/'latest.pt'
    best=None
    history=[]
    start=0
    if latest.exists():
        prev=load(latest)
        net.load_state_dict(prev['net'])
        opt.load_state_dict(prev['opt'])
        best,history,start=prev['best'],prev['history'],prev['epoch']
        del prev
    print(folder.parent.name,stage,'起始轮',start,'最多',epochs,'每轮',steps,'步',flush=True)
    bf16=device.type=='cuda' and torch.cuda.is_bf16_supported()
    for ep in range(start+1,epochs+1):
        if not warm and best and ep-1-best['epoch']>=cfg['patience']:break
        gen=torch.Generator(device=device).manual_seed(seed+ep*71)
        net.train()
        for gp in opt.param_groups:
            gp['lr']=gp['peak']*min(ep/4,1)*(.54+.46*math.cos(math.pi*ep/epochs))
        total=torch.zeros((),device=device)
        start_time=time.monotonic()
        for ids in dataset.plan(steps,batch,gen):
            x,prior,y,n,k=minibatch(dataset,ids,seq,gen,warm)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
                pred=net(x,prior)
            loss=objective(pred,x,y,n,k)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()
        if ep not in (1,epochs) and ep%epochs_check:continue
        cost=float(total/steps)
        if not math.isfinite(cost):raise FloatingPointError('非有限训练损失')
        stats,_=evaluate(net,val,probe,MODES)
        judged={m:judge(row,baseline) for m,row in stats.items()}
        def key(mode):
            j=judged[mode]
            return (False if warm else bool(j['reject']),j['rank'])
        mode=min(stats,key=key)
        row=stats[mode]
        history.append(dict(epoch=ep,loss=cost,val=stats,rules=judged))
        if not best or key(mode)<(False if warm else bool(best['reject']),best['rank']):
            best=dict(epoch=ep,mode=mode,val=row,**judged[mode])
            save(folder/('epoch-%d.pt'%ep),net.record())
        print('%s %-10s %3d/%d  loss %.5f  MAE %.4f  edge %.4f  place %.4f  rank %.4f  最佳轮 %d  %.1fs/轮'%(
            folder.parent.name,stage,ep,epochs,cost,row['mae'],row['edge'],row['placement'],judged[mode]['rank'],best['epoch'],time.monotonic()-start_time),flush=True)
        save(latest,dict(net=net.state_dict(),opt=opt.state_dict(),best=best,history=history,epoch=ep))
        dump(folder/'history.json',history)
        for old in folder.glob('epoch-*.pt'):
            if old.name!='epoch-%d.pt'%best['epoch']:old.unlink()
    src=folder/('epoch-%d.pt'%best['epoch'])
    tmp=folder/'best.tmp'
    shutil.copyfile(src,tmp)
    tmp.replace(folder/'best.pt')
    best['sha256']=digest(folder/'best.pt')
    dump(done,best)
    return best

def test_locked(ds,routes,final,selection,out,device,cfg):
    results={}
    with (out/'test.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['group','path','V6_MAE','V7_MAE','V6_edge','V7_edge','MAE_difference','V6_placement','V7_placement'])
        for i,g in enumerate(GROUPS):
            d=data(ds[g,'test'],device)
            probe=motion(cfg['probe'],19500+i,g.endswith('item'),device)
            columns={'Nearest':d.nearest}
            summary={}
            for name,route in [('V6',routes[g]),('Transfer',None),('Scratch',None)]:
                if route is None:
                    folder=out/g/name.lower()
                    if not (folder/'done.json').exists():continue
                    route=(load(folder/'best.pt'),read(folder/'done.json')['mode'])
                rec,mode=route
                r,p=evaluate(build(rec,device),d,probe,[mode])
                summary[name]=r[mode]
                columns[name]=p[mode]
            pick=selection[g]
            columns['Final']=columns[pick]
            rec,mode=final[g]
            roundtrip=predict(build(rec,device),d,[mode])[mode]
            if not torch.allclose(roundtrip,columns['Final'],atol=1e-5):raise ValueError('导出模型复核失败 '+g)
            columns['Target']=d.y
            panel(out/(g+'-test.png'),d,columns)
            a,b=[metrics(columns[s],d.y) for s in ('V6','Final')]
            delta=b[:,0]-a[:,0]
            writer.writerows(zip([g]*len(d.names),d.names,a[:,0].tolist(),b[:,0].tolist(),a[:,2].tolist(),b[:,2].tolist(),delta.tolist(),placement(columns['V6'],d.y).tolist(),placement(columns['Final'],d.y).tolist()))
            summary.update(Final=summary[pick],n=len(d.names),better=int((delta<-.0001).sum()),worse=int((delta>.0001).sum()),worse_over_one=int((delta>1).sum()))
            results[g]=summary
            print('锁定后测试',g,pick,'V6 → Final MAE',round(summary['V6']['mae'],4),round(summary['Final']['mae'],4),flush=True)
    dump(out/'test.json',results)
    total=sum(s['n'] for s in results.values())
    avg={tag:{field:sum(s['n']*s[tag][field] for s in results.values())/total for field in results[GROUPS[0]]['Final']} for tag in ('V6','Final')}
    dump(out/'summary.json',dict(weighted=avg,n=total,selected=selection))
    print('按贴图加权 · 落点误差',avg['V6']['placement'],'→',avg['Final']['placement'],flush=True)

def pipeline(home,model,device,cfg,folder=HERE):
    work=home/'PixelLiftV7'
    meta=read(folder/'parent.json')
    routes=parent(model,meta)
    conf=dict(cfg=cfg,parent=meta,files={p.name:digest(p) for p in folder.iterdir() if p.suffix in ['.csv','.json','.py']},torch=str(torch.__version__))
    uid=hashlib.sha256(json.dumps(conf,sort_keys=True).encode()).hexdigest()[:16]
    out=work/'runs'/uid
    out.mkdir(exist_ok=True,parents=True)
    print('V7 编号',uid,'目录',out,flush=True)
    if (out/'complete.json').exists():
        complete=read(out/'complete.json')
        if all((out/k).exists() and digest(out/k)==v for k,v in complete.items()):
            print('已完成，复用结果')
            return out
    dump(out/'settings.json',conf)
    ds,added=load_data(home/'PixelLiftV5'/'github',work,out,folder)
    counts={g:{s:len(ds[g,s]) for s in ['train','val','test']} for g in GROUPS}
    if any(min(x.values())<1 for x in counts.values()):raise ValueError('分组数据缺失')
    dump(out/'counts.json',counts)
    print('原配对数据',counts,flush=True)
    base={}
    for i,g in enumerate(GROUPS):
        d=data(ds[g,'val'],device)
        probe=motion(cfg['probe'],11500+i,g.endswith('item'),device)
        rec,mode=routes[g]
        base[g]=evaluate(build(rec,device),d,probe,[mode])[0][mode]
        print('V6 实际导出规则验证',g,mode,'MAE',round(base[g]['mae'],4),flush=True)
    dump(out/'baseline.json',base)
    stats={g:{} for g in GROUPS}
    # Complete the low-cost transfer run before optional independent pretraining.
    for stage in ['transfer','scratch']:
        if stage=='scratch':
            if not cfg['scratch']:break
            torch.manual_seed(3450)
            net=Refiner(cfg['width'],cfg['depth'])
            seq=motion(cfg['pre_geo'],729,True,device)
            probe=motion(cfg['probe'],732,True,device)
            val=motion(cfg['probe'],733,True,device)[0]
            nn=evaluate(None,val,probe,['nearest'])[0]['nearest']
            train('foundation',net,TrainSet(ds['new-block','train'],device),seq,val,probe,nn,out/'shared'/'foundation',cfg,731,device)
            del net,seq,val,probe
        for i,g in enumerate(GROUPS):
            torch.manual_seed(7743+i)
            net=inherit(routes[g][0]) if stage=='transfer' else build(load(out/'shared'/'foundation'/'best.pt'),'cpu')
            dataset=TrainSet(ds[g,'train'],device)
            val=data(ds[g,'val'],device)
            seq=motion(cfg['geo'],3550+i,g.endswith('item'),device,added[g])
            probe=motion(cfg['probe'],11500+i,g.endswith('item'),device)
            stats[g][stage]=train(stage,net,dataset,seq,val,probe,base[g],out/g/stage,cfg,8100+i,device)
            dump(out/'validation.json',stats)
            del net,val,seq,probe,dataset
            gc.collect()
    final=dict(routes)
    selection={}
    for g in GROUPS:
        ok=[s for s,r in stats[g].items() if not r['reject'] and counts[g]['val']>=25]
        pick=min(ok,key=lambda s:stats[g][s]['rank']) if ok else None
        selection[g]=pick.title() if pick else 'V6'
        if pick:final[g]=(load(out/g/pick/'best.pt'),stats[g][pick]['mode'])
    dump(out/'selection.json',selection)
    print('验证选模已锁定',selection,flush=True)
    save(out/'routes.pt',final)
    dump(out/'model.json',dict(format='PixelLift-V7-1',key=uid,parent=meta['key'],selected=selection,
                              weights_sha256=digest(out/'routes.pt'),modes={g:v[1] for g,v in final.items()}))
    modelzip=out/('V7-model-'+uid+'.zip')
    archive(modelzip,{**{n:out/n for n in ['routes.pt','model.json','selection.json']},
                      **{'code/'+p.name:p for p in HERE.glob('*.py')}})
    test_locked(ds,routes,load(out/'routes.pt'),selection,out,device,cfg)
    reports=out/('V7-report-'+uid+'.zip')
    archive(reports,{str(p.relative_to(out)):p for p in out.rglob('*') if p.suffix in ('.json','.csv','.png','.txt') and p.name!='complete.json'})
    candidates=out/('V7-candidates-'+uid+'.zip')
    archive(candidates,{str(p.relative_to(out)):p for p in out.glob('*/*/best.pt')})
    dump(out/'complete.json',{p.name:digest(p) for p in (modelzip,reports,candidates)})
    return out

def main():
    home=Path('/content')
    work=home/'PixelLiftV7'
    work.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('没有可用 GPU，请核对原 Colab。')
    with (work/'training.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('已有 V7 任务在训练')
        cfg=read(HERE/'config.json')
        device=torch.device('cuda')
        torch.backends.cudnn.allow_tf32=True
        print('GPU',torch.cuda.get_device_name(),'显存可用 GiB',round(torch.cuda.mem_get_info()[0]/2**30,1),'batch',cfg['batch'],flush=True)
        out=pipeline(home,Path(sys.argv[1]),device,cfg)
        print('V7_RESULT '+str(out),flush=True)
if __name__=='__main__':main()
