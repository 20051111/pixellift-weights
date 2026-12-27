import torch
import torch.nn.functional as F
from net7 import variants,deployed
from sr_v2 import metrics,METRICS
import numpy as np
from PIL import Image,ImageDraw
MODES=('ink','snap','half','ink_move','snap_move')

def placement(p,y):
    def residual(z):
        v=F.pixel_unshuffle(z,2).unflatten(1,(4,4))
        return v-v.mean(2,keepdim=True)
    target=residual(y)
    weight=1+2*(target.abs().amax((1,2))>.035).float()
    err=(residual(p)-target).abs().mean((1,2))
    return 255*(err*weight).sum((1,2))/weight.sum((1,2))

def details(z):
    u=F.pad(z,(1,1,1,1),mode='replicate')
    h,w=z.shape[-2:]
    vs=[u[:,:,i:i+h,j:j+w] for i in range(3) for j in range(3) if (i,j)!=(1,1)]
    dif=[(x-z).abs().amax(1)>24/255 for x in vs]
    dots=torch.stack(dif).all(0)
    gaps=torch.stack([dif[i]&dif[7-i]&((vs[i]-vs[7-i]).abs().amax(1)<8/255) for i in range(4)]).any(0)
    rgb=(z[:,:3]*255).round().long()
    keys=(rgb[:,0]*65536+rgb[:,1]*256+rgb[:,2]).masked_fill(z[:,3]<.5,-1)
    sorted_keys=keys.flatten(1).sort(1).values
    colors=(sorted_keys[:,0]>=0).float()+(sorted_keys[:,1:]!=sorted_keys[:,:-1]).float().sum(1)
    return dots,gaps,colors

@torch.no_grad()
def predict(net,d,modes):
    if net is not None:net.eval()
    pred={m:[] for m in modes}
    for ids in d.indices('all').split(64):
        prior=d.nearest[ids]
        outputs=variants(net,d.x[ids],prior) if net is not None else {}
        for m in modes:
            pred[m].append(prior if m=='nearest' else deployed(prior,outputs[m],m))
    return {m:torch.cat(a) for m,a in pred.items()}

@torch.no_grad()
def evaluate(net,d,probe,modes):
    pred=predict(net,d,modes)
    a,b=[predict(net,q,modes) for q in probe]
    flat=((probe[0].y-probe[1].y).abs().amax(1)<.5/255)&(probe[0].y[:,3]>.999)
    dy,gy,cy=details(d.y)
    stats={}
    for m,p in pred.items():
        dp,gp,cp=details(p)
        row=dict(zip(METRICS,metrics(p,d.y).mean(0).tolist()))
        jitter=(a[m]-b[m]).abs()[:,:3].mean(1)[flat]
        row.update(placement=float(placement(p,d.y).mean()),split_sites=float((F.pixel_unshuffle(p,2).unflatten(1,(4,4)).diff(dim=2).abs().amax((1,2))>1/255).float().mean()),dots=float((dp&~dy).sum()/len(p)),gaps=float((gp&~gy).sum()/len(p)),
                   extra_colours=float((cp-cy).clamp_min(0).mean()),
                   static_drift=float(255*jitter.mean()) if jitter.numel() else 0.)
        if not np.isfinite(list(row.values())).all():raise FloatingPointError('非有限验证指标')
        stats[m]=row
    return stats,pred

def judge(row,base):
    # Thresholds are fixed before opening the test set. Stabilizers avoid ratios at zero.
    weights={'mae':(.24,.5),'placement':(.20,.5),'edge':(.16,.5),'texture':(.08,.5),'dots':(.09,1.),
             'gaps':(.10,3.),'extra_colours':(.06,12.),'static_drift':(.07,1.)}
    score=sum(w*(row[k]+eps)/(base[k]+eps) for k,(w,eps) in weights.items())
    failures=[]
    for k,floor,limit in [('alpha',.01,.003),('mae',.005,.001),('edge',.01,.002),('dots',.08,.04),
                          ('gaps',.20,.03),('extra_colours',2,.05),('static_drift',.04,.05)]:
        if row[k]>base[k]+max(floor,base[k]*limit):failures.append(k)
    if row['placement']>base['placement']*.995:failures.append('placement')
    if score>.995:failures.append('gain')
    return dict(rank=score,reject=failures)

def panel(path,d,columns):
    n=min(10,len(d.names))
    ids=np.random.default_rng(712).choice(len(d.names),n,replace=False)
    canvas=Image.new('RGB',(len(columns)*146,n*142+38),'#162530')
    draw=ImageDraw.Draw(canvas)
    for j,(name,p) in enumerate(columns.items()):
        draw.text((8+j*146,10),name,fill='#94f5cf')
        a=p[ids.tolist()]
        pix=torch.cat([a[:,:3]/a[:,3:].clamp_min(1/255),a[:,3:]],1)
        for i,v in enumerate((pix.clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy()):
            pic=Image.fromarray(v).resize((128,128),Image.Resampling.NEAREST)
            x,y=8+j*146,36+i*142
            draw.rectangle((x,y,x+127,y+127),fill='#4b5b6b')
            canvas.paste(pic,(x,y),pic)
    canvas.save(path)
    path.with_suffix('.txt').write_text('\n'.join(d.names[i] for i in ids))
