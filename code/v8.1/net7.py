"""PixelLift v7. Compatible output types for inherited and newly trained routes."""
import torch
from torch import nn
import torch.nn.functional as F
import model_v4 as old
from model_v4 import palette,candidates,valid

class Detail(nn.Module):
    def __init__(self,w,planes):
        super().__init__()
        self.path=nn.Sequential(nn.Conv2d(w,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,planes*4,1))
        nn.init.zeros_(self.path[-1].weight)
        nn.init.zeros_(self.path[-1].bias)
    def forward(self,h):
        return F.pixel_shuffle(self.path(h),2).float()

class Refiner(old.Ink):
    def __init__(self,w,d):
        super().__init__(w,d)
        self.structure=Detail(w,2)
        self.colour=Detail(w,13)
        self.layout=nn.Sequential(nn.Conv2d(w,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,16,1))
        nn.init.zeros_(self.layout[-1].weight)
        nn.init.zeros_(self.layout[-1].bias)
        self.size=[w,d]
    def forward(self,x,prior):
        f=self.core.features(x,prior)
        shape=self.structure(f)
        colour=self.colour(f)
        aux=F.pixel_shuffle(self.aux(f),2).float()
        raw=prior+F.pixel_shuffle(self.core.tail(f),2).float()
        raw=raw+torch.cat((colour[:,:3],shape[:,:1]),1)
        logit=aux[:,:1]+shape[:,1:]+5*(raw[:,3:].detach().clamp(0,1)-.5)
        return raw,logit,aux[:,1:]+colour[:,3:],self.layout(f).float()
    def record(self):
        return dict(type='v7',size=self.size,model=self.state_dict())

def inherit(rec):
    w,d=rec['size']
    base=old.build(rec,'cpu')
    net=Refiner(w,d+4)
    if isinstance(base,old.Ink):
        copy_core(net.core,base.core)
        net.aux.load_state_dict(base.aux.state_dict())
    elif isinstance(base,old.Core):copy_core(net.core,base)
    else:raise ValueError('V6 主干不兼容')
    return net

def copy_core(dst,src):
    dst.head.load_state_dict(src.head.state_dict())
    dst.tail.load_state_dict(src.tail.state_dict())
    dst.blocks[:len(src.blocks)].load_state_dict(src.blocks.state_dict())
    for block in dst.blocks[len(src.blocks):]:
        nn.init.zeros_(block.branch[-1].weight)
        nn.init.zeros_(block.branch[-1].bias)

def build(rec,device):
    if rec['type']!='v7':return old.build(rec,device)
    net=Refiner(*rec['size'])
    net.load_state_dict(rec['model'])
    return net.to(device=device,memory_format=torch.channels_last).eval()

def tile_bits(t):
    return F.pixel_unshuffle(t,2)

def layout_ids(a):
    b=tile_bits((a>=.5).float()).long()
    return b[:,0]+2*b[:,1]+4*b[:,2]+8*b[:,3]

def movable_alpha(x,alpha,logits):
    # Four output sites, 16 binary arrangements. Keep transparent holes and interiors stable.
    a=x[:,3:]
    binary=((a<.001)|(a>.999)).all((1,2,3),keepdim=True)
    near=(F.max_pool2d(a,3,1,1)+F.max_pool2d(-a,3,1,1))>.5
    orig=F.interpolate(a,scale_factor=2)
    bits=torch.arange(4,device=x.device)
    table=((torch.arange(16,device=x.device)[:,None]>>bits[None,:])&1).float()
    # Independent V5 per-site logits provide the prior while the new head learns joint occupancy.
    joint=logits+torch.einsum('bchw,kc->bkhw',tile_bits(alpha).clamp(-5,5),table)*.45
    mask=F.pixel_shuffle(table[joint.argmax(1)].permute(0,3,1,2),2)
    mask=torch.where(binary & F.interpolate(near.float(),scale_factor=2).bool(),mask,orig)
    intersection=(mask*orig).sum((1,2,3),keepdim=True)
    union=mask.maximum(orig).sum((1,2,3),keepdim=True)
    return torch.where(intersection>=.8*union,mask,orig)

@torch.no_grad()
def variants(net,x,prior):
    if not isinstance(net,Refiner):return old.variants(net,x,prior)
    raw,alpha,logits,layout=net(x,prior)
    outputs=old.decode(x,(raw,alpha,logits))
    a=movable_alpha(x,alpha,layout)
    moved=old.decode(x,(raw,10*(a-.5),logits))
    for m in ('ink','snap'):outputs[m+'_move']=moved[m]
    neutral=((x[:,0:1]==x[:,1:2]) & (x[:,1:2]==x[:,2:3])).all((2,3),keepdim=True)
    for name,v in outputs.items():
        gray=v[:,:3].mean(1,keepdim=True)
        outputs[name]=torch.cat([torch.where(neutral,gray,v[:,:3]),v[:,3:]],1)
    return outputs

def deployed(prior,p,mode='locked'):
    # Exactly match the V6 exporter's alpha lock, rounding and transparent RGB fallback.
    a=prior[:,3:]
    if mode.endswith('_move'):
        binary=((a<.001)|(a>.999)).all((1,2,3),keepdim=True)
        a=torch.where(binary,p[:,3:],a)
    rgb=torch.where(p[:,3:]>.001,p[:,:3]/p[:,3:].clamp_min(1/255),prior[:,:3]/a.clamp_min(1/255))
    return torch.cat((rgb.clamp(0,1).mul(255).round().div(255)*a,a),1)

def shape_maps(t):
    z=F.pad(t,(1,1,1,1),mode='replicate')
    l,r,u,d=z[:,:,1:-1,:-2],z[:,:,1:-1,2:],z[:,:,:-2,1:-1],z[:,:,2:,1:-1]
    def norm(x):return x.abs().amax(1)
    h,v=norm(t-(l+r)*.5),norm(t-(u+d)*.5)
    return torch.stack((h,v,h.minimum(v)),1)

def objective(pred,x,y,nseq,ntint):
    raw,alpha,logits,layout=pred
    a=y[:,3:]
    pal=palette(x)
    dist=(pal[:,:3]-y[:,:3,None]).abs().amax(1).masked_fill(pal[:,3]<.999,2.)
    best=dist.amin(1,keepdim=True)
    can=best<=8/255
    match=torch.cat(((dist<=best+1.e-5)&can,~can),1)
    scores=candidates(logits,pal)
    visible=(a[:,0]>.999).float()
    nll=scores.logsumexp(1)-scores.masked_fill(~match,-1.e4).logsumexp(1)
    probs=scores.softmax(1)
    rgb=valid(raw)[:,:3]
    # Penalise choosing a wrong colour, without averaging palette entries at inference.
    cost=torch.cat((dist,(rgb-y[:,:3]).abs().amax(1,keepdim=True)),1)
    lpal=((nll*.18+(probs*cost).sum(1))*visible).mean()
    mix=(probs[:,:9,None]*pal[:,:3].transpose(1,2)).sum(1)+probs[:,9:]*rgb
    guide=torch.where(a>.999,mix,rgb)
    d=raw-y
    lpix=F.smooth_l1_loss(raw,y,beta=.03)+.35*(guide-y[:,:3]).abs().mean()
    ledge=sum(d.diff(dim=i).abs().mean() for i in (2,3))*.5
    detail=(shape_maps(guide)-shape_maps(y[:,:3])).abs().mean()
    binary=((a<.001)|(a>.999)).all((1,2,3),keepdim=True)
    s=F.binary_cross_entropy_with_logits(alpha,a,reduction='none')
    silhouette=(s*binary).mean()*.35+d[:,3:].abs().mean()
    # Supervise the four individual sites relative to their shared centre colour.
    def residual(z):
        v=tile_bits(z).unflatten(1,(z.shape[1],4))
        return v-v.mean(2,keepdim=True)
    hard=(residual(y).abs().amax((1,2),keepdim=True)>.035).float()
    place=((residual(guide)-residual(y[:,:3])).abs()*(1+2*hard)).mean()
    labels=layout_ids(a)
    contour=((labels!=0)&(labels!=15)).float()
    maskloss=(F.cross_entropy(layout,labels,reduction='none')*binary[:,0]*(1+4*contour)).mean()
    down=F.avg_pool2d(d,2).abs().mean()
    temporal=raw.new_zeros(())
    if nseq:
        def delta(z):return z[nseq:2*nseq]-z[:nseq]
        stationary=(delta(y).abs().amax(1,keepdim=True)<.5/255)
        temporal=((delta(guide)-delta(y[:,:3])).abs()*(1+stationary.float()*2)).mean()
        temporal=temporal+.25*delta(d).abs().mean()
    tint=raw.new_zeros(())
    if ntint:
        m=2*nseq
        j,k=alpha[m:m+2*ntint].sigmoid().chunk(2)
        tint=(j-k).abs().mean()
    return (.20*lpix+.14*ledge+.14*lpal+.09*detail+.06*silhouette+
            .06*down+.10*temporal+.03*tint+.14*place+.04*maskloss*.1)
