"""Inference core. Pixel values are normalized premultiplied RGBA."""
import torch
from torch import nn
import torch.nn.functional as F
from pixel_edges import crisp


def valid(p):
    a=p[:,3:].clamp(0,1)
    return torch.cat((p[:,:3].clamp_min(0).minimum(a),a),1)


class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,w,3,padding=1))

    def forward(self,x):
        return x+.2*self.branch(x)


class Core(nn.Module):
    def __init__(self,width,depth):
        super().__init__()
        self.head=nn.Conv2d(24,width,3,padding=1)
        self.blocks=nn.Sequential(*(Block(width) for _ in range(depth)))
        self.tail=nn.Conv2d(width,16,3,padding=1)
        nn.init.normal_(self.tail.weight,std=.001)
        nn.init.zeros_(self.tail.bias)

    def features(self,x,prior):
        detail=x-F.avg_pool2d(x,3,1,1,count_include_pad=False)
        h=torch.cat([x,detail*3,F.pixel_unshuffle(prior,2)],1)
        return self.blocks(self.head(h.contiguous(memory_format=torch.channels_last)))

    def forward(self,x,prior):
        return prior+F.pixel_shuffle(self.tail(self.features(x,prior)),2).float()


def palette(x):
    b,_,h,w=x.shape
    z=F.pad(x,(1,1,1,1))
    tiles=torch.stack([z[:,:,i:i+h,j:j+w] for i in range(3) for j in range(3)],2)
    return tiles.repeat_interleave(2,3).repeat_interleave(2,4)


class Ink(nn.Module):
    def __init__(self,width,depth):
        super().__init__()
        self.core=Core(width,depth)
        # One alpha correction, nine neighbouring colours and one free colour.
        self.aux=nn.Sequential(nn.Conv2d(width,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,44,1))
        nn.init.zeros_(self.aux[-1].bias)
        nn.init.normal_(self.aux[-1].weight,std=.005)

    def inherit(self,base):
        # Extra residual blocks start at identity, preserving V3 exactly at init.
        n=len(base.blocks)
        if len(self.core.blocks)<n:
            raise ValueError('Too few residual blocks')
        self.core.head.load_state_dict(base.head.state_dict())
        self.core.tail.load_state_dict(base.tail.state_dict())
        self.core.blocks[:n].load_state_dict(base.blocks.state_dict())
        for block in self.core.blocks[n:]:
            nn.init.zeros_(block.branch[-1].weight)
            nn.init.zeros_(block.branch[-1].bias)

    def forward(self,x,prior):
        h=self.core.features(x,prior)
        raw=prior+F.pixel_shuffle(self.core.tail(h),2).float()
        aux=F.pixel_shuffle(self.aux(h),2).float()
        alpha=aux[:,:1]+5*(raw[:,3:].detach().clamp(0,1)-.5)
        return raw,alpha,aux[:,1:]


def candidates(logits,pal):
    local=logits[:,:9].masked_fill(pal[:,3]<.999,-1.e4)
    return torch.cat((local,logits[:,9:]),1)


def decode(x,outputs):
    raw,alpha,logits=outputs
    p=valid(raw)
    a=x[:,3:]
    cutout=((a<.001)|(a>.999)).all((1,2,3),keepdim=True)
    opaque=(a>.999).all((1,2,3),keepdim=True)
    mask=(opaque|(alpha>=0)).float()
    pal=palette(x)
    choice=candidates(logits,pal).argmax(1,keepdim=True)
    local=pal[:,:3].gather(2,choice.clamp_max(8).unsqueeze(1).expand(-1,3,-1,-1,-1)).squeeze(2)
    pred=(p[:,:3]/p[:,3:].clamp_min(1/255)).clamp(0,1)
    def apply(rgb):
        return torch.where(cutout,torch.cat([rgb*mask,mask],1),p)
    return {'ink':apply(torch.where(choice==9,pred,local)),
            'shape':apply(pred),'snap':crisp(x,apply(pred)),'half':crisp(x,apply(pred),amount=.5)}


def build(record,device):
    if record['type']=='v2':
        if len(record['models'])!=2 or any(r['type']!='v3' for r in record['models']):
            raise ValueError('Expected two V2 models')
        return nn.ModuleList([build(r,device) for r in record['models']]).eval()
    cls={'v3':Core,'v4':Ink}[record['type']]
    w,d=record['size']
    if not (1<=w<=256 and 1<=d<=48):
        raise ValueError('Unexpected architecture')
    net=cls(w,d)
    net.load_state_dict(record['model'],strict=True)
    return net.to(device=device,memory_format=torch.channels_last).eval()


@torch.no_grad()
def _variants(net,x,prior):
    if isinstance(net,nn.ModuleList):
        p=(valid(net[0](x,prior))+valid(net[1](x,prior)))*.5
        return {'v2':p,'v2crisp':crisp(x,p)}
    if isinstance(net,Core):
        p=valid(net(x,prior))
        return {'v3':p,'v3crisp':crisp(x,p),'v3half':crisp(x,p,amount=.5)}
    return decode(x,net(x,prior))


@torch.no_grad()
def variants(net,x,prior):
    # Runtime tint stays in the game. Never bake a colour into a neutral source.
    neutral=(x[:,0:1]==x[:,1:2]) & (x[:,1:2]==x[:,2:3])
    gray=neutral.all((2,3),keepdim=True)
    out={}
    for key,v in _variants(net,x,prior).items():
        rgb=v[:,:3]
        out[key]=torch.cat((torch.where(gray,rgb.mean(1,keepdim=True),rgb),v[:,3:]),1)
    return out
