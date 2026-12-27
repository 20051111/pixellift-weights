"""Pixel-art postprocessing for premultiplied [B,4,H,W] tensors. Never use HR targets."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def crisp(x,p,amount=1.,sharp=0.):
    # Keep translucent materials soft. Restore coverage on fully opaque blocks.
    a=x[:,3:]
    solid=(a>=.999).all((1,2,3),keepdim=True)
    binary=((a<=.001)|(a>=.999)).all((1,2,3),keepdim=True)
    alpha=p[:,3:]
    mask=torch.where(solid,1.,(alpha>=.5).float())
    rgb=p[:,:3]/alpha.clamp_min(1/255)
    # A normalized five-pixel cross excludes invisible pixels from local colour.
    cross=torch.tensor([[0,1,0],[1,4,1],[0,1,0]],device=p.device,dtype=p.dtype)
    blurred=F.conv2d(p,cross.expand(4,1,3,3),padding=1,groups=4)
    blur=blurred[:,:3]/blurred[:,3:].clamp_min(1e-5)
    boosted=(rgb + (rgb-blur).clamp(-.17,.17)*sharp).clamp(0,1)
    # Project onto a source palette local to each low-resolution site. Match in
    # straight RGB space and never borrow RGB from transparency.
    b,c,h,w=x.shape
    colors=F.unfold(x,3,padding=1).reshape(b,4,9,h,w)
    colors=colors.repeat_interleave(2,3).repeat_interleave(2,4)
    distance=((colors[:,:3]-boosted.unsqueeze(2))**2).mean(1)
    distance.masked_fill_(colors[:,3]<.999,10.)
    err,index=distance.min(1,keepdim=True)
    chosen=colors[:,:3].gather(2,index.unsqueeze(1).expand(-1,3,-1,-1,-1)).squeeze(2)
    weight=amount*(1-(err.sqrt()-.14).clamp_min(0)*3).clamp(0,1)
    out=boosted.lerp(chosen,weight)
    out=torch.cat((out*mask,mask),1)
    return torch.where(binary,out,p)
