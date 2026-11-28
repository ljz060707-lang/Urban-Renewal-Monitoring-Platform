"""Standalone per-date SN7 presence candidate; no change or identity output."""
from __future__ import annotations

import hashlib
from pathlib import Path


def normalize_presence_rgb(images):
    """Preserve the training loader's CPU RGB uint8 -> float32 /255 order."""
    import torch
    if images.dtype != torch.uint8 or images.ndim != 4 or tuple(images.shape[1:]) != (3,256,256):
        raise ValueError('Expected Bx3x256x256 RGB uint8; no implicit resampling')
    return images.cpu().float()/255


def mask_presence_logits(logits,valid):
    import torch
    if valid.dtype != torch.bool or tuple(valid.shape) != tuple(logits.shape):
        raise ValueError('Explicit boolean Bx256x256 validity must match logits')
    valid=valid.to(logits.device)
    return dict(logits=logits.masked_fill(~valid,float('nan')),
                probability=logits.sigmoid().masked_fill(~valid,float('nan')),valid=valid)


def build_presence_model(architecture):
    """Construct the entire saved architecture without old checkpoints/downloads."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision.models import resnet34
    if architecture not in {'native_resnet34_presence_256','detail_resnet34_presence_256'}:
        raise ValueError('Unsupported presence architecture')

    class FPN(nn.Module):
        def __init__(self):
            super().__init__();self.project=nn.ModuleList([nn.Conv2d(c,32,1) for c in (64,64,128,256,512)])
            self.refine=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.ReLU())

        def forward(self,features,size):
            shape=features[0].shape[-2:]
            x=sum(F.interpolate(layer(f),size=shape,mode='bilinear',align_corners=False) for layer,f in zip(self.project,features))
            return F.interpolate(self.refine(x),size=size,mode='bilinear',align_corners=False)

    class Presence(nn.Module):
        def __init__(self):
            super().__init__();base=resnet34(weights=None)
            self.stem=nn.Sequential(base.conv1,base.bn1,base.relu);self.pool=base.maxpool
            self.layer1,self.layer2,self.layer3,self.layer4=base.layer1,base.layer2,base.layer3,base.layer4
            self.single=FPN();self.presence=nn.Conv2d(32,1,1)
            if architecture=='detail_resnet34_presence_256':
                self.detail=nn.Sequential(nn.Conv2d(35,32,3,padding=1,bias=False),nn.GroupNorm(4,32),nn.ReLU(),
                    nn.Conv2d(32,32,3,padding=1,bias=False),nn.GroupNorm(4,32),nn.ReLU(),nn.Conv2d(32,1,1))

        def forward(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            rgb=(x-mean)/std;a=self.stem(rgb);b=self.layer1(self.pool(a));c=self.layer2(b);d=self.layer3(c);e=self.layer4(d)
            features=self.single([a,b,c,d,e],x.shape[-2:]);out=self.presence(features)[:,0].float()
            if hasattr(self,'detail'):out=out+self.detail(torch.cat([features,rgb],1))[:,0].float()
            return out

    return Presence()


class NativePresenceAdapter:
    """Research per-date evidence for SN7-scale imagery, not physical absence."""
    def __init__(self,*,checkpoint,checkpoint_sha256,architecture,device='cpu'):
        import torch
        path=Path(checkpoint);h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
        if h.hexdigest()!=checkpoint_sha256:raise ValueError('Presence checkpoint SHA-256 mismatch')
        self.device=torch.device(device);self.model=build_presence_model(architecture)
        state=torch.load(path,map_location='cpu',weights_only=False)
        self.model.load_state_dict(state['model'],strict=True);del state
        self.model.to(self.device).eval()

    def predict(self,images,valid):
        import torch
        x=normalize_presence_rgb(images)
        if valid.dtype!=torch.bool or tuple(valid.shape)!=(x.shape[0],256,256):
            raise ValueError('Explicit boolean Bx256x256 validity required')
        # Match the validated CUDA recipe while restoring the caller's flags.
        with torch.backends.cudnn.flags(enabled=False,allow_tf32=False),torch.no_grad(),torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            logits=self.model(x.to(self.device)).float()
        return mask_presence_logits(logits,valid)
