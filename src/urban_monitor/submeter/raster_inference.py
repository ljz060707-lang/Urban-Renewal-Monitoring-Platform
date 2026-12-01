"""Portable retained B0/E3 inference with a source-global tile lattice.

Scheduling is batched; checkpoints, normalization and decision threshold stay
explicit. This module has no city paths, dates, training or checkpoint discovery.
"""
from __future__ import annotations
import bisect
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import numpy as np


def positions(length, side=256, stride=192):
    if length < side:
        return [0]
    return sorted(set(range(0, length-side+1, stride)) | {length-side})


def touching_positions(length, start, stop, side=256, stride=192):
    values=positions(length,side,stride)
    return values[bisect.bisect_right(values,start-side):bisect.bisect_left(values,stop)]


def source_blocks(width, height, core=2304):
    """Each core pixel has exactly one owner; context uses the GLOBAL lattice."""
    for row in range(0,height,core):
        for col in range(0,width,core):
            h,w=min(core,height-row),min(core,width-col)
            xs=touching_positions(width,col,col+w);ys=touching_positions(height,row,row+h)
            x0,y0=min(xs),min(ys);x1,y1=min(width,max(xs)+256),min(height,max(ys)+256)
            yield dict(id=f'r{row:07d}_c{col:07d}',col=col,row=row,width=w,height=h,
                       x0=x0,y0=y0,x1=x1,y1=y1,xs=xs,ys=ys)


def fusion_weight():
    x=np.minimum(np.minimum(np.arange(256)+1,256-np.arange(256))/32,1).astype('float32')
    return x[:,None]*x[None,:]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def verify_bundle(root):
    root=Path(root).resolve();m=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    for name,digest in m['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('Model bundle mismatch: '+name)
    for role,r in m['models'].items():
        if sha(root/r['path'])!=r['sha256']:raise ValueError('Checkpoint mismatch: '+role)
    return m


def direct_grid(pe,size):
    import torch
    h,w=size;device=pe.positional_encoding_gaussian_matrix.device
    yy=(torch.arange(h,device=device,dtype=torch.float32)+.5)/h
    xx=(torch.arange(w,device=device,dtype=torch.float32)+.5)/w
    return pe._pe_encoding(torch.stack((xx[None,:].expand(h,w),yy[:,None].expand(h,w)),-1)).permute(2,0,1)


class RetainedModels:
    def __init__(self,root,batch=16,load_facade=True):
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch
        self.torch=torch;self.root=Path(root).resolve();self.manifest=verify_bundle(root)
        self.batch=int(batch);self.forwards={'roof':0,'facade':0};self.tiles={'roof':0,'facade':0}
        torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
        sys.path.insert(0,str(self.root/'code/RSBuilding'))
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmengine.runner.checkpoint import load_checkpoint
        import opencd.models
        import opencd.datasets
        from opencd.registry import MODELS
        init_default_scope('opencd')
        config=Config.fromfile(str(self.root/self.manifest['roof_config']))
        self.roof=MODELS.build(config.model)
        load_checkpoint(self.roof,str(self.root/self.manifest['models']['roof']['path']),map_location='cpu',strict=True)
        self.roof.cuda().eval().requires_grad_(False)
        self.roof.decode_head.pe_emb.forward=types.MethodType(direct_grid,self.roof.decode_head.pe_emb)
        self.facade=None
        if load_facade:
            factory=self.root/self.manifest['facade_factory']
            spec=importlib.util.spec_from_file_location('retained_e3_factory',factory)
            tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
            self.facade=tr.make_s_model(self.root)
            cp=torch.load(self.root/self.manifest['models']['facade']['path'],map_location='cpu')
            if cp['successful_steps']!=120:raise ValueError('E3 step mismatch')
            self.facade.load_state_dict(cp['S'],strict=True)
            self.facade.set_stage('frozen').cuda().eval().requires_grad_(False)
            self.facade.b0.decode_head.pe_emb.forward=types.MethodType(direct_grid,self.facade.b0.decode_head.pe_emb)
            self.facade_normalize=tr._adapter(self.root).normalize_rgb

    def roof_batch(self,tiles):
        torch=self.torch
        from mmseg.structures import SegDataSample
        data=torch.from_numpy(np.stack(tiles).transpose(0,3,1,2).copy())
        bgr=data[:,[2,1,0]];six=torch.cat([bgr,bgr],1)
        samples=[]
        for _ in tiles:
            s=SegDataSample();s.set_metainfo(dict(img_shape=(256,256),ori_shape=(256,256),padding_size=[0,0,0,0]));samples.append(s)
        with torch.inference_mode():
            d=self.roof.data_preprocessor({'inputs':list(six),'data_samples':samples},training=False)
            with torch.autocast('cuda',dtype=torch.float16):out=self.roof._forward(d['inputs'],d['data_samples'])
            p=out[:,0].sigmoid().float().cpu().numpy()
        if not np.isfinite(p).all():raise FloatingPointError('Non-finite B0 prediction')
        self.forwards['roof']+=1;self.tiles['roof']+=len(tiles)
        return p

    def facade_batch(self,tiles):
        if self.facade is None:raise RuntimeError('E3 not loaded')
        torch=self.torch
        rgb=torch.from_numpy(np.stack(tiles).transpose(0,3,1,2).copy()).cuda()
        with torch.inference_mode():
            p=self.facade(self.facade_normalize(rgb))['facade_logits'][:,0].sigmoid().cpu().numpy()
        if not np.isfinite(p).all():raise FloatingPointError('Non-finite E3 prediction')
        self.forwards['facade']+=1;self.tiles['facade']+=len(tiles)
        return p

    def roof_context(self,rgb,block,refine=False):
        """Return fusion in context coordinates, plus TTA disagreement.

        Adaptive flips are optional, separately recorded and never silently used
        as the historical baseline. Selection depends only on each native tile.
        """
        h,w=rgb.shape[:2];h=max(256,h);w=max(256,w)
        padded=np.zeros((h,w,3),np.uint8);padded[:rgb.shape[0],:rgb.shape[1]]=rgb
        total=np.zeros((h,w),np.float32);den=total.copy();disagreement=total.copy()
        coords=[(y-block['y0'],x-block['x0']) for y in block['ys'] for x in block['xs']]
        weight=fusion_weight();refined=0
        for i in range(0,len(coords),self.batch):
            chunk=coords[i:i+self.batch];tiles=[padded[y:y+256,x:x+256] for y,x in chunk]
            pred=self.roof_batch(tiles);delta=np.zeros_like(pred)
            if refine:
                # Hard native windows: ambiguous foreground, not arbitrary
                # globally smoothed states. The unrefined probability is kept.
                hard=[k for k,p in enumerate(pred) if .30<float(p.max())<.90 or int(((p>.35)&(p<.65)).sum())>128]
                if hard:
                    accum=pred[hard].copy();minimum=accum.copy();maximum=accum.copy()
                    for axes in [(0,),(1,),(0,1)]:
                        q=self.roof_batch([np.flip(tiles[k],axes).copy() for k in hard])
                        q=np.flip(q,tuple(a+1 for a in axes)).copy()
                        accum+=q;minimum=np.minimum(minimum,q);maximum=np.maximum(maximum,q)
                    pred[hard]=accum/4;delta[hard]=maximum-minimum;refined+=len(hard)
            for k,(y,x) in enumerate(chunk):
                total[y:y+256,x:x+256]+=pred[k]*weight
                disagreement[y:y+256,x:x+256]+=delta[k]*weight
                den[y:y+256,x:x+256]+=weight
        sy=block['row']-block['y0'];sx=block['col']-block['x0'];core=(slice(sy,sy+block['height']),slice(sx,sx+block['width']))
        if not (den[core]>0).all():raise RuntimeError('Tile fusion left uncovered core pixels')
        return total[core]/den[core],disagreement[core]/den[core],refined

    def facade_core(self,source,block,batch=4):
        """512-pixel global E3 lattice; no facade subtraction from B0 roofs."""
        from rasterio.windows import Window
        h,w=block['height'],block['width'];out=np.zeros((h,w),np.float32)
        coords=[(y,x) for y in range(block['row']//512*512,block['row']+h,512)
                       for x in range(block['col']//512*512,block['col']+w,512)]
        for i in range(0,len(coords),batch):
            chunk=coords[i:i+batch];tiles=[]
            for y,x in chunk:
                tiles.append(source.read([1,2,3],window=Window(x,y,512,512),boundless=True,fill_value=0).transpose(1,2,0))
            pred=self.facade_batch(tiles)
            for p,(y,x) in zip(pred,chunk):
                y0=max(y,block['row']);x0=max(x,block['col']);y1=min(y+512,block['row']+h);x1=min(x+512,block['col']+w)
                out[y0-block['row']:y1-block['row'],x0-block['col']:x1-block['col']]=p[y0-y:y1-y,x0-x:x1-x]
        return out

    def context_core(self,source,block,scale):
        """Wider-context score on a global integer downsampling lattice.

        Diagnostic only: no replacement of native roof boundaries. Interpolate
        with a coarse halo so outputs do not depend on core ownership edges.
        """
        import cv2
        from rasterio.windows import Window
        from rasterio.enums import Resampling
        if scale not in (2,4):raise ValueError('Context scale must be 2 or 4')
        cw=(source.width+scale-1)//scale;ch=(source.height+scale-1)//scale
        col,row=block['col'],block['row'];w,h=block['width'],block['height']
        lo_x=max(0,col//scale-1);hi_x=min(cw,(col+w+scale-1)//scale+1)
        lo_y=max(0,row//scale-1);hi_y=min(ch,(row+h+scale-1)//scale+1)
        xs=touching_positions(cw,lo_x,hi_x);ys=touching_positions(ch,lo_y,hi_y)
        x0,y0=min(xs),min(ys);ww=max(xs)+256-x0;hh=max(ys)+256-y0
        total=np.zeros((hh,ww),np.float32);den=total.copy();weight=fusion_weight()
        coords=[(y,x) for y in ys for x in xs]
        for i in range(0,len(coords),self.batch):
            chunk=coords[i:i+self.batch]
            tiles=[source.read([1,2,3],window=Window(x*scale,y*scale,256*scale,256*scale),
                out_shape=(3,256,256),boundless=True,fill_value=0,resampling=Resampling.average).transpose(1,2,0) for y,x in chunk]
            predictions=self.roof_batch(tiles)
            for q,(y,x) in zip(predictions,chunk):
                total[y-y0:y-y0+256,x-x0:x-x0+256]+=q*weight
                den[y-y0:y-y0+256,x-x0:x-x0+256]+=weight
        q=np.divide(total,den,out=np.zeros_like(total),where=den>0)
        up=cv2.resize(q,(ww*scale,hh*scale),interpolation=cv2.INTER_LINEAR)
        a=row-y0*scale;b=col-x0*scale
        return up[a:a+h,b:b+w]
