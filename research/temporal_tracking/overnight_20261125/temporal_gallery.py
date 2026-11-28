"""GT-selected four-date SpaceNet7 presence example, separate from full scores."""
from pathlib import Path
import collections
import hashlib
import json
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from train import WORK, save_json, temporal_stability_counts

OUT=WORK/'report/temporal_case'


def choose(rows):
    OUT.mkdir(parents=True,exist_ok=True)
    destination=OUT/'SELECTION.json'
    if destination.exists():return json.loads(destination.read_text(encoding='utf-8'))
    groups=collections.defaultdict(list)
    for row in rows:
        if row['dataset']!='sn7' or row['split']!='validation':continue
        match=re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)',row['id'])
        assert match is not None
        aoi,t1,t2,y,x=match.groups();assert t1<t2
        with np.load(row['cache']) as z:stable=(z['stable']>0)&(z['sv']>0)
        for q in range(4):
            yy=(q//2)*256;xx=(q%2)*256
            mask=stable[yy:yy+256,xx:xx+256]
            if mask.shape==(256,256):groups[(aoi,y,x,q)].append((t1,t2,row,q,mask))
    eligible=[]
    for key,records in groups.items():
        ordered=sorted(records,key=lambda r:r[0])
        for i in range(len(ordered)-2):
            chain=ordered[i:i+3]
            if any(chain[j][1]!=chain[j+1][0] for j in range(2)):continue
            common=np.logical_and.reduce([r[4] for r in chain])
            pixels=int(common.sum())
            if pixels:
                tie=hashlib.sha256(repr((key,chain[0][0])).encode()).hexdigest()
                eligible.append((pixels,tie,chain,common))
    assert eligible
    pixels,_,chain,common=max(eligible,key=lambda r:(r[0],r[1]))
    dates=[chain[0][0]]+[r[1] for r in chain]
    result=dict(dataset='sn7',split='validation',source_months=dates,
        intervals=[dict(row=r[2],quadrant=r[3],month1=r[0],month2=r[1]) for r in chain],
        persistent_gt_pixels=pixels,selection='largest GT-persistent area among three linked validation intervals; deterministic hash tie; no model predictions used',
        scope='Four source-composite months, native256 window at about4m; not exact acquisition days or whole-building identity accuracy')
    np.save(OUT/'persistent_gt.npy',common)
    save_json(destination,result)
    return result


@torch.no_grad()
def capture(model,rows,label):
    model.eval()
    selection=choose(rows)
    mask=np.load(OUT/'persistent_gt.npy')
    probabilities=[];images=[];observations=[]
    for i,item in enumerate(selection['intervals']):
        q=item['quadrant'];y=(q//2)*256;x=(q%2)*256
        with np.load(item['row']['cache']) as z:
            a=z['a'][y:y+256,x:x+256];b=z['b'][y:y+256,x:x+256]
            valid=(z['stable'][y:y+256,x:x+256]>0)&(z['sv'][y:y+256,x:x+256]>0)
        aa=torch.from_numpy(a.transpose(2,0,1).copy()).float().cuda()[None]/255
        bb=torch.from_numpy(b.transpose(2,0,1).copy()).float().cuda()[None]/255
        with torch.autocast('cuda'):out=model(aa,bb)
        p1=out['presence1'].float().sigmoid()[0].cpu().numpy()
        p2=out['presence2'].float().sigmoid()[0].cpu().numpy()
        if i==0:probabilities.append(p1);images.append(a)
        probabilities.append(p2);images.append(b)
        observations.append((item['month1'],item['month2'],p1>=.5,p2>=.5,valid))
    probabilities=np.stack(probabilities);images=np.stack(images)
    assert np.isfinite(probabilities).all() and probabilities.shape==(4,256,256)
    assert ((probabilities>=0)&(probabilities<=1)).all()
    pred=probabilities>=.5
    absent=(~pred[:,mask]).sum(axis=1)
    flip=int((pred[1:,mask]!=pred[:-1,mask]).sum())
    original_flips,original_missing,groups=temporal_stability_counts({'selected':observations})
    assert groups==1 and int(original_flips[1])==flip
    assert int(original_missing[1])==int(absent.sum())
    assert int(original_flips.sum())==int(mask.sum())*3
    assert int(original_missing.sum())==int(mask.sum())*4
    np.savez_compressed(OUT/(label+'.npz'),presence=probabilities)
    if not (OUT/'source_rgb.npz').exists():np.savez_compressed(OUT/'source_rgb.npz',images=images)
    else:
        with np.load(OUT/'source_rgb.npz') as z:assert np.array_equal(images,z['images'])
    receipt=dict(model=label,source_months=selection['source_months'],persistent_gt_pixels=int(mask.sum()),
        missing_pixels_by_date=list(map(int,absent)),pixel_date_observations=int(mask.sum())*4,
        missing_rate=float(absent.sum()/(mask.sum()*4)),flicker_rate=flip/(mask.sum()*3),
        exact_frozen_temporal_count_crosscheck=True,
        scope='GT-selected illustration using paired single-window inference; full-dataset scores remain separate')
    save_json(OUT/(label+'.json'),receipt)
    return receipt


def render(labels):
    selection=json.loads((OUT/'SELECTION.json').read_text(encoding='utf-8'))
    with np.load(OUT/'source_rgb.npz') as z:images=z['images']
    mask=np.load(OUT/'persistent_gt.npy')
    width=220+4*300;height=100+(1+len(labels))*310+100
    canvas=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(canvas)
    def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
    draw.text((18,10),'SpaceNet7 固定GT持续建筑示例（约4米；仅案例，不代表总体精度）',font=font(23),fill='black')
    for j,month in enumerate(selection['source_months']):
        draw.text((235+j*300,56),month.replace('_','-')+' 来源月',font=font(20),fill='black')
    draw.text((12,150),'原始影像',font=font(22),fill='black')
    draw.text((12,185),'黄线＝持续建筑GT',font=font(16),fill='#555555')
    # Four-neighbour inner boundary; no inference or guessed footprint geometry.
    inner=mask.copy()
    inner[1:]&=mask[:-1];inner[:-1]&=mask[1:];inner[:,1:]&=mask[:,:-1];inner[:,:-1]&=mask[:,1:]
    boundary=mask&~inner
    for j,a in enumerate(images):
        panel=a.copy();panel[boundary]=(255,220,25)
        canvas.paste(Image.fromarray(panel).resize((290,290)),(220+j*300,100))
    index=[]
    titles={'baseline':'基线','factorized':'逐期语义分支','factorized_scan':'语义分支＋扫描','extended_factorized':'额外续训'}
    for i,label in enumerate(labels):
        top=100+(i+1)*310
        with np.load(OUT/(label+'.npz')) as z:pred=z['presence']>=.5
        receipt=json.loads((OUT/(label+'.json')).read_text(encoding='utf-8'))
        draw.text((12,top+45),titles.get(label,label),font=font(20),fill='black')
        draw.text((12,top+90),f'案例跳变 {receipt["flicker_rate"]*100:.1f}%',font=font(17),fill='black')
        draw.text((12,top+120),f'案例漏判 {receipt["missing_rate"]*100:.1f}%',font=font(17),fill='black')
        for j,a in enumerate(images):
            gray=np.repeat(np.mean(a,axis=2,keepdims=True),3,axis=2).astype('uint8')
            panel=(gray*.5+100).astype('uint8')
            panel[mask&pred[j]]=(35,180,95);panel[mask&~pred[j]]=(235,65,70)
            canvas.paste(Image.fromarray(panel).resize((290,290)),(220+j*300,top))
        index.append(receipt)
    bottom=height-90
    draw.text((15,bottom),'绿＝持续GT区域被判有建筑；红＝被漏判无建筑；灰＝本例不评价。样本按GT面积选择，未按改进挑选。',font=font(17),fill='black')
    draw.text((15,bottom+30),'按首区间前期＋各区间后期串联，与统计定义一致；月份为来源合成月，不推断物理事件或整栋身份。',font=font(17),fill='black')
    canvas.save(OUT/'four_date_presence.png')
    save_json(OUT/'GALLERY_INDEX.json',dict(models=index,source_months=selection['source_months'],
        image='temporal_case/four_date_presence.png',selection=selection['selection'],native_resolution_m=4))


if __name__=='__main__':
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    result=choose(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='intervals'},indent=2))
