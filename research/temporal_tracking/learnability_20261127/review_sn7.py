"""Read-only SN7 support review and failure panels, train/validation only."""
from pathlib import Path
import collections, importlib.util, json, re
import numpy as np
import torch
from PIL import Image, ImageDraw

spec = importlib.util.spec_from_file_location('learnability', Path(__file__).with_name('run.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUT = m.ROOT/'work/temporal_sn7_review_20261127_v1'


def aoi(ident):
    return re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)', ident)[1]


def panel(path, title, images, masks):
    canvas = Image.new('RGB', (1024, 300), 'white'); draw = ImageDraw.Draw(canvas)
    labels = ['T1', 'T2', 'GT raw=yellow valid=red', 'prediction=cyan GT=red']
    tiles = [images[0], images[1], images[1].copy(), images[1].copy()]
    tiles[2][masks[0]] = [255, 255, 0]; tiles[2][masks[1]] = [255, 0, 0]
    tiles[3][masks[2]] = [0, 255, 255]; tiles[3][masks[1]] = [255, 0, 0]
    tiles[3][masks[1] & masks[2]] = [255, 255, 255]
    for i, tile in enumerate(tiles):
        canvas.paste(Image.fromarray(tile.astype('uint8')).resize((256, 256)), (i*256, 42))
        draw.text((i*256+4, 24), labels[i], fill='black')
    draw.text((4, 3), title, fill='black'); canvas.save(path)


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2); torch.backends.cudnn.enabled=False
    m.b.tensors=m.e.recovery.slim_tensors
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    rows=[r for r in rows if r['dataset']=='sn7' and r['split'] in ('train','validation')]
    audit=json.loads((m.ROOT/'work/temporal_event_support_audit_20261127/ROWS.json').read_text('utf8'))
    groups=collections.defaultdict(collections.Counter)
    for r in audit:
        if r['dataset']=='sn7':
            g=groups[(r['split'],aoi(r['id']))]
            for key in ('new_valid','dem_valid','new_raw','dem_raw'):g[key]+=r[key]
            g['records']+=1
    old=json.loads((m.ROOT/'work/temporal_learnability_20261127_v1/sn7/TRAIN_WINDOWS.json').read_text('utf8'))
    coverage=collections.Counter(aoi(r['id']) for r in old)
    m.save(OUT/'SUPPORT.json',dict(by_aoi={str(k):dict(v) for k,v in groups.items()},
        small_fit_aoi_counts=dict(coverage),small_fit_unique_aois=len(coverage),train_aois=sum(k[0]=='train' for k in groups)))
    model=m.DirectionModel(m.load_parent(),'decoder').cuda()
    checkpoint=m.ROOT/'work/temporal_learnability_20261127_v1/sn7/decoder/last.pth'
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.head.load_state_dict(payload['head']);model.decoder.load_state_dict(payload['decoder']);del payload
    model.eval();best={};errors=[]
    windows=m.b.old.expand_validation([r for r in rows if r['split']=='validation'])
    loader=torch.utils.data.DataLoader(m.b.Pairs(windows),batch_size=2,num_workers=0)
    with torch.no_grad():
        for bi,batch in enumerate(loader):
            data=m.b.to_device(batch)
            with torch.autocast('cuda'):out=model(data['a'],data['b'])
            for j,ident in enumerate(batch['id']):
                mask=((data['valid'][j]>0)&(data['dv'][j]>0)).cpu().numpy()
                images=[(batch[k][j].numpy().transpose(1,2,0)*255).round().astype('uint8') for k in ('a','b')]
                for task in ('new','dem'):
                    raw=data[task][j].cpu().numpy()>0;gt=raw&mask
                    pred=(out[task][j].float().cpu().numpy()>=0)&mask
                    counts=dict(tp=int((pred&gt).sum()),fp=int((pred&~gt).sum()),fn=int((~pred&gt).sum()),valid_positive=int(gt.sum()))
                    record=dict(id=ident,quadrant=int(batch['quadrant'][j]),task=task,**counts)
                    errors.append(record)
                    for error in ('fn','fp'):
                        key=task+'_'+error
                        if counts[error]>best.get(key,(-1,))[0]:
                            best[key]=(counts[error],record,images,[raw,gt,pred])
            if bi%64==0:print('REVIEW',bi,len(loader),flush=True)
    cases=[]
    for key,(score,record,images,masks) in best.items():
        panel(OUT/(key+'.png'),key+' '+record['id'][-40:]+' count='+str(score),images,masks)
        cases.append(dict(file=key+'.png',selection='largest validation pixel error; not representative prevalence',**record))
    for task in ('new','dem'):
        entries=[r for r in old if r['target']==task]
        for index in (0,len(entries)-1):
            r=entries[index]
            with np.load(r['cache']) as z:
                ar={k:z[k][r['y']:r['y']+256,r['x']:r['x']+256] for k in ('a','b','valid','dv',task)}
            raw=ar[task]>0;gt=raw&(ar['valid']>0)&(ar['dv']>0)
            name='train_'+task+'_'+str(index)+'.png'
            panel(OUT/name,name+' valid_pixels='+str(int(gt.sum())),[ar['a'],ar['b']],[raw,gt,np.zeros_like(gt)])
            cases.append(dict(file=name,id=r['id'],split='train',valid_positive=int(gt.sum()),selection='first/last preselected event crop; not human-confirmed events'))
    m.save(OUT/'CASES.json',cases);m.save(OUT/'VALIDATION_ERRORS.json',errors)
    m.save(OUT/'RECEIPT.json',dict(completed=True,checkpoint_sha256=m.b.digest(checkpoint),validation_windows=len(windows),
        test_images_read=0,evaluation_images_read=0,labels_modified=False,physical_events_confirmed=False))
    body='<meta charset="utf-8"><h1>SN7 有效事件与失败影像复核</h1><p>黄色为原始事件标签，红色为有效GT，青色为预测，白色为命中。图像不能单独确认物理拆除。极端失败案例不代表总体发生率。</p>'
    for case in cases:body+='<p>'+case['file']+'</p><img width="1024" src="'+case['file']+'">'
    (OUT/'review.html').write_text(body,encoding='utf8')


if __name__=='__main__':main()
