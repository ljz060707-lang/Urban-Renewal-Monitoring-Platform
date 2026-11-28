"""Replay final private encoder on fixed TRAIN crops; diagnose demolition misses."""
import collections
import html
import json
import shutil
import traceback
import numpy as np
import torch
from scipy import ndimage
from PIL import Image, ImageDraw
import probe_private_encoder_full as e
import deterministic_fpn as det

t, m = e.t, e.m
SOURCE = m.ROOT / 'work/temporal_private_encoder_continue_20261128_v4'
OUT = m.ROOT / 'work/temporal_train_dem_regions_20261128_v1'


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2)
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
        m.b.tensors = m.e.recovery.slim_tensors
        assert json.loads((SOURCE/'MATCHED_AUDIT.json').read_text('utf8'))['passed']
        ckpath = SOURCE/'trainable/last.pth'
        digest = m.b.digest(ckpath)
        ck = torch.load(ckpath, map_location='cpu', weights_only=False)
        assert ck['updates'] == 2000 and ck['arm'] == 'trainable'
        model = e.PrivateEncoder(True).cuda().eval()
        det.install(model.private_single)
        for module, key in [(model.head,'head'), (model.private_single,'single'),
                            (model.private_presence,'presence'), (model.private_layer4,'layer4')]:
            module.load_state_dict(ck[key])
        del ck
        records = json.loads(t.PREP.read_text('utf8'))
        for r in records:
            assert r['row']['split'] == 'train'
            assert m.b.digest(r['row']['cache']) == r['receipt']['cache_sha256']
        samples = t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
        loader = torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0)
        counts = collections.defaultdict(lambda:np.zeros(4,dtype=np.int64))
        components=[]; windows=[]; best={}; probability=collections.defaultdict(list)
        for i,batch in enumerate(loader):
            d=m.b.to_device(batch)
            with torch.autocast('cuda'): pred=model(d['a'],d['b'])
            probs=pred['dem'].float().sigmoid().cpu().numpy()
            states=pred['state_logits'].argmax(1).cpu().numpy()
            gt=(d['dem']==1).cpu().numpy(); valid=(d['dv']>0).cpu().numpy()
            known=(((d['presence1']==0)|(d['presence1']==1))&((d['presence2']==0)|(d['presence2']==1))).cpu().numpy()
            for j in range(len(probs)):
                rec=records[i*2+j]; region=rec['receipt']['aoi']; ident=rec['row']['id']
                g=gt[j]&valid[j]; pp=probs[j]>=.5; vv=valid[j]
                c=np.array([(pp&g).sum(),(pp&~g&vv).sum(),(~pp&g).sum(),(~pp&~g&vv).sum()])
                counts[region]+=c; probability[region].extend(probs[j][g].tolist())
                labels,n=ndimage.label(g,structure=np.ones((3,3)))
                near=ndimage.binary_dilation(~known[j],iterations=3)
                for k in range(1,n+1):
                    mask=labels==k; size=int(mask.sum())
                    components.append(dict(aoi=region,id=ident,pixels=size,tp=int((mask&pp).sum()),
                        size_bin='1-16' if size<=16 else '17-64' if size<=64 else '65-256' if size<=256 else '257+',
                        near_unknown=bool((mask&near).any()),crop_border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())))
                row=dict(aoi=region,id=ident,window_index=i*2+j,receipt=rec['receipt'],
                    counts=dict(zip(['tp','fp','fn','tn'],c.tolist())),gt_argmax_counts=np.bincount(states[j][g],minlength=4).tolist())
                windows.append(row)
                if int(g.sum())>best.get(region,(-1,))[0]:
                    images=[(batch[key][j].numpy().transpose(1,2,0)*255).round().clip(0,255).astype('uint8') for key in ('a','b')]
                    best[region]=(int(g.sum()),row,images,g,pp,vv)
            if (i+1)%64==0:m.status(OUT,'auditing_train',batches=i+1,total_batches=len(loader))
        expected=json.loads((SOURCE/'trainable/RESULTS.json').read_text('utf8'))['final']['train']['metrics']
        summaries={}
        for region,c in counts.items():
            assert c.tolist()==[expected['aoi/'+region+'/dem'][k] for k in ['tp','fp','fn','tn']]
            parts=[r for r in components if r['aoi']==region]
            assert sum(r['pixels'] for r in parts)==int(c[0]+c[2])
            summaries[region]=dict(counts=dict(zip(['tp','fp','fn','tn'],c.tolist())),
                probability_quantiles=dict(zip(['p0','p25','p50','p75','p100'],np.quantile(probability[region],[0,.25,.5,.75,1]).tolist())),
                gt_component_pixels_by_size={b:sum(r['pixels'] for r in parts if r['size_bin']==b) for b in ['1-16','17-64','65-256','257+']},
                gt_argmax_counts=np.sum([r['gt_argmax_counts'] for r in windows if r['aoi']==region],axis=0).tolist())
        cases=[]
        for region,c in counts.items():
            if c[0]!=0:continue
            _,row,images,g,pp,vv=best[region]
            canvas=Image.new('RGB',(1024,290),'white');draw=ImageDraw.Draw(canvas)
            overlay=images[0].copy();overlay[g]=[255,255,0]
            err=images[1].copy();err[g&~pp]=[255,0,0];err[pp&~g&vv]=[0,255,255];err[pp&g]=[255,255,255]
            for k,(tile,label) in enumerate(zip([*images,overlay,err],['T1','T2','GT demolition yellow','FN red FP cyan TP white'])):
                canvas.paste(Image.fromarray(tile),(256*k,34));draw.text((256*k+3,17),label,fill='black')
            draw.text((3,1),region,fill='black')
            name=region+'.png';canvas.save(OUT/name);cases.append(dict(**row,file=name,selection='largest valid demolition support crop in each zero-TP TRAIN AOI'))
        assert m.b.digest(ckpath)==digest
        m.save(OUT/'REGIONS.json',summaries);m.save(OUT/'COMPONENTS.json',components);m.save(OUT/'WINDOWS.json',windows);m.save(OUT/'CASES.json',cases)
        m.save(OUT/'RESULTS.json',dict(complete=True,train_windows=len(records),zero_tp_aois=len(cases),exact_per_aoi_replay=True,
            checkpoint_sha256=digest,gt_changed=False,test_images_read=0,validation_images_read=0,production_qualified=False,
            scope='8-connected valid GT fragments, not independent buildings. Fixed threshold .5; quantiles diagnostic only. Selected panels are not representative prevalence.'))
        body='<meta charset="utf-8"><h1>TRAIN demolition zero-hit AOI review</h1><p>Largest valid GT demolition crop per zero-hit region. GT unchanged. Red: missed; cyan: false alarm.</p>'
        for case in cases:body+='<p>'+html.escape(case['id'])+'</p><img width="1024" src="'+case['file']+'">'
        (OUT/'review.html').write_text(body,encoding='utf8');shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete')
        print(json.dumps(dict(complete=True,zero_tp_aois=len(cases))),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
