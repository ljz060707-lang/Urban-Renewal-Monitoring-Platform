"""Native-stable endpoint review; fixed-threshold counts and worst-error panels."""
from pathlib import Path
import argparse,collections,html,importlib.util,json,shutil,traceback
import numpy as np
import torch
from PIL import Image,ImageDraw

spec=importlib.util.spec_from_file_location('regions',Path(__file__).with_name('evaluate_presence_regions.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
t,m=e.t,e.m
SOURCE=m.ROOT/'work/temporal_native_stable_20261128_v1'
OUT=m.ROOT/'work/temporal_native_stable_review_20261128_v1'

def panel(path,record,images,gt,valid,parent,candidate):
    canvas=Image.new('RGB',(1280,302),'white');draw=ImageDraw.Draw(canvas)
    tiles=[images[0],images[1],images[1].copy(),images[1].copy(),images[1].copy()]
    tiles[2][gt&valid]=[255,255,0]
    for tile,pred in [(tiles[3],parent),(tiles[4],candidate)]:
        tile[pred&~gt&valid]=[0,255,255]
        tile[~pred&gt&valid]=[255,0,0]
        tile[pred&gt&valid]=[255,255,255]
    labels=['T1','T2','GT yellow','Parent: TP white FP cyan FN red','Candidate: same colors']
    for i,(tile,label) in enumerate(zip(tiles,labels)):
        canvas.paste(Image.fromarray(tile),(i*256,44));draw.text((i*256+3,27),label,fill='black')
    draw.text((3,5),record['task']+' '+record['error']+' '+record['id'][-70:]+' q'+str(record['quadrant']),fill='black')
    canvas.save(path)

@torch.no_grad()
def main():
    global SOURCE,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default=str(SOURCE))
    parser.add_argument('--out',default=str(OUT))
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--flat',action='store_true')
    args=parser.parse_args();SOURCE=Path(args.source);OUT=Path(args.out)
    assert json.loads((SOURCE/'STATUS.json').read_text('utf8'))['stage']=='complete'
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        checkpoint=(SOURCE if args.flat else SOURCE/'trainable_fpn')/'last.pth';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert ck['updates']==args.updates and m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        candidate=t.PresenceFeatures(m.load_parent(),'trainable_fpn').cuda().eval()
        candidate.head.load_state_dict(ck['head']);candidate.private_single.load_state_dict(ck['single']);candidate.private_presence.load_state_dict(ck['presence']);del ck
        parent=m.load_parent().eval()
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        windows=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        loader=torch.utils.data.DataLoader(m.b.Pairs(windows),batch_size=2,num_workers=0)
        counts=collections.defaultdict(lambda:np.zeros(4,np.int64));confusion=np.zeros((4,4),np.int64)
        details=[];best={}
        for i,batch in enumerate(loader):
            d=m.b.to_device(batch)
            with torch.autocast('cuda'):old=parent(d['a'],d['b']);new=candidate(d['a'],d['b'])
            target,known=t.r.j.targets(d);pred_state=new['state_logits'].argmax(1)
            confusion+=torch.bincount((target[known]*4+pred_state[known]),minlength=16).reshape(4,4).cpu().numpy()
            for task,mask in [('new','dv'),('dem','dv'),('stable','sv')]:
                gt=(d[task]==1).cpu().numpy();valid=(d[mask]>0).cpu().numpy()
                preds={label:(v[task].float().sigmoid()>=.5).cpu().numpy() for label,v in [('parent',old),('candidate',new)]}
                for j,ident in enumerate(batch['id']):
                    record=dict(id=ident,quadrant=int(batch['quadrant'][j]),task=task)
                    for label,pred in preds.items():
                        pp=pred[j];gg=gt[j];vv=valid[j]
                        c=np.array([int((pp&gg&vv).sum()),int((pp&~gg&vv).sum()),int((~pp&gg&vv).sum()),int((~pp&~gg&vv).sum())])
                        counts[label+'/'+task]+=c;record[label]=dict(zip(('tp','fp','fn','tn'),c.tolist()))
                    details.append(record)
                    for error in ('fp','fn'):
                        key=task+'_'+error;score=record['candidate'][error]
                        if score>best.get(key,(-1,))[0]:
                            images=[(batch[k][j].numpy().transpose(1,2,0)*255).round().astype('uint8') for k in ('a','b')]
                            best[key]=(score,dict(record,error=error),images,gt[j],valid[j],preds['parent'][j],preds['candidate'][j])
            if (i+1)%64==0:m.status(OUT,'reviewing',batches=i+1,total_batches=len(loader))
        metrics={k:m.b.old.scores(v) for k,v in counts.items()}
        expected=json.loads(((SOURCE if args.flat else SOURCE/'trainable_fpn')/'RESULTS.json').read_text('utf8'))['final']['validation']['metrics']
        parent_expected=json.loads((m.ROOT/'work/temporal_presence_features_20261128_v1/PARENT.json').read_text('utf8'))['metrics']
        for task in ('new','dem','stable'):
            assert metrics['candidate/'+task]==expected['sn7/'+task]
            assert metrics['parent/'+task]==parent_expected['sn7/'+task]
        cases=[]
        for key,(_,record,*images) in best.items():
            panel(OUT/(key+'.png'),record,*images);cases.append(dict(record,file=key+'.png',selection='largest candidate pixel error; not representative prevalence'))
        m.save(OUT/'CASES.json',cases);m.save(OUT/'WINDOW_ERRORS.json',details)
        m.save(OUT/'RESULTS.json',dict(complete=True,metrics=metrics,argmax_confusion_rows_gt_columns_prediction=confusion.tolist(),
            state_order=['background','new','dem','stable'],confusion_mask='unchanged joint known+valid+dv+sv; differs from full stable evaluation',
            checkpoint_sha256=m.b.digest(checkpoint),parent_sha256=m.a.PARENT_SHA,
            original_metrics_exact_replay=True,validation_windows=len(windows),test_images_read=0,evaluation_images_read=0,gt_changed=False))
        shutil.copy2(__file__,OUT/'source.py')
        body='<meta charset="utf-8"><h1>stable监督终点同图复核</h1><p>固定0.5阈值。白色命中、青色误报、红色漏判。按候选模型像素错误最大选图，不代表总体发生率，不能据此改GT。</p>'
        for case in cases:body+='<p>'+html.escape(json.dumps(case,ensure_ascii=False))+'</p><img width="1280" src="'+case['file']+'">'
        (OUT/'review.html').write_text(body,encoding='utf8');m.status(OUT,'complete',production_qualified=False)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise

if __name__=='__main__':main()
