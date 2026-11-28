"""Correct BANDON val binary encoding without touching training or its monitor.

The author val list points at labels (0/255), whereas train points at
labels_unch0ch1ig255 (0/1/255). Open-CD's BANDON config explicitly applies
format_seg_map='to_binary' to val. Original caches and checkpoints stay frozen.
"""
from pathlib import Path
import collections
import hashlib
import json
import shutil
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from train import WORK, Pairs, StateModel, evaluate, expand_validation, save_json, scores, loss_function, MASK_KEYS

OUT = WORK / 'bandon_validation_correction'
KEYS = ('cd', 'valid', 'dv', 'stable', 'sv')


def label_path(row):
    return OUT / 'labels' / (row['id'] + '.npz')


def prepare():
    receipt = OUT / 'PREPARED.json'
    if receipt.exists():
        return json.loads(receipt.read_text(encoding='utf-8'))
    OUT.mkdir(exist_ok=True)
    (OUT / 'labels').mkdir(exist_ok=True)
    rows = [r for r in json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
            if r['dataset']=='bandon' and r['split']=='validation']
    groups=collections.defaultdict(list)
    for row in rows:groups[row['sources'][2]].append(row)
    totals=collections.defaultdict(lambda:dict(support=0,pixels=0))
    sources=[]
    for source, records in groups.items():
        raw_bytes=Path(source).read_bytes()
        import io
        with Image.open(io.BytesIO(raw_bytes)) as im:c=np.asarray(im).copy()
        assert set(np.unique(c)).issubset({0,255}), source
        sources.append(dict(path=source,sha256=hashlib.sha256(raw_bytes).hexdigest(),
                            changed_pixels=int((c==255).sum()),values=list(map(int,np.unique(c)))))
        for row in records:
            y,x=map(int,row['id'].rsplit('_',2)[-2:])
            with np.load(row['cache']) as z:p1=z['presence1'];p2=z['presence2']
            changed=c[y:y+p1.shape[0],x:x+p1.shape[1]]==255
            valid=(p1!=255)&(p2!=255)
            a=dict(cd=changed,valid=valid,dv=valid&~changed,
                   stable=valid&~changed&(p1==1)&(p2==1),
                   sv=valid&((p1==p2)|changed))
            np.savez_compressed(label_path(row),**{k:v.astype('uint8') for k,v in a.items()})
            for task,mask in (('cd','valid'),('new','dv'),('dem','dv'),('stable','sv')):
                target=a[task] if task in a else np.zeros_like(valid)
                totals['bandon/'+task]['support']+=int((target&a[mask]).sum())
                totals['bandon/'+task]['pixels']+=int(a[mask].sum())
            totals['bandon/stable_event_false_alarm']['pixels']+=int(a['stable'].sum())
    assert totals['bandon/cd']['support']>0
    audit_path=WORK/'SUPERVISION_DENOMINATOR_AUDIT.json'
    shutil.copy2(audit_path,OUT/'ORIGINAL_SUPERVISION_DENOMINATOR_AUDIT.json')
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    original=audit['splits']['validation']['metrics']['bandon/cd']
    audit['splits']['validation']['metrics'].update(dict(totals))
    audit['monitor_support_crosscheck']['scope']='Original frozen training monitor, not corrected full-validation labels'
    audit['bandon_validation_encoding_correction']=dict(original_cd=original,corrected_cd=totals['bandon/cd'],
        scope='Full validation only; training manifest, caches, monitor and checkpoint selection unchanged')
    save_json(audit_path,audit)
    result=dict(status='prepared_corrected_validation_only',native_blocks=len(rows),source_pairs=len(groups),
        sources=sources,metrics=dict(totals),created=time.time(),training_changed=False,monitor_changed=False,
        evidence=['https://github.com/fitzpchao/BANDON/issues/3',
                  'https://github.com/likyoo/open-cd/blob/main/configs/_base_/datasets/bandon.py'],
        mapping='val labels:0 unchanged,255 changed; building-label255 remains ignored',
        limitation='Original training monitor excluded BANDON changes. Historical selection is retained and explicitly disclosed.')
    save_json(receipt,result)
    return result


def corrected_truth(row, truth):
    if row['dataset']=='bandon' and row['split']=='validation':
        path=label_path(row)
        if path.exists():
            with np.load(path) as z:truth.update({k:z[k] for k in KEYS})
    return truth


class CorrectedPairs(Pairs):
    def __getitem__(self,index):
        row=self.rows[index]
        assert not self.training and row['dataset']=='bandon'
        # Each batch contains all four native256 quadrants of one512 cache.
        # Reuse its immutable decoded arrays within the worker, not predictions.
        if getattr(self,'_decoded_path',None)!=row['cache']:
            with np.load(row['cache']) as z:arrays={k:z[k] for k in ('a','b')+MASK_KEYS}
            with np.load(label_path(row)) as z:arrays.update({k:z[k] for k in KEYS})
            assert arrays['a'].shape==arrays['b'].shape==(512,512,3)
            self._decoded_path=row['cache'];self._decoded_arrays=arrays
        arrays=self._decoded_arrays
        q=row.get('quadrant',0);y=(q//2)*256;x=(q%2)*256
        result={k:torch.from_numpy(np.ascontiguousarray(arrays[k][y:y+256,x:x+256])).long() for k in MASK_KEYS}
        for key in ('a','b'):
            rgb=arrays[key][y:y+256,x:x+256]
            result[key]=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()/255
        result.update(dataset=row['dataset'],id=row['id'],quadrant=row.get('quadrant',-1))
        return result


@torch.no_grad()
def evaluate_bandon(model,loader,device):
    """Same threshold and integer confusion counts, one transfer after the loop.

    BANDON-only: no sequence metric or change to image batches. This avoids the
    frozen generic evaluator's per-image GPU synchronizations during re-eval.
    """
    model.eval();counts=torch.zeros((5,4),dtype=torch.int64,device=device)
    total=torch.zeros((),dtype=torch.float64,device=device);batches=0;windows=0;started=time.time()
    names=('cd','new','dem','stable')
    for batch in loader:
        data={k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        assert all(ds=='bandon' for ds in batch['dataset'])
        with torch.autocast('cuda',enabled=device.type=='cuda'):
            out=model(data['a'],data['b']);loss,_=loss_function(out,data,model.variant)
        total+=loss.detach().double();batches+=1
        windows+=len(batch['dataset'])
        if device.type=='cuda' and batches%256==0:
            print('CORRECTED_BANDON_PROGRESS',windows,'/',len(loader.dataset),
                  'seconds',round(time.time()-started,1),flush=True)
        binary=[out[k].float().sigmoid()>=.5 for k in names]
        pred=torch.stack(binary+[binary[1]|binary[2]])
        truth=torch.stack([data[k]>0 for k in names]+[torch.zeros_like(binary[0])])
        valid=torch.stack([data[k]>0 for k in ('valid','dv','dv','sv')]+
                          [(data['stable']>0)&(data['sv']>0)])
        dims=(1,2,3)
        counts+=torch.stack(((pred&truth&valid).sum(dims),
                            (pred&~truth&valid).sum(dims),
                            (~pred&truth&valid).sum(dims),
                            (~pred&~truth&valid).sum(dims)),dim=1)
    result={'bandon/'+key:scores(values) for key,values in
            zip(names+('stable_event_false_alarm',),counts.cpu().numpy())}
    result['loss']=float(total)/max(batches,1)
    terms=[m['f1'] for k,m in result.items() if isinstance(m,dict) and m['support']>0
           and k.split('/')[-1] in names]
    result['selection_macro_f1']=sum(terms)/max(len(terms),1)
    return result


def finalize(report):
    import temporal_gallery
    protocol=prepare()
    torch.set_num_threads(4)
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    bandon=[r for r in rows if r['dataset']=='bandon' and r['split']=='validation']
    expanded=expand_validation(bandon)
    labels=[]
    for name,folder in report.run_folders():
        labels.append(name)
        destination=folder/'FULL_EVALUATION.json'
        result=json.loads(destination.read_text(encoding='utf-8'))
        if result.get('bandon_validation_encoding_corrected'):continue
        shutil.copy2(destination,folder/'FULL_EVALUATION_ORIGINAL_CACHE.json')
        payload=torch.load(folder/'best.pth',map_location='cpu')
        model=StateModel(payload['variant']).cuda();model.load_state_dict(payload['model'],strict=True);model.eval()
        print('CORRECTED_BANDON_EVALUATION',name,len(expanded),flush=True)
        started=time.time()
        metrics=evaluate_bandon(model,DataLoader(CorrectedPairs(expanded),batch_size=4,num_workers=2,pin_memory=True),torch.device('cuda'))
        current=result['validation']['metrics']
        for key,value in metrics.items():
            if key.startswith('bandon/'):current[key]=value
        old_loss=current.pop('loss',None)
        terms=[v['f1'] for k,v in current.items() if isinstance(v,dict) and v.get('support',0)>0
               and k.split('/')[-1] in ('cd','new','dem','stable')]
        current['selection_macro_f1']=sum(terms)/len(terms)
        old_cases=OUT/'ORIGINAL_CASES'/name
        if not old_cases.exists():shutil.copytree(report.REPORT/'cases'/name,old_cases)
        result['cases']=report.cases(model,[r for r in rows if r['split']=='validation'],name)
        temporal_gallery.capture(model,rows,name)
        result['bandon_validation_encoding_corrected']=dict(native_blocks=protocol['native_blocks'],
            windows=len(expanded),original_validation_loss=old_loss,corrected_bandon_loss=metrics['loss'],
            monitor_used_for_selection_unchanged=True,completed=time.time(),seconds=time.time()-started,
            batch_size=4,reduction='vectorized integer counts; exact real CPU crosscheck with frozen evaluator',
            original_case_snapshot=str(old_cases))
        save_json(destination,result)
        del model;torch.cuda.empty_cache()
    temporal_gallery.render(labels)
    save_json(OUT/'FULL_EVALUATION_DONE.json',dict(status='all_four_corrected',completed=time.time()))


if __name__=='__main__':
    print(json.dumps(prepare(),indent=2))
