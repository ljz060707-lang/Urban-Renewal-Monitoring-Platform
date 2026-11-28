"""Read-only audit of task-specific SN7 supervision coverage."""
from pathlib import Path
import collections, importlib.util, json
import torch

spec=importlib.util.spec_from_file_location('features',Path(__file__).with_name('train_presence_features.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
m=t.m

def main():
    torch.set_num_threads(2)
    out=m.ROOT/'work/temporal_presence_masks_20261128_v1';out.mkdir(exist_ok=False)
    records=json.loads(t.PREP.read_text('utf8'))
    train=t.r.x.FixedWindows([(v['row'],v['receipt']) for v in records])
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    m.b.tensors=m.e.recovery.slim_tensors
    val=m.b.Pairs(m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation']))
    results={}
    for name,ds in [('train',train),('validation',val)]:
        counts=collections.Counter()
        for d in torch.utils.data.DataLoader(ds,batch_size=2,num_workers=0):
            valid=d['valid']>0;stable=(d['stable']==1)&(d['sv']>0)
            counts['stable_positive']+=int(stable.sum())
            counts['stable_positive_excluded_by_direction_valid']+=int((stable&~valid).sum())
            for k in ('presence1','presence2'):
                known=(d[k]==0)|(d[k]==1);positive=d[k]==1
                counts[k+'/known']+=int(known.sum())
                counts[k+'/positive']+=int(positive.sum())
                counts[k+'/positive_in_direction_valid']+=int((positive&valid).sum())
                counts[k+'/stable_not_positive']+=int((stable&~positive).sum())
        results[name]=dict(counts)
        print(name,dict(counts),flush=True)
    m.save(out/'RESULTS.json',dict(complete=True,counts=results,gt_changed=False,
        source_sha256=m.b.digest(Path(__file__)),windows_sha256=m.b.digest(t.PREP),
        interpretation='valid/dv exclude building boundary bands; presence GT already uses 255 for unavailable pixels. Reusing direction-valid for single-date presence discards known building labels.',
        test_images_read=0,evaluation_images_read=0))

if __name__=='__main__':main()
