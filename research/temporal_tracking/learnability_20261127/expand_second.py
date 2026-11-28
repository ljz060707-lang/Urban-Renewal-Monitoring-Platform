"""256-window SECOND diversity control, same 500-step head/decoder protocol."""
from pathlib import Path
import importlib.util, json, hashlib, shutil, traceback
import torch

spec=importlib.util.spec_from_file_location('learnability',Path(__file__).with_name('run.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=m.ROOT/'work/temporal_second_diversity_20261128_v1'


class FixedWindows(torch.utils.data.Dataset):
    def __init__(self, records):self.records=records
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        row,receipt=self.records[index]
        arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x']
        arrays={k:v[y:y+256,x:x+256] for k,v in arrays.items()}
        return m.e.recovery.slim_tensors(arrays,row)


def main():
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False
        m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        m.status(OUT,'selecting_256_training_windows')
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        group=sorted([r for r in rows if r['dataset']=='second' and r['split']=='train'],key=lambda r:hashlib.sha256((str(m.SEED)+r['id']).encode()).hexdigest())
        used=set();records=[]
        for target in ('new','dem','ordinary','ordinary'):
            added=0
            for row in group:
                if row['id'] in used:continue
                if target!='ordinary' and row['target_counts'].get(target,0)==0:continue
                item=m.fixed_crop(row,target)
                if item is None:continue
                _,receipt=item;records.append((row,receipt));used.add(row['id']);added+=1
                if added==64:break
            assert added==64
        assert len(used)==256
        samples=FixedWindows(records)
        m.save(OUT/'second/TRAIN_WINDOWS.json',[receipt for _,receipt in records])
        m.save(OUT/'PROTOCOL.json',dict(train_windows=256,source='second',steps_per_arm=500,batch=2,
            change_from_small_fit='training pool 32 to 256; same source, loss, initialization, lr, steps and validation monitor',
            parent_sha256=m.a.PARENT_SHA,manifest_sha256=m.b.MANIFEST_SHA,
            supervision='unchanged; 64 new,64 dem,128 ordinary; ordinary can contain events',
            sn7_event_training='deferred pending source-label/observability review',test_images_read=0,evaluation_images_read=0,
            promotion_allowed=False,sample_review='label-valid candidates, not manually certified'))
        # Snapshot this wrapper and all sources actually used by the preceding run.
        names=json.loads((m.ROOT/'work/temporal_learnability_20261127_v1/SOURCE_RECEIPT.json').read_text('utf8'))
        paths=[m.ROOT/name for name in names]+[Path(__file__)]
        hashes={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=OUT/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(OUT/'SOURCE_RECEIPT.json',hashes)
        val=m.b.old.expand_validation([r for r in rows if r['dataset']=='second' and r['split']=='validation'],24)
        loader=torch.utils.data.DataLoader(m.b.Pairs(val),batch_size=2,num_workers=0)
        for arm in ('head','decoder'):m.train(OUT,'second',arm,samples,loader,500)
        m.status(OUT,'complete',total_updates=1000,production_qualified=False)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()))
        m.status(OUT,'failed');raise


if __name__=='__main__':main()
