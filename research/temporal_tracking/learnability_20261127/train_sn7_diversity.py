"""Controlled SN7 diversity experiment after the source-month visual review."""
from pathlib import Path
import datetime, importlib.util, json, shutil, time, traceback
import torch

spec=importlib.util.spec_from_file_location('expanded',Path(__file__).with_name('expand_second.py'))
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
m=x.m
PREP=m.ROOT/'work/temporal_sn7_diversity_preparation_20261128_v1'
OUT=m.ROOT/'work/temporal_sn7_diversity_20261128_v1'
CUTOFF=datetime.datetime(2026,11,28,8,30,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()


def main():
    if time.time()>=CUTOFF-1800:raise RuntimeError('Insufficient time before training cutoff')
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False
        m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        records=json.loads((PREP/'WINDOWS.json').read_text('utf8'))
        assert len(records)==256 and len({r['receipt']['aoi'] for r in records})==32
        for r in records:
            assert r['row']['split']=='train' and r['row']['dataset']=='sn7'
            assert m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        samples=x.FixedWindows([(r['row'],r['receipt']) for r in records])
        m.save(OUT/'sn7/TRAIN_WINDOWS.json',[r['receipt'] for r in records])
        m.save(OUT/'PROTOCOL.json',dict(source='sn7',train_windows=256,train_aois=32,steps_per_arm=500,
            parent_sha256=m.a.PARENT_SHA,preparation_sha256=m.b.digest(PREP/'WINDOWS.json'),
            variable='pool size and equal AOI allocation; same fresh heads,loss,lr,500updates,batch2 as small-fit',
            masks='unchanged',test_images_read=0,evaluation_images_read=0,promotion_allowed=False,cutoff_unix=CUTOFF,
            review='adjacent-month close-ups show construction/roof appearance and roof disappearance; initial overview suspicion did not establish mislabeling'))
        names=json.loads((m.ROOT/'work/temporal_learnability_20261127_v1/SOURCE_RECEIPT.json').read_text('utf8'))
        paths=[m.ROOT/name for name in names]+[Path(__file__),Path(__file__).with_name('expand_second.py'),Path(__file__).with_name('prepare_sn7_diversity.py')]
        hashes={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=OUT/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(OUT/'SOURCE_RECEIPT.json',hashes)
        original_step=m.a.r.finite_step
        def timed_step(*args,**kwargs):
            if time.time()>=CUTOFF:raise TimeoutError('08:30 training cutoff; last complete checkpoint retained')
            return original_step(*args,**kwargs)
        m.a.r.finite_step=timed_step
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        val=m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation'])
        loader=torch.utils.data.DataLoader(m.b.Pairs(val),batch_size=2,num_workers=0)
        for arm in ('head','decoder'):m.train(OUT,'sn7',arm,samples,loader,500)
        m.status(OUT,'complete',total_updates=1000,production_qualified=False)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()))
        m.status(OUT,'failed');raise


if __name__=='__main__':main()
