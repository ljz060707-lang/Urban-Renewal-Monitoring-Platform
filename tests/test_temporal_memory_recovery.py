import importlib.util
from pathlib import Path
import random
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('recovery',Path(__file__).resolve().parents[1]/'research/temporal_tracking/continuation_20261126/recover.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def test_slim_masks_preserve_values_loss_and_all_head_gradients():
    rng=np.random.default_rng(5)
    a={k:rng.integers(0,2,(4,4),dtype='uint8') for k in r.b.old.MASK_KEYS}
    for k in ('sem1','sem2'):a[k]=rng.integers(1,7,(4,4),dtype='uint8');a[k][0,0]=255
    for k in ('presence1','presence2'):a[k][0,0]=255
    a.update(a=rng.integers(0,256,(4,4,3),dtype='uint8'),b=rng.integers(0,256,(4,4,3),dtype='uint8'))
    row=dict(dataset='sn7',id='sample')
    original=r.b.tensors(a,row);slim=r.slim_tensors(a,row)
    for k in original:
        if isinstance(original[k],torch.Tensor):assert torch.equal(original[k],slim[k])
    original_bytes=sum(original[k].numel()*original[k].element_size() for k in r.b.old.MASK_KEYS)
    slim_bytes=sum(slim[k].numel()*slim[k].element_size() for k in r.b.old.MASK_KEYS)
    assert slim_bytes<original_bytes/3
    def batch(d):return {k:v[None] if isinstance(v,torch.Tensor) else v for k,v in d.items()}
    torch.manual_seed(1)
    logits={k:torch.randn((1,7,4,4) if k in ('sem1','sem2') else (1,4,4),requires_grad=True) for k in ('cd','new','dem','stable','sem1','sem2','presence1','presence2')}
    copied={k:v.detach().clone().requires_grad_() for k,v in logits.items()}
    loss1,_=r.b.old.loss_function(logits,batch(original),'factorized')
    loss2,_=r.b.old.loss_function(copied,batch(slim),'factorized')
    assert torch.equal(loss1,loss2)
    loss1.backward();loss2.backward()
    for k in logits:assert torch.equal(logits[k].grad,copied[k].grad)


def test_memory_guard_waits_then_resumes(monkeypatch,tmp_path):
    readings=iter([(0,0),(0,0),(4*1024**3,1024**3)])
    monkeypatch.setattr(r,'headroom',lambda:next(readings))
    monkeypatch.setattr(r,'release',lambda:None)
    monkeypatch.setattr(r.b,'WORK',tmp_path)
    sleeps=[];monkeypatch.setattr(r.time,'sleep',lambda n:sleeps.append(n))
    r.wait_memory('test_batch')
    assert sleeps==[2]
    assert 'waiting_for_memory' in (tmp_path/'LIVE_STATUS.json').read_text()


def test_cpu_allocation_retry_uses_same_indices_and_rng(monkeypatch):
    monkeypatch.setattr(r,'wait_memory',lambda *a,**k:None)
    monkeypatch.setattr(r,'release',lambda:None)
    monkeypatch.setattr(r.time,'sleep',lambda n:None)
    monkeypatch.setattr(r,'rng_state',random.getstate)
    monkeypatch.setattr(r,'restore_rng',random.setstate)
    random.seed(7);seen=[]
    class D:
        def __getitem__(self,index):
            value=random.random();seen.append((index,value))
            if len(seen)==1:raise MemoryError('transient pressure')
            return torch.tensor(index)
    out=r.materialize(D(),[3])
    assert out.item()==3 and seen[0]==seen[1]
