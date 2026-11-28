"""Critical supervision boundaries for the four-date continuation."""
import importlib.util
from pathlib import Path
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('continuation',Path(__file__).resolve().parents[1]/'research/temporal_tracking/continuation_20261126/train.py')
c=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def test_s2_direction_quarantine_preserves_binary_gt(tmp_path):
    arrays={k:np.ones((4,4),dtype='uint8') for k in c.old.MASK_KEYS}
    arrays.update(a=np.zeros((4,4,3),dtype='uint8'),b=np.zeros((4,4,3),dtype='uint8'))
    path=tmp_path/'pair.npz';np.savez(path,**arrays)
    row=dict(dataset='s2looking',split='train',cache=str(path))
    out=c.load_arrays(row)
    assert not out['dv'].any()
    assert np.array_equal(out['cd'],arrays['cd'])
    with np.load(path) as z:assert z['dv'].all()


def test_temporal_gradient_excludes_event_and_invalid_pixels():
    p1=torch.zeros((3,2,2),requires_grad=True)
    p2=torch.zeros((3,2,2),requires_grad=True)
    mask=torch.tensor([[True,False],[False,False]])
    c.temporal_loss(dict(presence1=p1,presence2=p2),mask).backward()
    assert p1.grad[0,0,0]<0 and (p2.grad[:,0,0]<0).all()
    assert not p1.grad[:,~mask].any() and not p2.grad[:,~mask].any()
    assert not p1.grad[1:].any()


def test_empty_persistence_mask_has_zero_finite_loss():
    p=torch.zeros((3,2,2),requires_grad=True)
    loss=c.temporal_loss(dict(presence1=p,presence2=p),torch.zeros((2,2),dtype=torch.bool))
    loss.backward();assert loss==0 and not p.grad.any()


def test_selection_rejects_all_absent_shortcut():
    keys=['second/cd','second/new','second/dem','s2looking/cd','bandon/cd','bandon/stable','sn7/stable']
    ref={k:dict(f1=.6) for k in keys}
    ref.update({'sn7/temporal_presence_flicker':dict(false_positive_rate=.2),'sn7/temporal_stable_missing':dict(false_positive_rate=.5)})
    candidate={**ref,'sn7/temporal_presence_flicker':dict(false_positive_rate=0.),'sn7/temporal_stable_missing':dict(false_positive_rate=1.)}
    assert not c.selection(candidate,ref)['eligible']


def test_chains_are_train_only_and_require_connected_months(tmp_path):
    rows=[]
    months=['2018_01','2018_03','2018_05','2018_07']
    for split in ('train','validation'):
        for i in range(3):
            path=tmp_path/f'{split}_{i}.npz'
            a=np.ones((256,256),dtype='uint8')
            # Event location must be excluded by intersection of stable and valid.
            valid=a.copy();valid[0,0]=0
            np.savez(path,stable=a,sv=a,valid=valid)
            rows.append(dict(dataset='sn7',split=split,id=f'ABC_{months[i]}_{months[i+1]}_0_0',cache=str(path)))
    chains=c.chain_indices(rows,'train')
    assert len(chains)==1 and chains[0]['persistent_pixels']==256*256-1
    assert all(r['split']=='train' for r in chains[0]['rows'])
    assert c.Sequences  # Chain loading independently asserts repeated-date RGB.
