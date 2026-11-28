"""Loss masking is consequential: absent labels must not become negative GT."""
import importlib.util
from pathlib import Path
import torch

def module():
    p=Path(__file__).resolve().parents[1]/'research/temporal_tracking/overnight_20261125/train.py'
    spec=importlib.util.spec_from_file_location('overnight_train',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_binary_unknown_pixels_do_not_contribute_gradients():
    m=module();logits=torch.zeros((1,2,2),requires_grad=True)
    target=torch.tensor([[[1,0],[0,1]]]);valid=torch.tensor([[[1,0],[0,0]]])
    a=m.binary_loss(logits,target,valid)
    target[valid==0]=1-target[valid==0]
    b=m.binary_loss(logits,target,valid)
    assert torch.allclose(a,b)
    b.backward();assert torch.count_nonzero(logits.grad[valid==0])==0
    assert logits.grad[0,0,0]!=0

def test_missing_semantics_and_stable_gt_are_finite_and_inactive():
    m=module();shape=(1,4,4)
    out={k:torch.zeros(shape,requires_grad=True) for k in ('cd','new','dem','stable','presence1','presence2')}
    out.update({k:torch.zeros((1,7,4,4),requires_grad=True) for k in ('sem1','sem2')})
    batch={k:torch.zeros(shape,dtype=torch.long) for k in ('cd','new','dem','stable','valid','dv','sv')}
    batch.update({k:torch.full(shape,255,dtype=torch.long) for k in ('sem1','sem2','presence1','presence2')})
    loss,pieces=m.loss_function(out,batch,'factorized')
    assert torch.isfinite(loss) and loss.item()==0
    loss.backward()
    assert torch.count_nonzero(out['stable'].grad)==0
    assert torch.count_nonzero(out['sem1'].grad)==0

def test_multiperiod_flicker_needs_connected_intervals_and_persistent_gt():
    import numpy as np
    m=module();yes=np.array([[True,True]]);a=np.array([[True,False]]);b=np.array([[False,False]])
    obs={'same_aoi_cell': [('01','02',yes,a,yes),('02','03',a,b,yes),('03','04',b,yes,yes)]}
    flips,missing,groups=m.temporal_stability_counts(obs)
    assert groups==1 and flips.tolist()==[0,4,0,2]
    assert missing.tolist()==[0,3,0,5]
    short={'same_aoi_cell': [('01','02',yes,a,yes),('03','04',b,yes,yes)]}
    assert m.temporal_stability_counts(short)[2]==0

def test_bandon_off_nadir_roof_shift_is_not_a_directional_event():
    import sys
    import numpy as np
    root=Path(__file__).resolve().parents[1]/'research/temporal_tracking/overnight_20261125'
    sys.path.insert(0,str(root))
    try:
        import prepare_bandon
        a=np.array([[1,0,1,2,255]],'uint8');b=np.array([[0,1,1,2,1]],'uint8')
        c=np.array([[0,0,0,0,255]],'uint8');m=prepare_bandon.masks(a,b,c)
        assert m['dv'].sum()==4 and m['new'].sum()==0 and m['dem'].sum()==0
        assert m['stable'].tolist()==[[0,0,1,0,0]]
        assert m['sv'].tolist()==[[0,0,1,1,0]]
        assert m['presence1'][0,-1]==255
    finally:sys.path.pop(0)

def test_bandon_negative_supervision_uses_provided_nochange_not_roof_differences():
    import numpy as np
    m=module()
    arrays={'cd':np.array([[0,1,0]],'uint8'),'valid':np.array([[1,1,0]],'uint8'),'dv':np.zeros((1,3),'uint8')}
    result=m.effective_masks('bandon',arrays)
    assert result['dv'].tolist()==[[1,0,0]]
