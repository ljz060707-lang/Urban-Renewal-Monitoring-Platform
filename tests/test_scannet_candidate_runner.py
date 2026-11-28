import json
import numpy as np
from PIL import Image
import pytest
import torch

from urban_monitor.change import scannet_inference as runner


def test_pair_rejects_duplicate_dates_reversal_and_grid_conflict():
    a=np.zeros((2,3,3),dtype='uint8')
    with pytest.raises(ValueError,match='DUPLICATE_EPOCH'):
        runner.validate_pair(a,a,None,None,'2020-01-01','2020-01-01')
    with pytest.raises(ValueError,match='later'):
        runner.validate_pair(a,a,None,None,'2021-01-01','2020-01-01')
    with pytest.raises(ValueError,match='grid'):
        runner.validate_pair(a,a,None,{'crs':'A'},'2020-01-01','2021-01-01')


def test_runner_preserves_invalid_and_edge_pixels_and_receipt(tmp_path,monkeypatch):
    class Adapter:
        def __init__(self,**kwargs):self.checkpoint_sha256='fixture'
        def predict_tiles(self,a,b,v):
            assert a.dtype==torch.uint8 and a.shape==(1,3,256,256)
            assert b.shape==a.shape
            return {k:torch.ones_like(v) for k in ('binary_change','new_building','demolition','semantic_t1','semantic_t2')}
    monkeypatch.setattr(runner,'SCanNetSecondAdapter',Adapter)
    a=np.ones((257,3,4),dtype='uint8')*255;a[0,0,3]=0
    for name in ('a','b'):Image.fromarray(a,'RGBA').save(tmp_path/f'{name}.png')
    cfg=dict(architecture='scannet_second_256',status='research_candidate',checkpoint_sha256='fixture',
             **{k:'.' for k in ('source_root','source_receipt','checkpoint','dependency_path')})
    config=tmp_path/'model.json';config.write_text(json.dumps(cfg))
    args=(config,tmp_path/'a.png',tmp_path/'b.png','2020-01-01','2021-01-01',tmp_path/'out')
    r=runner.run_inference(*args)
    with np.load(tmp_path/'out/candidate_masks.npz') as z:
        assert z['new_building'].shape==(257,3)
        assert z['new_building'][0,0]==255
        assert z['new_building'][-1,-1]==1
        assert z['valid'].sum()==257*3-1
    assert r['valid_pixels']==257*3-1 and r['inference_gt_read'] is False
    assert r['physical_event_qualified'] is False and 'candidate_masks.npz' in r['artifacts']
    with pytest.raises(FileExistsError):runner.run_inference(*args)
