from pathlib import Path
import numpy as np
from PIL import Image
from urban_monitor.change.adapters.second import SECONDAdapter

def test_same_class_change_and_authoritative_binary_are_preserved(tmp_path: Path):
    root=tmp_path/'source'/'train'
    arrays={'T1':np.zeros((2,3,3),'uint8'),'T2':np.zeros((2,3,3),'uint8'),
            'GT_T1':np.array([[0,5,1],[5,0,2]],'uint8'),
            'GT_T2':np.array([[0,5,5],[2,0,2]],'uint8'),
            'GT_CD':np.array([[0,255,255],[255,0,0]],'uint8')}
    for folder,array in arrays.items():
        p=root/folder/'one.png';p.parent.mkdir(parents=True);Image.fromarray(array).save(p)
    adapter=SECONDAdapter(root.parent,{'mapping_verified':True,'building_class_id':5})
    sample=adapter.normalize(adapter.discover()[0],tmp_path/'out')
    assert np.array_equal(np.asarray(Image.open(sample.gt_cd_path)),arrays['GT_CD']>0)
    assert np.asarray(Image.open(sample.gt_t1_path))[0,0]==255
    assert np.asarray(Image.open(sample.gt_new_path))[0,2]==1
    assert np.asarray(Image.open(sample.gt_dem_path))[1,0]==1
    assert np.asarray(Image.open(sample.gt_new_path))[0,1]==0

def test_no_cd_fallback_keeps_same_category_change(tmp_path: Path):
    root=tmp_path/'source'/'train'
    for folder,array in {'T1':np.zeros((2,2,3),'uint8'),'T2':np.zeros((2,2,3),'uint8'),
                         'GT_T1':np.array([[0,5],[1,2]],'uint8'),'GT_T2':np.array([[0,5],[5,2]],'uint8')}.items():
        p=root/folder/'one.png';p.parent.mkdir(parents=True);Image.fromarray(array).save(p)
    adapter=SECONDAdapter(root.parent,{'building_class_id':5})
    sample=adapter.normalize(adapter.discover()[0],tmp_path/'out')
    assert np.array_equal(np.asarray(Image.open(sample.gt_cd_path)),[[0,1],[1,1]])
