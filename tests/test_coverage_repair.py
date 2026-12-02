import numpy as np
import pytest
import rasterio
from affine import Affine
from urban_monitor.submeter.coverage_repair import overlay_vrt
from urban_monitor.submeter.raster_inference import sha


def write(path,array,transform):
    with rasterio.open(path,'w',driver='GTiff',width=array.shape[-1],height=array.shape[-2],count=1,dtype='uint8',crs='EPSG:4326',transform=transform) as ds:
        ds.write(array,1)


def test_sparse_overlay_preserves_grid_and_original(tmp_path):
    base=tmp_path/'base.tif';patch=tmp_path/'patch.tif';vrt=tmp_path/'merged.vrt'
    aff=Affine(2.68e-6,0,108,0,-2.68e-6,34)
    original=np.arange(120,dtype='uint8').reshape(10,12)
    write(base,original,aff);write(patch,np.full((3,4),231,np.uint8),aff*Affine.translation(5,2))
    digest=sha(base);overlay_vrt(base,patch,[5,2,4,3],vrt)
    expected=original.copy();expected[2:5,5:9]=231
    with rasterio.open(vrt) as ds:
        np.testing.assert_array_equal(ds.read(1),expected)
        assert ds.transform==aff and ds.shape==(10,12)
    assert sha(base)==digest


def test_subpixel_misaligned_patch_rejected(tmp_path):
    aff=Affine(2.68e-6,0,108,0,-2.68e-6,34)
    write(tmp_path/'base.tif',np.zeros((10,12),np.uint8),aff)
    write(tmp_path/'patch.tif',np.ones((3,4),np.uint8),aff*Affine.translation(5.1,2))
    with pytest.raises(ValueError,match='grid mismatch'):
        overlay_vrt(tmp_path/'base.tif',tmp_path/'patch.tif',[5,2,4,3],tmp_path/'bad.vrt')


def test_repair_rebuilds_global_objects_and_seals_dependencies(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from urban_monitor.submeter import coverage_repair as mod
    from urban_monitor.submeter.raster_objects import objectize
    aff=Affine(1,0,400000,0,-1,3800000)
    def tif(name,a,transform=aff):
        p=tmp_path/(name+'.tif')
        with rasterio.open(p,'w',driver='GTiff',width=a.shape[-1],height=a.shape[-2],count=len(a),dtype=str(a.dtype),crs='EPSG:32649',transform=transform) as ds:ds.write(a)
        return str(p)
    rgb=np.full((3,16,16),127,np.uint8);rgb[:,6:8,6:8]=0
    source=tif('source',rgb);patch=tif('patch',np.full((3,2,2),125,np.uint8),aff*Affine.translation(6,6))
    mask=np.ones((1,16,16),np.uint8);mask[:,6:8,6:8]=0
    evidence={k:tif(k,mask if k=='mask' else np.ones_like(mask)*(1 if k=='valid' else 180)) for k in ['mask','valid','roof','context2','context4']}
    obj=objectize(evidence['mask'],tmp_path/'original_objects','20',252,sha(evidence['mask']))
    facade=tif('facade',np.zeros((2,16,16),np.float32));receipt=tmp_path/'facade.json';receipt.write_text(json.dumps(dict(sha256=sha(facade),identity=dict(source_sha256=sha(source)))))
    provenance=tmp_path/'provenance.json';provenance.write_text('{}')
    e=dict(label='20',source=source,evidence=evidence,objects=str(tmp_path/'original_objects/roof_components.gpkg'),facade=facade,facade_receipt=str(receipt),sha256=dict(source=sha(source),objects=obj['sha256'],**{k:sha(p) for k,p in evidence.items()}))
    class Models:
        def __init__(self,*args,**kwargs):self.forwards={'roof':1,'facade':1}
        def roof_context(self,rgb,b,refine):
            a=np.full((b['height'],b['width']),.9,np.float32);return a,np.zeros_like(a),1
        def context_core(self,src,b,scale):return np.full((b['height'],b['width']),.9,np.float32)
        def facade_batch(self,tiles):return np.zeros((len(tiles),512,512),np.float32)
    monkeypatch.setattr(mod,'RetainedModels',Models)
    cfg=dict(epochs=[e],models_bundle='fixture',coverage_repairs=[dict(epoch='20',patch=patch,patch_sha256=sha(patch),provenance=str(provenance),provenance_sha256=sha(provenance),window=[6,6,2,2],tile_size=2,context_halo=0)])
    out=tmp_path/'out';out.mkdir();j=SimpleNamespace(cfg=cfg,out=out,progress=lambda *args:None)
    mod.repair(j)
    result=json.loads((out/'REPAIRED_MANIFEST.json').read_text());sealed=json.loads((out/'source_repair/20/REPAIR_COMPLETE.json').read_text())
    assert sealed['old_roof_pixels']==252 and sealed['new_roof_pixels']==256
    assert sha(source)==e['sha256']['source']
    for dep in result['supporting_files']:assert sha(dep['path'])==dep['sha256']
    digest=sha(out/'REPAIRED_MANIFEST.json');mod.repair(j);assert sha(out/'REPAIRED_MANIFEST.json')==digest
