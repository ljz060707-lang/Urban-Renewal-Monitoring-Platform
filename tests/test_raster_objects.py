import numpy as np
import rasterio
import fiona
import pytest
from rasterio.transform import from_origin
from urban_monitor.submeter.raster_inference import sha
from urban_monitor.submeter.raster_objects import objectize


def make_mask(tmp_path):
    mask=np.zeros((45,70),np.uint8)
    mask[4:30,10:60]=1;mask[10:20,20:30]=0
    mask[36,2]=1;mask[37,3]=1 # Eight-connected self-touching component.
    mask[40,68]=1 # Tiny candidate must survive.
    path=tmp_path/'mask.tif'
    with rasterio.open(path,'w',driver='GTiff',width=70,height=45,count=1,dtype='uint8',crs='EPSG:32649',transform=from_origin(500000,3800000,.3,.3)) as d:d.write(mask,1)
    return path,int(mask.sum())


def test_global_components_preserve_holes_diagonals_and_tiny_roofs(tmp_path):
    mask,pixels=make_mask(tmp_path);out=tmp_path/'objects'
    result=objectize(mask,out,'2018',pixels,sha(mask))
    assert result['components']==3 and result['roof_pixels']==pixels
    assert result['area_m2']==pytest.approx(pixels*.09,abs=.001)
    with fiona.open(out/'roof_components.gpkg') as src:
        rows=list(src)
    assert sorted(x['properties']['roof_pixels'] for x in rows)==[1,2,1200]
    assert objectize(mask,out,'2018',pixels,sha(mask))==result


def test_bad_expected_support_cannot_seal_output(tmp_path):
    mask,pixels=make_mask(tmp_path);out=tmp_path/'objects'
    with pytest.raises(ValueError,match='Roof support mismatch'):objectize(mask,out,'2018',pixels+1,sha(mask))
    assert not (out/'OBJECTS_COMPLETE.json').exists()
    assert not (out/'roof_components.gpkg').exists()
