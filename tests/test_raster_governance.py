import numpy as np
from urban_monitor.submeter.raster_governance import polygonize_parent_labels


def test_removed_bridge_keeps_two_parts_of_one_source_identity():
    parent=np.zeros((7,10),np.int32)
    parent[1:4,1:4]=1;parent[1:4,6:9]=1;parent[2,4:6]=1
    keep=parent>0;keep[2,4:6]=False
    labels,geoms,excluded=polygonize_parent_labels(parent,keep)
    assert set(geoms)=={1} and not excluded
    assert geoms[1].geom_type=='MultiPolygon' and len(geoms[1].geoms)==2
    assert geoms[1].area==18==np.count_nonzero(labels)


def test_single_pixel_survives_and_fully_removed_parent_is_accounted():
    parent=np.zeros((8,8),np.int32);parent[1,1]=1;parent[4:7,4:7]=2
    keep=parent>0;keep[4:7,4:7]=False
    _,geoms,excluded=polygonize_parent_labels(parent,keep)
    assert geoms[1].area==1 and excluded=={2}
