import numpy as np
from urban_monitor.submeter.raster_inference import positions,source_blocks,RetainedModels


class FakeModels:
    batch=7
    roof_context=RetainedModels.roof_context
    context_core=RetainedModels.context_core
    def roof_batch(self,tiles):
        # Spatially nonuniform tile predictions exercise fusion at core seams.
        yy,xx=np.mgrid[:256,:256]
        return np.stack([t[:,:,0]/510+(xx+yy)/1024 for t in tiles]).astype('float32')


def test_chunked_fusion_matches_full_source_lattice_without_seams():
    rng=np.random.default_rng(42);rgb=rng.integers(0,256,(810,1255,3),dtype=np.uint8)
    m=FakeModels();full=m.roof_context(rgb,next(source_blocks(1255,810,2000)))[0]
    rebuilt=np.zeros_like(full);ownership=np.zeros_like(full,dtype='uint8')
    for b in source_blocks(1255,810,384):
        pred,_,_=m.roof_context(rgb[b['y0']:b['y1'],b['x0']:b['x1']],b)
        s=np.s_[b['row']:b['row']+b['height'],b['col']:b['col']+b['width']]
        rebuilt[s]=pred;ownership[s]+=1
    np.testing.assert_allclose(rebuilt,full,atol=2e-7)
    assert (ownership==1).all()


def test_small_source_and_final_partial_core_are_fully_covered():
    m=FakeModels()
    for h,w in [(23,70),(256,256),(257,513)]:
        rgb=np.zeros((h,w,3),np.uint8)
        total=0
        for b in source_blocks(w,h,384):
            p,_,_=m.roof_context(rgb[b['y0']:b['y1'],b['x0']:b['x1']],b)
            assert p.shape==(b['height'],b['width']) and np.isfinite(p).all()
            total+=p.size
        assert total==h*w
    assert positions(1024)==[0,192,384,576,768]


def test_context_scores_use_global_grid_at_non_aligned_core_edges(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    rgb=np.random.default_rng(7).integers(0,255,(833,1201,3),dtype=np.uint8)
    path=tmp_path/'input.tif'
    with rasterio.open(path,'w',driver='GTiff',height=833,width=1201,count=3,dtype='uint8',crs='EPSG:32649',transform=from_origin(100,200,.3,.3)) as dst:dst.write(rgb.transpose(2,0,1))
    m=FakeModels()
    with rasterio.open(path) as src:
        for scale in (2,4):
            full=m.context_core(src,dict(col=0,row=0,width=1201,height=833),scale)
            rebuilt=np.zeros_like(full)
            for b in source_blocks(1201,833,301):
                rebuilt[b['row']:b['row']+b['height'],b['col']:b['col']+b['width']]=m.context_core(src,b,scale)
            np.testing.assert_allclose(rebuilt,full,atol=2e-7)


def test_assembly_preserves_seam_spanning_roof_and_ellipsoidal_area(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window
    from scipy.ndimage import binary_erosion
    from urban_monitor.submeter.raster_production import save,assemble_epoch,row_areas
    h,w=43,69;transform=from_origin(108.8,34.4,.000003,.000003)
    source=tmp_path/'source.tif';epoch=tmp_path/'epoch';blocks=epoch/'blocks';blocks.mkdir(parents=True)
    pr=dict(driver='GTiff',height=h,width=w,count=3,dtype='uint8',crs='EPSG:4326',transform=transform)
    with rasterio.open(source,'w',**pr) as d:d.write(np.ones((3,h,w),np.uint8))
    mask=np.zeros((h,w),np.uint8);mask[3:40,11:61]=1
    plan=list(source_blocks(w,h,31));save(epoch/'PLAN.json',dict(blocks=plan))
    for b in plan:
        with rasterio.open(source) as d:tr=d.window_transform(Window(b['col'],b['row'],b['width'],b['height']))
        q=mask[b['row']:b['row']+b['height'],b['col']:b['col']+b['width']]
        with rasterio.open(blocks/(b['id']+'.tif'),'w',**dict(pr,count=7,height=b['height'],width=b['width'],transform=tr)) as d:d.write(np.stack([q]*7))
    assemble_epoch(epoch,dict(path=str(source),label='2018'),'test',tmp_path)
    with rasterio.open(epoch/'building_mask.tif') as d:np.testing.assert_array_equal(d.read(1),mask)
    with rasterio.open(epoch/'building_outline.tif') as d:np.testing.assert_array_equal(d.read(1),mask & ~binary_erosion(mask,np.ones((3,3))))
    areas=row_areas(transform,'EPSG:4326',h)
    assert np.all((areas>.08)&(areas<.10))
    assert row_areas(from_origin(1,2,.3,.4),'EPSG:32649',2).tolist()==[.12,.12]
