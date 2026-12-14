import json
from pathlib import Path
import numpy as np
import pytest
import rasterio
import fiona
from affine import Affine
from shapely.geometry import box,mapping,MultiPolygon
from urban_monitor.submeter.full_delivery import Job,preflight,supplement,objects,events,export,audit,encode,decode
from urban_monitor.submeter.raster_inference import sha

def fixture_job(tmp):
    epochs=[]
    for year in ['18','19','20']:
        folder=tmp/year;folder.mkdir();arr=np.zeros((32,32),np.uint8);arr[5:10,5:10]=1
        if year=='18':arr[20,20]=1 # genuine one-pixel demolition
        if year=='20':arr[25:28,5:8]=1
        profile=dict(driver='GTiff',height=32,width=32,count=1,dtype='uint8',crs='EPSG:32649',transform=Affine(1,0,400000,0,-1,3800000))
        def tif(name,data):
            p=folder/(name+'.tif');prof=profile.copy();prof.update(count=data.shape[0] if data.ndim==3 else 1,dtype=str(data.dtype))
            with rasterio.open(p,'w',**prof) as dst:dst.write(data if data.ndim==3 else data[None])
            return str(p)
        source=tif('source',np.full((3,32,32),128,np.uint8));ref=tif('reference',np.full((3,32,32),128,np.uint8))
        evidence={k:tif(k,v) for k,v in dict(mask=arr,valid=np.ones_like(arr),roof=arr.astype('float32')*.9,context2=arr.astype('float32')*.9,context4=arr.astype('float32')*.9).items()}
        facade=np.zeros((2,32,32),np.float32);facade[0,5,5:10]=.9
        facade=tif('facade',facade);receipt=folder/'COMPLETE.json';receipt.write_text(json.dumps(dict(identity=dict(source_sha256=sha(source)),sha256=sha(facade))))
        gpkg=folder/'raw.gpkg';schema=dict(geometry='MultiPolygon',properties=dict(candidate_id='str'))
        with fiona.open(gpkg,'w',driver='GPKG',crs='EPSG:32649',schema=schema) as dst:
            from rasterio.features import shapes
            for i,(g,v) in enumerate(shapes(arr,mask=arr.astype(bool),transform=profile['transform'])):
                from shapely.geometry import shape
                dst.write(dict(geometry=mapping(MultiPolygon([shape(g)])),properties=dict(candidate_id=year+'_'+str(i))))
        epochs.append(dict(label=year,source=source,reference=ref,objects=str(gpkg),evidence=evidence,facade=facade,facade_receipt=str(receipt),sha256=dict(source=sha(source))))
    path=tmp/'job.json';path.write_text(json.dumps(dict(root=str(tmp),output='out',review_mode='local',epochs=epochs,metric_crs='EPSG:32649',facade_threshold=.5,tiny_pixels=64,supplement_native=.35,supplement_context=.8,association_overlap=.2)))
    return Job(path)

def test_full_area_identity_area_tiny_change_and_delivery(tmp_path):
    j=fixture_job(tmp_path);preflight(j);supplement(j);objects(j)
    count=j.db.execute('SELECT count(*) FROM objects').fetchone()[0]
    objects(j) # restart must not duplicate source observations
    assert j.db.execute('SELECT count(*) FROM objects').fetchone()[0]==count==5
    rows=list(j.db.execute('SELECT * FROM objects'))
    assert sorted(decode(r['clean']).area for r in rows)==[1,9,20,20,20]
    # Test CPU export with explicit fixture decisions; this does not test VLM accuracy.
    j.db.execute('UPDATE objects SET reviewed=1,aligned=1');j.db.commit();events(j)
    assert j.db.execute("SELECT count(*) FROM events WHERE state='demolition'").fetchone()[0]==1
    assert j.db.execute("SELECT count(*) FROM events WHERE state='addition'").fetchone()[0]==1
    export(j)
    with pytest.raises(ValueError,match='Incomplete governance'):audit(j)
    j.db.execute('UPDATE events SET reviewed=1');j.db.commit();audit(j)
    receipt=json.loads((j.out/'DELIVERY.json').read_text())
    assert receipt['final_delivery_ready'] and receipt['unknown_business_states']==0
    with rasterio.open(j.out/'products/18_19/states_18_19.tif') as ds:
        data=ds.read(1);assert data[20,20]==3 and data[6,6]==1 and data[0,0]==0
    assert json.loads((j.out/'products/18/buildings_18_AREA.json').read_text())['class_area_m2']['1']==21
    j.close()

def test_changed_source_is_rejected(tmp_path):
    j=fixture_job(tmp_path)
    with rasterio.open(j.epochs[0]['source'],'r+') as ds:ds.write(np.zeros((3,32,32),np.uint8))
    with pytest.raises(ValueError,match='hash mismatch'):preflight(j)
    j.close()


def test_vrt_backing_file_change_rejected(tmp_path):
    j=fixture_job(tmp_path);dependency=tmp_path/'backing.bin';dependency.write_bytes(b'original')
    j.cfg['supporting_files']=[dict(path=str(dependency),sha256=sha(dependency))]
    dependency.write_bytes(b'changed')
    with pytest.raises(ValueError,match='VRT dependency'):preflight(j)
    j.close()


def test_small_review_crop_uses_panel_and_preserves_aspect(tmp_path):
    from urban_monitor.submeter.full_delivery import review_image
    j=fixture_job(tmp_path);im=review_image(j,['18'],box(20,20,21,21))
    assert im.getpixel((190,210))==(128,128,128)
    assert im.getpixel((10,35))==(128,128,128)
    j.close()

def test_raster_nodata_is_not_stable_and_missing_review_blocks(tmp_path):
    j=fixture_job(tmp_path);supplement(j);objects(j)
    j.db.execute('UPDATE objects SET reviewed=1,aligned=1');j.db.commit();events(j);j.db.execute('UPDATE events SET reviewed=1');j.db.commit()
    with rasterio.open(j.epochs[1]['evidence']['valid'],'r+') as ds:
        a=ds.read(1);a[0:3]=0;ds.write(a,1)
    export(j)
    with rasterio.open(j.out/'products/18_19/states_18_19.tif') as ds:assert np.all(ds.read(1)[:3]==255)
    j.db.execute("UPDATE events SET state='UNKNOWN' WHERE eid=1");j.db.commit()
    with pytest.raises(ValueError):audit(j)
    j.close()

def test_known_bad_geometry_cannot_be_certified_by_three_valid_labels(tmp_path):
    j=fixture_job(tmp_path);supplement(j);objects(j)
    j.db.execute('UPDATE objects SET reviewed=1,aligned=1');j.db.execute("UPDATE objects SET meta=json_set(meta,'$.geometry_repair_required',1) WHERE uid=1");j.db.commit();events(j)
    j.db.execute('UPDATE events SET reviewed=1');j.db.commit()
    with pytest.raises(ValueError,match='geometry_repairs'):audit(j)
    assert not (j.out/'DELIVERY.json').exists();j.close()

def test_byte_probability_decoding_matches_float_proposals_and_object_scores(tmp_path):
    j=fixture_job(tmp_path)
    for e in j.epochs:
        for k in ['roof','context2','context4']:
            p=e['evidence'][k]
            with rasterio.open(p) as ds:a=ds.read();profile=ds.profile
            profile['dtype']='uint8'
            with rasterio.open(p,'w',**profile) as dst:dst.write(np.rint(a*255).astype('uint8'))
    supplement(j);objects(j)
    assert j.db.execute('SELECT count(*) FROM objects').fetchone()[0]==5
    for r in j.db.execute('SELECT meta FROM objects'):
        assert abs(json.loads(r[0])['stats']['roof']-.9)<=1/255
    j.close()
