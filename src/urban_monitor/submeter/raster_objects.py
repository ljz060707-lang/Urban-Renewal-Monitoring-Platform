"""Global roof components and area accounting before object governance.

Uses the complete mask, so core edges cannot split or duplicate an object.
No area threshold removes tiny components. A connected component is a roof
candidate, not an assertion that a merged component is one physical building.
"""
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
import fiona
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape,mapping,MultiPolygon
from shapely.geometry.polygon import orient
from shapely.validation import make_valid
from pyproj import CRS
from .raster_inference import sha
from .raster_production import save,event,read


def polygon_parts(geometry):
    if geometry.geom_type=='Polygon':return [geometry]
    if hasattr(geometry,'geoms'):
        return [p for child in geometry.geoms for p in polygon_parts(child)]
    return []


def objectize(mask_path,output,epoch,expected_pixels,expected_sha):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    target=output/'roof_components.gpkg';receipt=output/'OBJECTS_COMPLETE.json'
    identity=dict(mask_sha256=expected_sha,epoch=str(epoch),expected_pixels=int(expected_pixels),code_sha256=sha(__file__))
    if sha(mask_path)!=expected_sha:raise ValueError('Mask differs from sealed inference output')
    if receipt.exists():
        previous=read(receipt)
        if previous['identity']!=identity or sha(target)!=previous['sha256']:raise ValueError('Completed vector product differs from its receipt')
        return previous
    tmp=output/'roof_components.part.gpkg'
    if tmp.exists():tmp.unlink()
    event(output,'GLOBAL_COMPONENTS_STARTED',epoch=epoch)
    started=time.monotonic();count=0;pixel_total=0;area_total=0.;repaired=0
    with rasterio.Env(GDAL_CACHEMAX=256*1024*1024),rasterio.open(mask_path) as src:
        crs=CRS.from_user_input(src.crs);geod=crs.get_geod() if crs.is_geographic else None
        if not crs.is_geographic and (not crs.is_projected or any(abs(a.unit_conversion_factor-1)>1e-9 for a in crs.axis_info[:2])):
            raise ValueError('Area calculation requires geographic or metre coordinates')
        pixel_area=abs(src.transform.determinant)
        schema=dict(geometry='MultiPolygon',properties=dict(candidate_id='str',epoch='str',roof_pixels='int64',area_m2='float',repaired='int',parts='int',stage='str'))
        with fiona.open(tmp,'w',driver='GPKG',layer='roof_components',crs_wkt=src.crs.to_wkt(),schema=schema) as dst:
            batch=[]
            # GDAL scans source bands; no full-size NumPy mask is allocated.
            band=rasterio.band(src,1)
            for gj,value in shapes(band,mask=band,connectivity=8,transform=src.transform):
                if int(value)!=1:raise ValueError('Expected a binary roof mask')
                raw=shape(gj);raw_pixels=raw.area/pixel_area;pixels=round(raw_pixels)
                if pixels<1 or abs(raw_pixels-pixels)>.05:raise ValueError('Polygon area does not reproduce integer source pixels')
                changed=not raw.is_valid
                geometry=MultiPolygon(polygon_parts(make_valid(raw) if changed else raw))
                if geometry.is_empty or abs(geometry.area-raw.area)>pixel_area*.05:raise ValueError('Topology repair altered roof support')
                area=sum(abs(geod.geometry_area_perimeter(orient(p,sign=1))[0]) for p in geometry.geoms) if geod else geometry.area
                count+=1;pixel_total+=pixels;area_total+=area;repaired+=int(changed)
                properties=dict(candidate_id=f'{epoch}_C{count:09d}',epoch=str(epoch),roof_pixels=pixels,area_m2=area,repaired=int(changed),parts=len(geometry.geoms),stage='RAW_COMPONENT_FOR_GOVERNANCE')
                batch.append(dict(geometry=mapping(geometry),properties=properties))
                if len(batch)>=1000:
                    dst.writerecords(batch);batch.clear()
                    event(output,'GLOBAL_COMPONENTS',epoch=epoch,components=count,roof_pixels=pixel_total,elapsed_seconds=round(time.monotonic()-started,1))
            if batch:dst.writerecords(batch)
    if pixel_total!=int(expected_pixels):raise ValueError(f'Roof support mismatch: {pixel_total} versus {expected_pixels}')
    os.replace(tmp,target)
    result=dict(identity=identity,sha256=sha(target),components=count,roof_pixels=pixel_total,area_m2=area_total,topology_repairs=repaired,
        no_size_filter=True,governance_complete=False,final_delivery_ready=False,seconds=time.monotonic()-started)
    save(receipt,result);event(output,'GLOBAL_COMPONENTS_COMPLETE',epoch=epoch,components=count,roof_pixels=pixel_total)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args()
    job=read(a.manifest)
    for entry in job['epochs']:
        assembly=read(entry['assembly_receipt']);inference=read(entry['inference_receipt'])
        objectize(entry['mask'],entry['output'],entry['label'],inference['roof_pixels'],assembly['sha256']['building_mask.tif'])


if __name__=='__main__':main()
