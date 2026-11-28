"""Map every small TRAIN valid fragment to original rasterized polygon IDs."""
import collections,functools,hashlib,json,shutil
from pathlib import Path
import numpy as np
from scipy import ndimage
from shapely.geometry import shape,box
from shapely.strtree import STRtree
from rasterio.features import rasterize
from affine import Affine
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_fragment_polygons_20261128_v1'
HASHES={}

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@functools.lru_cache(maxsize=12)
def source(path):
    raw=Path(path).read_bytes();HASHES[path]=hashlib.sha256(raw).hexdigest();fs=[f for f in json.loads(raw)['features'] if f.get('geometry')]
    geoms=[shape(f['geometry']) for f in fs];ids=[int(f['properties'].get('Id',f['properties'].get('id'))) for f in fs]
    assert len(set(ids))==len(ids)
    return fs,geoms,ids,STRtree(geoms),{ident:g for ident,g in zip(ids,geoms)}

def draw(path,x,y):
    fs,geoms,ids,tree,byid=source(path);indices=sorted(int(i) for i in tree.query(box(x,y,x+256,y+256)))
    return rasterize([(fs[i]['geometry'],ids[i]+1) for i in indices],out_shape=(256,256),transform=Affine.translation(x,y),fill=0,dtype='int32') if indices else np.zeros((256,256),np.int32)

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source.py')
    records=json.loads((ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json').read_text('utf8'))
    fragments=json.loads((ROOT/'work/temporal_fragment_origins_20261128_v1/FRAGMENTS.json').read_text('utf8'))
    bywindow=collections.defaultdict(list)
    for f in fragments:
        if f['valid_pixels']<=16:bywindow[f['window']].append(f)
    results=[];cachehash={}
    for index,(wi,parts) in enumerate(sorted(bywindow.items())):
        r=records[wi];row,receipt=r['row'],r['receipt'];assert row['split']=='train'
        path=row['cache'];cachehash[path]=digest(path);assert cachehash[path]==receipt['cache_sha256']
        cy,cx=map(int,row['id'].rsplit('_',2)[1:]);y,x=receipt['y'],receipt['x'];x0,y0=cx+x,cy+y
        lp1,lp2=row['sources'][2:];before=draw(lp1,x0,y0);after=draw(lp2,x0,y0)
        with np.load(path) as z:raw=z['dem'][y:y+256,x:x+256]==1;valid=z['dv'][y:y+256,x:x+256]>0
        cc,n=ndimage.label(raw&valid,np.ones((3,3)))
        assert np.array_equal(raw,(before>0)&(after==0))
        _,_,_,_,before_byid=source(lp1);_,_,_,_,after_byid=source(lp2)
        for part in parts:
            mask=cc==part['component'];assert int(mask.sum())==part['valid_pixels']
            ids,counts=np.unique(before[mask],return_counts=True);assert (ids>0).all()
            matches=[]
            for ident,count in zip(ids,counts):
                ident=int(ident)-1;g=before_byid[ident];h=after_byid.get(ident)
                matches.append(dict(source_id=ident,valid_pixels=int(count),polygon_area_pixel_units=float(g.area),bounds=list(g.bounds),
                    same_id_present_after=h is not None,same_id_after_area_pixel_units=float(h.area) if h is not None else None,
                    same_id_intersection_area=float(g.intersection(h).area) if h is not None else 0.,
                    polygon_extends_outside_crop=not box(x0,y0,x0+256,y0+256).covers(g)))
            results.append(dict(**part,source_labels=[lp1,lp2],polygon_matches=matches))
        if (index+1)%20==0:print('WINDOWS',index+1,len(bywindow),flush=True)
    assert len(results)==484 and sum(v['valid_pixels'] for v in results)==1727
    groups=collections.defaultdict(lambda:dict(assignments=0,valid_pixels=0,same_id_after_pixels=0))
    identities=set()
    for r in results:
        for v in r['polygon_matches']:
            area=v['polygon_area_pixel_units'];key='le16' if area<=16 else '17to64' if area<=64 else '65to256' if area<=256 else 'gt256'
            groups[key]['assignments']+=1;groups[key]['valid_pixels']+=v['valid_pixels'];groups[key]['same_id_after_pixels']+=v['valid_pixels']*v['same_id_present_after']
            identities.add((r['source_labels'][0],v['source_id']))
    assert sum(v['valid_pixels'] for v in groups.values())==1727
    assert all(digest(p)==h for p,h in HASHES.items()) and all(digest(p)==h for p,h in cachehash.items())
    (OUT/'FRAGMENTS.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,groups=dict(groups),unique_source_polygon_occurrences=len(identities),source_label_sha256=HASHES,cache_sha256=cachehash,raw_masks_exact=True,
        scope='TRAIN small valid fragments only. Source GeoJSON pixel-coordinate polygon area, not square metres. Source IDs are annotations, not independently verified physical identities. No GT changes or model updates.',production_qualified=False),indent=2),encoding='utf8')
    print(json.dumps(dict(groups=dict(groups),unique_source_polygon_occurrences=len(identities))))

if __name__=='__main__':main()
