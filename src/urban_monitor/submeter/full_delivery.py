"""Resumable, manifest-bound full-area governance and delivery.

All coordinates in the working database are source pixel edges. Metric areas
are computed only through the manifest's projected CRS. Model decisions remain
best estimates, with their evidence and review history kept in the database.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,sqlite3,time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import rasterio
import shapely
from rasterio.windows import Window
from rasterio.features import shapes,rasterize
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from affine import Affine
from scipy import ndimage as ndi
from shapely import wkb
from shapely.geometry import shape,mapping,box,GeometryCollection
from shapely.affinity import affine_transform,translate
from shapely.ops import unary_union,transform
from shapely.validation import make_valid
from pyproj import CRS,Transformer
from PIL import Image,ImageDraw
from .facade_residuals import clip_facade_residuals
from .raster_inference import sha
from .review_backend import review_mode, api_settings, REVIEW_STAGES
from .temporal_groups import interval_groups

FACADE_RESIDUAL_MAX_PIXELS = 4 * 1024 * 1024
STATES=('stable','addition','demolition')
STAGES=('coverage_repair','preflight','supplement','objects','object_review','geometry_proposals','geometry_review','alignment','registration','tracking','events','event_review','recovery','export','audit')

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def pixel_transform(g,aff):
    return affine_transform(g,[aff.a,aff.b,aff.d,aff.e,aff.c,aff.f])

def supplement_pixel_shapes(ds):
    """Polygonize band 1 of a mask raster into SOURCE-PIXEL edge coordinates.

    Rasterio>=1.4 ignores the ``transform`` argument when given a Band and
    returns georeferenced coordinates, so the dataset transform is inverted
    explicitly and vertices are snapped to the integer pixel lattice.  Yields
    one item per polygonized shape (None for non-foreground values) so the
    enumeration index, and hence the object id, stays stable.
    """
    inv=~ds.transform;band=rasterio.band(ds,1)
    for q,v in shapes(band,mask=band,connectivity=8):
        if v!=1:yield None;continue
        g=shapely.transform(pixel_transform(shape(q),inv),np.round)
        if g.is_empty or g.bounds[0]<0 or g.bounds[1]<0 or g.bounds[2]>ds.width or g.bounds[3]>ds.height:
            raise ValueError('Supplement polygon outside source pixel grid: %s'%(g.bounds,))
        yield g

def windows(width,height,side=2048):
    for y in range(0,height,side):
        for x in range(0,width,side):yield Window(x,y,min(side,width-x),min(side,height-y))

def geometry_mask(g,win):
    return rasterize([(g,1)],out_shape=(int(win.height),int(win.width)),transform=Affine.translation(win.col_off,win.row_off),dtype='uint8').astype(bool)

def probability(ds,window,band=1,**read_options):
    """Decode the retained producer's uint8 round(p*255), or native float p."""
    data=ds.read(band,window=window,**read_options)
    if data.dtype==np.uint8:return data.astype('float32')/255.
    if data.dtype.kind=='f':return data.astype('float32',copy=False)
    raise ValueError('Unsupported probability encoding: '+str(data.dtype))

def bounds_window(g,width,height,pad=0):
    a,b,c,d=g.bounds;x=max(0,math.floor(a)-pad);y=max(0,math.floor(b)-pad)
    return Window(x,y,max(1,min(width,math.ceil(c)+pad)-x),max(1,min(height,math.ceil(d)+pad)-y))

def encode(g):return sqlite3.Binary(g.wkb)
def decode(g):return wkb.loads(bytes(g))

class Job:
    def __init__(self,manifest):
        self.path=Path(manifest).resolve();self.cfg=json.loads(self.path.read_text(encoding='utf-8-sig'))
        review_mode(self.cfg)
        mode = self.cfg.get('facade_residual_cleanup', 'off')
        if mode not in ('off', 'audit', 'apply'):
            raise ValueError('facade_residual_cleanup must be off, audit, or apply')
        self.root=Path(self.cfg['root']).resolve();self.out=(self.root/self.cfg['output']).resolve()
        if not self.out.is_relative_to(self.root) or self.out==self.root:raise ValueError('Output must be a separate child of the batch root')
        self.out.mkdir(parents=True,exist_ok=True)
        self.epochs=self.cfg['epochs'];self.by_year={e['label']:e for e in self.epochs}
        if len(self.by_year)!=len(self.epochs) or len(self.epochs)<2:raise ValueError('Distinct ordered epoch labels required')
        self.db=sqlite3.connect(self.out/'governance.sqlite',timeout=120);self.db.row_factory=sqlite3.Row
        self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS objects(uid INTEGER PRIMARY KEY,epoch TEXT,oid TEXT,origin TEXT,raw BLOB,clean BLOB,geom BLOB,meta TEXT,reviewed INTEGER DEFAULT 0,aligned INTEGER DEFAULT 0,retained INTEGER DEFAULT 1,UNIQUE(epoch,oid));
        CREATE VIRTUAL TABLE IF NOT EXISTS object_index USING rtree(uid,x0,x1,y0,y1);
        CREATE TABLE IF NOT EXISTS events(eid INTEGER PRIMARY KEY,pair TEXT,state TEXT,before_ids TEXT,after_ids TEXT,geom BLOB,meta TEXT,reviewed INTEGER DEFAULT 0);
        CREATE VIRTUAL TABLE IF NOT EXISTS event_index USING rtree(eid,x0,x1,y0,y1);
        CREATE TABLE IF NOT EXISTS progress(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY,kind TEXT,target TEXT,response TEXT,image_sha TEXT,model_sha TEXT,created REAL);
        ''')
        self.bind_facade_residual_mode(mode)
        with rasterio.open(self.epochs[0]['source']) as ds:self.profile=ds.profile;self.aff=ds.transform;self.width=ds.width;self.height=ds.height;self.crs=ds.crs
        metric=CRS(self.cfg['metric_crs'])
        if not metric.is_projected or any(abs(a.unit_conversion_factor-1)>1e-9 for a in metric.axis_info[:2]):raise ValueError('Metric CRS required')
        self.project=Transformer.from_crs(self.crs,metric,always_xy=True).transform
    def bind_facade_residual_mode(self, mode):
        key = 'facade_residual_geometry'
        recipe = dict(version=1, mode=mode)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            prior = self.last(key)
            if prior is None and mode == 'off':
                return
            if prior is None:
                if self.db.execute('SELECT 1 FROM objects LIMIT 1').fetchone():
                    raise ValueError('Facade residual cleanup requires a new objects run')
                self.db.execute('INSERT INTO progress VALUES(?, ?)', (key, json.dumps(recipe)))
            elif prior != recipe:
                raise ValueError('Facade residual geometry recipe changed during resume')

    def metric(self,g):return transform(self.project,pixel_transform(g,self.aff))
    def area(self,g):return float(self.metric(g).area)
    def progress(self,key,value):
        self.db.execute('INSERT OR REPLACE INTO progress VALUES(?,?)',(key,json.dumps(value)));self.db.commit()
        save(self.out/'CURRENT.json',dict(stage=key,detail=value,at=time.time(),final_delivery_ready=False))
        print(json.dumps(dict(stage=key,detail=value)),flush=True)
    def last(self,key,default=None):
        r=self.db.execute('SELECT value FROM progress WHERE key=?',(key,)).fetchone();return json.loads(r[0]) if r else default
    def reindex(self,table,id_col,idx):
        self.db.execute('DELETE FROM '+idx)
        for r in self.db.execute(f'SELECT {id_col},geom FROM {table}'):
            g=decode(r['geom'])
            if not g.is_empty:
                a,b,c,d=g.bounds;self.db.execute(f'INSERT INTO {idx} VALUES(?,?,?,?,?)',(r[id_col],a,c,b,d))
        self.db.commit()
    def nearby(self,table,idx,id_col,win,extra='',params=()):
        x,y,w,h=win.flatten()
        return list(self.db.execute(f'SELECT t.* FROM {table} t JOIN {idx} i ON t.{id_col}=i.{id_col} WHERE i.x1>=? AND i.x0<=? AND i.y1>=? AND i.y0<=? '+extra,(x,x+w,y,y+h,*params)))
    def close(self):self.db.close()

def preflight(j):
    files=[]
    if j.crs.is_geographic and (j.aff.b!=0 or j.aff.d!=0):raise ValueError('Geodesic row areas require a north-up source grid')
    for dependency in j.cfg.get('supporting_files',[]):
        if sha(dependency['path'])!=dependency['sha256']:raise ValueError('Changed VRT dependency: '+dependency['path'])
        files.append(dict(role='source_repair_dependency',**dependency))
    for key,file in [('models_bundle','MANIFEST.json'),('alignment_bundle','ALIGNMENT_MANIFEST.json')]:
        if key in j.cfg:
            digest=sha(Path(j.cfg[key])/file)
            if digest!=j.cfg['bundle_sha256'][key]:raise ValueError('Unselected model bundle '+key)
    if 'release_path' in j.cfg:
        import yaml
        release=yaml.safe_load(Path(j.cfg['release_path']).read_text())
        if release['release_id']!=j.cfg['release_id']:raise ValueError('Release mismatch')
        roof=json.loads((Path(j.cfg['models_bundle'])/'MANIFEST.json').read_text())
        align=json.loads((Path(j.cfg['alignment_bundle'])/'ALIGNMENT_MANIFEST.json').read_text())
        for role,module in [('roof','recognition'),('facade','facade')]:
            if roof['models'][role]['sha256']!=release['modules'][module]['checkpoint_sha256']:raise ValueError('Retired model rejected: '+role)
        if align['files'][align['checkpoint']]!=release['modules']['alignment']['checkpoint_sha256']:raise ValueError('Retired alignment model rejected')
    for e in j.epochs:
        for name,p in [('source',e['source']),('reference',e['reference']),('objects',e['objects']),*e['evidence'].items()]:
            p=Path(p)
            if not p.is_file():raise FileNotFoundError(p)
            digest=sha(p);expected=e.get('sha256',{}).get(name)
            if expected and expected!=digest:raise ValueError('Input hash mismatch: '+str(p))
            files.append(dict(epoch=e['label'],role=name,path=str(p),sha256=digest))
        for p in [e['source'],*e['evidence'].values(),e['facade']]:
            with rasterio.open(p) as ds:
                if ds.shape!=(j.height,j.width) or ds.crs!=j.crs or ds.transform!=j.aff:raise ValueError('Source grid mismatch: '+str(p))
        ready=json.loads(Path(e['facade_receipt']).read_text())
        if ready['identity']['source_sha256']!=e['sha256']['source']:raise ValueError('E3 source binding mismatch')
        # The producing worker has sealed the large raster; verify it once here.
        expected=ready.get('sha256')
        if isinstance(expected,str) and sha(e['facade'])!=expected:raise ValueError('E3 raster changed')
        files.append(dict(epoch=e['label'],role='facade',receipt=ready))
    save(j.out/'INPUT_BINDINGS.json',files)

def supplement(j):
    """Scan every valid source pixel outside original candidates for omissions.

    Multi-context agreement proposes additional objects, always visually reviewed.
    The scan is evidence of coverage, not a proof of perfect recall.
    """
    for e in j.epochs:
        y=e['label'];folder=j.out/y;folder.mkdir(exist_ok=True);target=folder/'supplement.tif'
        key='supplement_'+y;done=j.last(key,0)
        p=j.profile.copy();p.update(count=1,dtype='uint8',nodata=None,compress='deflate',tiled=True,blockxsize=512,blockysize=512,BIGTIFF='YES');p.pop('photometric',None)
        if not target.exists():
            done=0
            with rasterio.open(target,'w',**p):pass
        with ExitStack() as stack:
            ds={k:stack.enter_context(rasterio.open(v)) for k,v in e['evidence'].items()}
            dst=stack.enter_context(rasterio.open(target,'r+'))
            for i,w in enumerate(windows(j.width,j.height)):
                if i<done:continue
                halo=Window(max(0,w.col_off-16),max(0,w.row_off-16),min(j.width,w.col_off+w.width+16)-max(0,w.col_off-16),min(j.height,w.row_off+w.height+16)-max(0,w.row_off-16))
                occupied=ndi.binary_dilation(ds['mask'].read(1,window=halo)>0,iterations=16)
                a=int(w.row_off-halo.row_off);b=int(w.col_off-halo.col_off);occupied=occupied[a:a+int(w.height),b:b+int(w.width)]
                native=probability(ds['roof'],w);c2=probability(ds['context2'],w);c4=probability(ds['context4'],w)
                valid=ds['valid'].read(1,window=w)>0
                for prob in [native,c2,c4]:
                    if not np.isfinite(prob[valid]).all() or np.any((prob[valid]<0)|(prob[valid]>1)):raise ValueError('Invalid probability in valid source coverage')
                proposal=(native>=j.cfg['supplement_native'])&(c2>=j.cfg['supplement_context'])&(c4>=j.cfg['supplement_context'])&valid&~occupied
                dst.write(proposal.astype('uint8'),1,window=w)
                # Progress is advanced only after closing/flushing the raster.
                if (i+1)%64==0:
                    dst.close();j.progress(key,i+1);dst=stack.enter_context(rasterio.open(target,'r+'))
            dst.close();j.progress(key,i+1)

def metric_pixel_spacing(j, x, y):
    xs, ys = zip(*(j.aff * p for p in ((x,y),(x+1,y),(x,y+1))))
    east, north = j.project(xs,ys)
    return (math.hypot(east[2]-east[0],north[2]-north[0]),
            math.hypot(east[1]-east[0],north[1]-north[0]))


def cut_object(g,ds,facade,threshold,*,residual_mode='off',pixel_spacing=None):
    """Subtract facade pixels and optionally assess the residual cut boundary."""
    full=bounds_window(g,ds['roof'].width,ds['roof'].height);parts=[]
    sums=dict(pixels=0,roof=0.,context=0.,facade=0.,disagreement=0.,removed=0)
    for local in windows(int(full.width),int(full.height),1024):
        win=Window(local.col_off+full.col_off,local.row_off+full.row_off,local.width,local.height)
        mask=geometry_mask(g,win)
        if not mask.any():continue
        e3=facade.read(1,window=win);spread=facade.read(2,window=win)
        native=probability(ds['roof'],win);context=probability(ds['context2'],win)
        if any(not np.isfinite(a[mask]).all() for a in [native,context,e3,spread]):raise ValueError('Nonfinite object evidence')
        kept=mask&(e3<=threshold);sums['pixels']+=int(mask.sum());sums['removed']+=int((mask&~kept).sum())
        for k,a in [('roof',native),('context',context),('facade',e3),('disagreement',spread)]:sums[k]+=float(a[mask].sum(dtype=np.float64))
        if kept.any():parts.extend(shape(q) for q,v in shapes(kept.astype('uint8'),mask=kept,transform=Affine.translation(win.col_off,win.row_off)) if v==1)
    if residual_mode != 'off':
        audit = dict(proposed_pixels=0, rejected_pixels=0, proposed_parts=0, applied_pixels=0)
        if sums['removed'] and parts:
            if full.width * full.height > FACADE_RESIDUAL_MAX_PIXELS:
                audit['assessment'] = 'object_exceeds_window_limit'
            else:
                raw = geometry_mask(g, full)
                facade_scores = facade.read(1, window=full)
                nearby_cut = raw & (facade_scores > threshold)
                kept = raw & ~nearby_cut
                candidate, detail = clip_facade_residuals(
                    kept, nearby_cut, pixel_spacing=pixel_spacing,
                    roof=probability(ds['roof'], full), context=probability(ds['context2'], full),
                    facade=facade_scores, facade_threshold=threshold,
                )
                audit.update(detail, assessment='scored')
                if residual_mode == 'apply' and detail['proposed_pixels']:
                    audit['applied_pixels'] = detail['proposed_pixels']
                    parts = [shape(q) for q,v in shapes(candidate.astype('uint8'), mask=candidate,
                        transform=Affine.translation(full.col_off, full.row_off)) if v == 1]
        sums['facade_residuals'] = audit
    clean=make_valid(unary_union(parts));n=max(1,sums['pixels'])
    for k in ['roof','context','facade','disagreement']:sums[k]/=n
    sums['removed_fraction']=sums['removed']/n
    return clean,sums

def build_object(j,oid,origin,g,ds,facade):
    """E3-cut one raw pixel-space object and derive its review triggers.

    Returns (clean, meta, reviewed, retained); shared by the objects stage and
    the supplement coordinate migration so both apply identical rules.
    """
    mode = j.cfg.get('facade_residual_cleanup', 'off')
    spacing = None
    if mode != 'off':
        x, y, _, _ = g.bounds
        spacing = metric_pixel_spacing(j, x, y)
    clean,stats=cut_object(g,ds,facade,j.cfg['facade_threshold'],residual_mode=mode,pixel_spacing=spacing)
    if origin=='SUPPLEMENT' and stats['pixels']==0:raise ValueError('Supplement object %s has no pixel support'%oid)
    reasons=[]
    if origin=='SUPPLEMENT':reasons.append('omission_candidate')
    if g.area<j.cfg['tiny_pixels']:reasons.append('tiny')
    if stats['roof']<.75 or stats['context']<.5:reasons.append('semantic_disagreement')
    if stats['removed_fraction']>.05 or stats['disagreement']>.15:reasons.append('facade_disagreement')
    if mode == 'audit' and stats['facade_residuals']['proposed_pixels']:
        reasons.append('facade_residual_candidate')
    if clean.is_empty:reasons.append('fully_filtered')
    if g.bounds[2]-g.bounds[0]>1024 or g.bounds[3]-g.bounds[1]>1024:reasons.append('large_or_merged')
    # Fixed reproducible random QA, independent of model confidence.
    if int(hashlib.sha256(oid.encode()).hexdigest()[:8],16)%100==0:reasons.append('random_audit')
    meta=dict(stats=stats,review_reasons=reasons,identity_level='OBSERVED_ROOF_COMPONENT',raw_area_m2=j.area(g),clean_area_m2=j.area(clean),facade_applied=True)
    return clean,meta,int(not reasons),int(not clean.is_empty)

def objects(j):
    import fiona
    for e in j.epochs:
        year=e['label']
        with ExitStack() as stack:
            ds={k:stack.enter_context(rasterio.open(v)) for k,v in e['evidence'].items()}
            facade=stack.enter_context(rasterio.open(e['facade']))
            src=stack.enter_context(fiona.open(e['objects']))
            def source_geoms():
                for f in src:yield f['properties']['candidate_id'],'B0',pixel_transform(shape(f['geometry']),~j.aff)
                with rasterio.open(j.out/year/'supplement.tif') as s:
                    for i,g in enumerate(supplement_pixel_shapes(s)):
                        if g is not None:yield year+'_S'+str(i),'SUPPLEMENT',make_valid(g)
            completed=0
            for oid,origin,g in source_geoms():
                if j.db.execute('SELECT 1 FROM objects WHERE epoch=? AND oid=?',(year,oid)).fetchone():continue
                clean,meta,reviewed,retained=build_object(j,oid,origin,g,ds,facade)
                j.db.execute('INSERT INTO objects(epoch,oid,origin,raw,clean,geom,meta,reviewed,retained) VALUES(?,?,?,?,?,?,?,?,?)',(year,oid,origin,encode(g),encode(clean),encode(clean),json.dumps(meta),reviewed,retained))
                completed+=1
                if completed%100==0:j.progress('objects_'+year,dict(processed=j.db.execute('SELECT count(*) FROM objects WHERE epoch=?',(year,)).fetchone()[0]))
            j.progress('objects_'+year,dict(complete=True,processed=j.db.execute('SELECT count(*) FROM objects WHERE epoch=?',(year,)).fetchone()[0]))
    j.reindex('objects','uid','object_index')

def review_image(j,epochs,g,clean=None,context=1.):
    """Native image plus highlighted target; never hide the unannotated image."""
    win=bounds_window(g,j.width,j.height,pad=max(24,int(40*context)))
    panels=[]
    for year in epochs:
        with rasterio.open(j.by_year[year]['source']) as ds:
            scale=min(1.,768/max(win.height,win.width))
            rgb=ds.read([1,2,3],window=win,out_shape=(3,max(1,round(win.height*scale)),max(1,round(win.width*scale))),resampling=Resampling.bilinear).transpose(1,2,0)
        native=Image.fromarray(rgb)
        factor=min(378/native.width,378/native.height)
        size=(max(1,round(native.width*factor)),max(1,round(native.height*factor)))
        # Resize real pixels first; drawing before upsampling would turn a
        # two-pixel outline into an opaque band covering tiny roofs.
        native=native.resize(size,Image.Resampling.NEAREST if factor>1 else Image.Resampling.LANCZOS)
        annotated=native.copy();draw=ImageDraw.Draw(annotated)
        sx=native.width/win.width;sy=native.height/win.height
        def outline(geom,color):
            if geom.is_empty:return
            if geom.geom_type=='Polygon':
                draw.line([((x-win.col_off)*sx,(y-win.row_off)*sy) for x,y in geom.exterior.coords],fill=color,width=2)
            elif hasattr(geom,'geoms'):
                for child in geom.geoms:outline(child,color)
        outline(g,'yellow')
        if clean is not None:outline(clean,'cyan')
        # Keep square pixels when laying out crops. No aspect-ratio distortion.
        canvas=Image.new('RGB',(768,410),'#202020')
        for n,img in enumerate([native,annotated]):
            canvas.paste(img,(n*384+(378-size[0])//2,28+(378-size[1])//2))
        ImageDraw.Draw(canvas).text((8,7),str(year)+' | native / yellow=source target, cyan=facade-clean proposal',fill='white');panels.append(canvas)
    out=Image.new('RGB',(768,410*len(panels)))
    for i,p in enumerate(panels):out.paste(p,(0,410*i))
    return out

_AW={}

def _align_init(cfg,epoch,width,height,crs_wkt,aff,db_path):
    """Pool worker: private model, rasters and read-only DB handle (spawn-safe)."""
    import torch
    from .raster_alignment import RetainedAlignment
    torch.set_num_threads(1);torch.use_deterministic_algorithms(False)
    _AW.update(model=RetainedAlignment(cfg['alignment_bundle'],chunk=64),src=rasterio.open(epoch['source']),ref=rasterio.open(epoch['reference']),
               valid=rasterio.open(epoch['evidence']['valid']),width=width,height=height,crs=CRS.from_wkt(crs_wkt),aff=Affine(*aff),
               db=sqlite3.connect('file:'+db_path+'?mode=ro',uri=True,timeout=120))

def _align_one(uid):
    w=_AW;model=w['model'];src,ref,valid=w['src'],w['ref'],w['valid'];width,height,aff=w['width'],w['height'],w['aff']
    clean,retained,meta_s=w['db'].execute('SELECT clean,retained,meta FROM objects WHERE uid=?',(uid,)).fetchone()
    meta=json.loads(meta_s);g=decode(clean)
    if not retained or g.is_empty:
        meta['alignment_action']='NOT_APPLICABLE_VISUALLY_EXCLUDED';return uid,g.wkb,meta,model.calls
    a,b,c,d=g.bounds;side=max(512,int(math.ceil((max(c-a,d-b)+64)/256)*256))
    ox=max(0,min(width-side,int((a+c-side)/2)));oy=max(0,min(height-side,int((b+d-side)/2)))
    win=Window(ox,oy,side,side)
    rgb=src.read([1,2,3],window=win,out_shape=(3,256,256),boundless=True,fill_value=0,resampling=Resampling.bilinear).astype('float32')[None]/255
    mask_hi=geometry_mask(g,win).astype('float32') if side<=4096 else None
    if mask_hi is not None:mask=np.asarray(Image.fromarray(mask_hi,mode='F').resize((256,256),Image.Resampling.BOX)).copy()[None,None]
    else:
        mask=np.zeros((1,1,256,256),np.float32);scale=side/256
        for yy in range(256):
            for xx in range(256):mask[0,0,yy,xx]=g.intersection(box(ox+xx*scale,oy+yy*scale,ox+(xx+1)*scale,oy+(yy+1)*scale)).area/(scale*scale)
    sv=valid.read(1,window=win,out_shape=(256,256),boundless=True,fill_value=0,resampling=Resampling.nearest).astype('float32')[None,None]
    with WarpedVRT(ref,crs=w['crs'],transform=aff*Affine.translation(ox,oy)*Affine.scale(side/64),width=64,height=64,resampling=Resampling.bilinear) as vrt:
        lr=vrt.read([1,2,3]).astype('float32')[None]/255;lv=(vrt.dataset_mask()>0).astype('float32')[None,None]
    pred=model.predict(rgb,lr,mask,sv,lv);delta=pred['resolved_total_shift_px']
    if delta is None:
        mg=g;meta.update(alignment_action='SOURCE_LOCATION_RETAINED_NO_REFERENCE_SUPPORT',alignment_measured=False,dx=None,dy=None)
    else:
        dxy=delta[0].cpu().numpy()*side/256
        if not np.isfinite(dxy).all():raise ValueError('Nonfinite V2 offset')
        mg=translate(g,xoff=float(dxy[0]),yoff=float(dxy[1]))
        if abs(mg.area-g.area)>max(1e-5,g.area*1e-9):raise ValueError('Translation changed area')
        meta.update(alignment_action='V2_TRANSLATION_APPLIED',alignment_measured=True,dx=float(dxy[0]),dy=float(dxy[1]),context_pixels=side,unmatched_probability=float(pred['unmatched_probability'][0,0].cpu()))
    meta['v2_actual_inference']=True
    return uid,mg.wkb,meta,model.calls

def alignment(j):
    """Objects are independent. Windows defaults to one V2 instance per device.
    Workers only read; this process is the single DB writer, so resume semantics (aligned=0) are unchanged."""
    import multiprocessing as mp
    workers = int(os.environ.get('ALIGN_WORKERS', '1' if os.name == 'nt' else '14'))
    if workers < 1:
        raise ValueError('ALIGN_WORKERS must be positive')
    ctx=mp.get_context('spawn');db_path=str(j.out/'governance.sqlite')
    for e in j.epochs:
        uids=[r[0] for r in j.db.execute('SELECT uid FROM objects WHERE epoch=? AND aligned=0 ORDER BY uid',(e['label'],))]
        count=0;calls=0
        if uids:
            args = (j.cfg,e,j.width,j.height,j.crs.to_wkt(),tuple(j.aff)[:6],db_path)
            with ExitStack() as stack:
                if workers == 1:
                    # Surface initialization errors directly. A failing pool initializer can respawn indefinitely.
                    _align_init(*args)
                    stack.callback(_AW.clear)
                    for key in ('db', 'src', 'ref', 'valid'):
                        stack.callback(_AW[key].close)
                    results = map(_align_one, uids)
                else:
                    pool = stack.enter_context(ctx.Pool(workers, _align_init, args))
                    results = pool.imap_unordered(_align_one, uids, chunksize=16)
                for uid,wkb_b,meta,calls in results:
                    mg=decode(wkb_b);meta['managed_area_m2']=j.area(mg)
                    j.db.execute('UPDATE objects SET geom=?,meta=?,aligned=1 WHERE uid=?',(encode(mg),json.dumps(meta),uid));count+=1
                    if count%500==0:j.progress('alignment_'+e['label'],dict(new_objects=count,workers=workers))
        j.db.commit();j.progress('alignment_'+e['label'],dict(complete=True,new_objects=count,workers=workers))
    j.reindex('objects','uid','object_index')

def facade_cut_tile(roof, facade, valid, roof_threshold, facade_threshold, *, context=None, mode='off', spacing=None):
    raw = (roof >= roof_threshold) & valid
    kept = raw & (facade <= facade_threshold)
    if mode == 'off':
        return kept, None
    candidate, report = clip_facade_residuals(
        kept, raw & (facade > facade_threshold), pixel_spacing=spacing,
        roof=roof, context=context, facade=facade, facade_threshold=facade_threshold,
        protect_window_border=True,
    )
    if mode == 'apply':
        return candidate, dict(report, applied_pixels=report['proposed_pixels'])
    return kept, dict(report, applied_pixels=0)


def geometry_proposals(j):
    """Revisit source pixels for rejected roof geometry; no fabricated polygons."""
    from .raster_inference import RetainedModels
    j.db.execute('CREATE TABLE IF NOT EXISTS geometry_proposals(uid INTEGER,variant TEXT,geom BLOB,meta TEXT,PRIMARY KEY(uid,variant))')
    rows=list(j.db.execute("SELECT * FROM objects WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1"))
    if not rows:return
    model=RetainedModels(j.cfg['models_bundle'],batch=16,load_facade=False)
    for r in rows:
        if j.db.execute('SELECT 1 FROM geometry_proposals WHERE uid=?',(r['uid'],)).fetchone():continue
        g=decode(r['raw']);e=j.by_year[r['epoch']];win=bounds_window(g,j.width,j.height,pad=64)
        variants={f'roof{rt}_facade{ft}':[] for rt,ft in [(.5,.15),(.5,.3),(.5,.5),(.35,.15),(.35,.3),(.35,.5)]}
        mode = j.cfg.get('facade_residual_cleanup', 'off')
        cleanup = {key: dict(proposed_pixels=0, applied_pixels=0) for key in variants}
        with ExitStack() as stack:
            src = stack.enter_context(rasterio.open(e['source']))
            fds = stack.enter_context(rasterio.open(e['facade']))
            vds = stack.enter_context(rasterio.open(e['evidence']['valid']))
            cds = stack.enter_context(rasterio.open(e['evidence']['context2'])) if mode != 'off' else None
            for local in windows(int(win.width),int(win.height),256):
                x=int(win.col_off+local.col_off);y=int(win.row_off+local.row_off);w=Window(x,y,256,256)
                tile=src.read([1,2,3],window=w,boundless=True,fill_value=0).transpose(1,2,0);axes=[(),(0,),(1,),(0,1)]
                pred=model.roof_batch([np.flip(tile,a).copy() for a in axes]);roof=np.stack([np.flip(p,a).copy() for p,a in zip(pred,axes)]).mean(0)
                facade=fds.read(1,window=w,boundless=True,fill_value=1);valid=vds.read(1,window=w,boundless=True,fill_value=0)>0
                context = probability(cds, w, boundless=True, fill_value=0) if cds is not None else None
                spacing = metric_pixel_spacing(j, x, y) if context is not None else None
                for rt,ft in [(.5,.15),(.5,.3),(.5,.5),(.35,.15),(.35,.3),(.35,.5)]:
                    key = f'roof{rt}_facade{ft}'
                    mask, report = facade_cut_tile(roof,facade,valid,rt,ft,context=context,mode=mode,spacing=spacing)
                    if report is not None:
                        for name in cleanup[key]:
                            cleanup[key][name] += report[name]
                    variants[key].extend(shape(q) for q,v in shapes(mask.astype('uint8'),mask=mask,transform=Affine.translation(x,y)) if v==1)
        neighbours=j.nearby('objects','object_index','uid',win,'AND t.epoch=? AND t.uid!=? AND t.retained=1',(r['epoch'],r['uid']))
        occupied=unary_union([decode(n['raw']) for n in neighbours])
        for key,parts in variants.items():
            # Only evidence spatially associated with the source observation is
            # considered; other candidates keep their original ownership.
            selected=[p for p in parts if p.intersects(g.buffer(8))]
            candidate=make_valid(unary_union(selected).intersection(g.buffer(64)).difference(occupied))
            metadata = dict(roof_four_flip=True,facade_source=e['facade'],no_size_filter=True)
            if mode != 'off':
                metadata['facade_residuals'] = cleanup[key]
            j.db.execute('INSERT INTO geometry_proposals VALUES(?,?,?,?)',(r['uid'],key,encode(candidate),json.dumps(metadata)))
        j.db.commit();j.progress('geometry_proposals',dict(uid=r['uid'],actual_b0_calls=model.forwards['roof']))

def events(j):
    # Use managed geometry for association, preserving every source observation.
    for ea,eb in zip(j.epochs,j.epochs[1:]):
        a,b=ea['label'],eb['label'];pair=a+'_'+b
        if j.last('events_'+pair):continue
        rows={}
        for year in (a,b):rows[year]=[dict(id=r['uid'],geometry=decode(r['geom'])) for r in j.db.execute('SELECT uid,geom FROM objects WHERE epoch=? AND retained=1',(year,))]
        has_r4=bool(j.db.execute("SELECT 1 FROM sqlite_master WHERE name='r4'").fetchone())
        links=[];linked=set()
        if has_r4:
            tracks={r['uid']:r['track'] for r in j.db.execute('SELECT * FROM r4')};aa={tracks[r['id']]:r['id'] for r in rows[a]};bb={tracks[r['id']]:r['id'] for r in rows[b]}
            links=[(aa[t],bb[t]) for t in aa.keys()&bb.keys()];linked={uid for p in links for uid in p}
        groups=interval_groups(rows[a],rows[b],overlap_fraction=j.cfg['association_overlap'],association_links=links)
        j.db.execute('DELETE FROM events WHERE pair=?',(pair,))
        for group in groups:
            g=group['geometry'];state=group['state'];before=group['before_ids'];after=group['after_ids']
            # Review every new/demolished candidate and every split/merge or tiny
            # stable group. Stable random QA is deterministic.
            needs=state!='stable' or len(before)!=1 or len(after)!=1 or g.area<j.cfg['tiny_pixels'] or (sum(before+after)%100==0)
            r4=[j.db.execute('SELECT track FROM r4 WHERE uid=?',(uid,)).fetchone()[0] for uid in before+after] if has_r4 else []
            if r4 and len(set(r4))>1:needs=True
            # A rule link across non-overlapping roofs needs image confirmation.
            if linked.intersection(before+after) and group['before_geometry'].intersection(group['after_geometry']).is_empty:needs=True
            meta=dict(identity_level=group['identity_level'],relation=group['segmentation_relation'],r4_tracks=r4,before_area_m2=j.area(group['before_geometry']),after_area_m2=j.area(group['after_geometry']),best_estimate=True,event_truth_validated=False,review_required=needs)
            j.db.execute('INSERT INTO events(pair,state,before_ids,after_ids,geom,meta,reviewed) VALUES(?,?,?,?,?,?,?)',(pair,state,json.dumps(before),json.dumps(after),encode(g),json.dumps(meta),int(not needs)))
        j.progress('events_'+pair,dict(groups=len(groups),before_objects=len(rows[a]),after_objects=len(rows[b])))
    j.reindex('events','eid','event_index')

def registration(j):
    """Ground-only cross-epoch residual audit; no second V2 displacement applied."""
    import cv2
    for a,b in zip(j.epochs,j.epochs[1:]):
        key='registration_'+a['label']+'_'+b['label'];path=j.out/(key+'.jsonl');done=j.last(key,0)
        with rasterio.open(a['source']) as s,rasterio.open(b['source']) as t,rasterio.open(a['evidence']['mask']) as sm,rasterio.open(b['evidence']['mask']) as tm,path.open('a',encoding='utf-8') as log:
            for i,w in enumerate(windows(j.width,j.height,4096)):
                if i<done:continue
                hh,ww=max(1,int(w.height)//4),max(1,int(w.width)//4)
                x=s.read([1,2,3],window=w,out_shape=(3,hh,ww)).transpose(1,2,0);y=t.read([1,2,3],window=w,out_shape=(3,hh,ww)).transpose(1,2,0)
                occupied=(sm.read(1,window=w,out_shape=(hh,ww))>0)|(tm.read(1,window=w,out_shape=(hh,ww))>0)
                valid=(~ndi.binary_dilation(occupied,iterations=3))&(x.max(2)>0)&(y.max(2)>0)
                sift=cv2.SIFT_create(nfeatures=2500);k1,d1=sift.detectAndCompute(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),valid.astype('uint8')*255);k2,d2=sift.detectAndCompute(cv2.cvtColor(y,cv2.COLOR_RGB2GRAY),valid.astype('uint8')*255)
                rec=dict(block=i,window=list(w.flatten()),ground_matches=0,applied=False,reason='SOURCE_GROUND_AUDIT_NO_SECOND_SHIFT_ON_V2_GEOMETRY')
                if d1 is not None and d2 is not None and len(d2)>1:
                    pairs=cv2.BFMatcher().knnMatch(d1,d2,k=2);good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
                    if len(good)>=8:
                        v=np.array([np.array(k2[m.trainIdx].pt)-k1[m.queryIdx].pt for m in good])*4
                        median=np.median(v,axis=0);res=np.linalg.norm(v-median,axis=1);inliers=v[res<=max(2.,float(np.median(res))*2)]
                        if len(inliers)>=8:rec.update(ground_matches=len(inliers),median_shift_native_px=np.median(inliers,axis=0).tolist(),residual_mad_px=float(np.median(np.linalg.norm(inliers-np.median(inliers,axis=0),axis=1))))
                log.write(json.dumps(rec)+'\n');log.flush();os.fsync(log.fileno())
                if i%16==0:j.progress(key,i+1)
            j.progress(key,i+1)

def tracking(j):
    import geopandas as gpd
    from types import SimpleNamespace
    from .tracking.rules import RuleTracker
    tracker=RuleTracker([e['label'] for e in j.epochs],j.out/'tracking')
    for e in j.epochs:
        rows=list(j.db.execute('SELECT uid,oid,geom FROM objects WHERE epoch=? AND retained=1',(e['label'],)))
        tracker.r3_by_scene['APP',e['label']]=gpd.GeoDataFrame(dict(r3_object_id=[str(r['uid']) for r in rows],source_object_id=[r['oid'] for r in rows],instance_status=['GOVERNED_OBSERVATION']*len(rows)),geometry=[j.metric(decode(r['geom'])) for r in rows],crs=j.cfg['metric_crs'])
        tracker.scenes['APP',e['label']]=SimpleNamespace(transform=Affine.identity())
    j.db.execute('CREATE TABLE IF NOT EXISTS r4(uid INTEGER PRIMARY KEY,track TEXT)');j.db.execute('DELETE FROM r4')
    if not j.db.execute('SELECT 1 FROM objects WHERE retained=1').fetchone():j.db.commit();return
    tracker.run_tracking()
    for r in tracker.track_objects.itertuples():j.db.execute('INSERT INTO r4 VALUES(?,?)',(int(r.r3_object_id),r.track_id))
    j.db.commit()

def recovery(j):
    """Re-infer missing observations indicated by actual visual presence review."""
    from .raster_inference import RetainedModels
    exists=j.db.execute("SELECT 1 FROM sqlite_master WHERE name='recovery'").fetchone()
    if not exists:return
    pending=list(j.db.execute("SELECT * FROM recovery WHERE status='PENDING'"))
    if not pending:return
    model=RetainedModels(j.cfg['models_bundle'],batch=16,load_facade=False)
    for r in pending:
        e=j.by_year[r['epoch']];g=decode(r['geom']);win=bounds_window(g,j.width,j.height,pad=64)
        parts=[]
        mode = j.cfg.get('facade_residual_cleanup', 'off')
        cleanup = dict(proposed_pixels=0, applied_pixels=0)
        with ExitStack() as stack:
            src = stack.enter_context(rasterio.open(e['source']))
            facade = stack.enter_context(rasterio.open(e['facade']))
            valid = stack.enter_context(rasterio.open(e['evidence']['valid']))
            cds = stack.enter_context(rasterio.open(e['evidence']['context2'])) if mode != 'off' else None
            for w in windows(int(win.width),int(win.height),256):
                x=int(win.col_off+w.col_off);y=int(win.row_off+w.row_off)
                tile=src.read([1,2,3],window=Window(x,y,256,256),boundless=True,fill_value=0).transpose(1,2,0)
                axes=[(),(0,),(1,),(0,1)];pred=model.roof_batch([np.flip(tile,a).copy() for a in axes]);score=np.stack([np.flip(p,a).copy() for p,a in zip(pred,axes)]).mean(0)
                f=facade.read(1,window=Window(x,y,256,256),boundless=True,fill_value=1)
                v=valid.read(1,window=Window(x,y,256,256),boundless=True,fill_value=0)>0
                context = probability(cds, Window(x,y,256,256), boundless=True, fill_value=0) if cds is not None else None
                spacing = metric_pixel_spacing(j, x, y) if context is not None else None
                mask, report = facade_cut_tile(score,f,v,.5,j.cfg['facade_threshold'],context=context,mode=mode,spacing=spacing)
                if report is not None:
                    for name in cleanup:
                        cleanup[name] += report[name]
                parts.extend(shape(q) for q,val in shapes(mask.astype('uint8'),mask=mask,transform=Affine.translation(x,y)) if val==1)
        candidates=[p for p in parts if p.intersects(g.buffer(24))]
        candidate=unary_union(candidates).intersection(box(0,0,j.width,j.height))
        # Existing geometry is never duplicated by the missing-epoch search.
        found=j.nearby('objects','object_index','uid',bounds_window(g.buffer(64),j.width,j.height),'AND t.epoch=? AND t.retained=1',(r['epoch'],))
        existing=unary_union([decode(q['raw']) for q in found]);candidate=make_valid(candidate.difference(existing))
        if candidate.is_empty:
            j.db.execute("UPDATE recovery SET status='NO_ADDITIONAL_GEOMETRY' WHERE target=?",(r['target'],))
        else:
            oid=r['epoch']+'_REC_'+r['target'][:20]
            meta=dict(origin='VISUAL_MISSING_EPOCH_B0_FOUR_FLIP_RECOVERY',recovery_evidence=json.loads(r['reason']),raw_area_m2=j.area(candidate),review_reasons=['missing_epoch_recovery'],facade_applied=True)
            if mode != 'off':
                meta['facade_residuals'] = cleanup
            j.db.execute('INSERT OR IGNORE INTO objects(epoch,oid,origin,raw,clean,geom,meta,reviewed) VALUES(?,?,?,?,?,?,?,0)',(r['epoch'],oid,'RECOVERY',encode(candidate),encode(candidate),encode(candidate),json.dumps(meta)))
            j.db.execute("UPDATE recovery SET status='RECOVERED' WHERE target=?",(r['target'],))
        j.db.commit();j.progress('recovery',dict(target=r['target'],roof_model_calls=model.forwards['roof']))
    j.reindex('objects','uid','object_index')

def raster_export(j,folder,name,table,idx,id_col,filter_sql,params,codes):
    """One owner per output pixel, outline with a halo, explicit class conflict QA."""
    folder.mkdir(parents=True,exist_ok=True);target=folder/(name+'.tif');edge_path=folder/(name+'_outline.tif');key='export_'+name
    if j.last(key,{}).get('complete'):return j.last(key)
    p=j.profile.copy();p.update(count=1,dtype='uint8',nodata=255,compress='deflate',tiled=True,blockxsize=512,blockysize=512,BIGTIFF='YES');p.pop('photometric',None)
    counts={str(c):0 for c in codes.values()};area={str(c):0. for c in codes.values()};overlap=0
    # Recreate incomplete exports; authoritative object transactions are retained.
    with rasterio.open(target,'w',**p) as dst,rasterio.open(edge_path,'w',**p) as edges,ExitStack() as stack:
        years=params if table=='objects' else str(params[0]).split('_')
        valid=[stack.enter_context(rasterio.open(j.by_year[y]['evidence']['valid'])) for y in years]
        for i,win in enumerate(windows(j.width,j.height)):
            halo=Window(max(0,win.col_off-1),max(0,win.row_off-1),min(j.width,win.col_off+win.width+1)-max(0,win.col_off-1),min(j.height,win.row_off+win.height+1)-max(0,win.row_off-1))
            found=j.nearby(table,idx,id_col,halo,filter_sql,params)
            bands=[]
            for state,code in codes.items():
                gs=[(decode(r['geom']),1) for r in found if table=='objects' or r['state']==state]
                arr=rasterize(gs,out_shape=(int(halo.height),int(halo.width)),transform=Affine.translation(halo.col_off,halo.row_off),dtype='uint8') if gs else np.zeros((int(halo.height),int(halo.width)),np.uint8)
                bands.append((code,arr))
            out=np.zeros((int(halo.height),int(halo.width)),np.uint8);hit=np.zeros_like(out)
            # Explicit priority resolves representational overlap only. Object
            # decisions and conflict pixel counts remain separately available.
            for code,arr in bands:out[arr>0]=code;hit+=arr
            coverage=np.logical_and.reduce([v.read(1,window=halo)>0 for v in valid]);out[~coverage]=255
            edge=((out>0)&(out<255))&~ndi.binary_erosion((out>0)&(out<255))
            a=int(win.row_off-halo.row_off);b=int(win.col_off-halo.col_off);sl=(slice(a,a+int(win.height)),slice(b,b+int(win.width)))
            cropped=out[sl];dst.write(cropped,1,window=win);ed=edge.astype('uint8');ed[~coverage]=255;edges.write(ed[sl],1,window=win)
            overlap+=int(((hit>1)&coverage)[sl].sum())
            # Projected area of each source pixel row, not square degrees.
            from pyproj import Geod
            geod=CRS(j.crs).get_geod() if j.crs.is_geographic else None
            for rr in range(int(win.height)):
                if geod:
                    x0,y0=j.aff*(win.col_off,win.row_off+rr);x1,y1=j.aff*(win.col_off+1,win.row_off+rr+1)
                    pa=abs(geod.polygon_area_perimeter([x0,x1,x1,x0],[y0,y0,y1,y1])[0])
                else:pa=abs(j.aff.determinant)
                for code in codes.values():
                    n=int((cropped[rr]==code).sum());counts[str(code)]+=n;area[str(code)]+=n*pa
            if i%64==0:j.progress(key,dict(block=i,complete=False))
    result=dict(complete=True,path=str(target),sha256=sha(target),outline_sha256=sha(edge_path),class_pixels=counts,class_area_m2=area,overlap_pixels_before_priority=overlap,class_codes=codes,nodata=255,background=0,area_method='source_pixel_geodesic' if j.crs.is_geographic else 'source_pixel_metric')
    save(folder/(name+'_AREA.json'),result);j.progress(key,result);return result

def export(j):
    import fiona
    products=j.out/'products';products.mkdir(exist_ok=True)
    # The GPKG contains all retained, reviewed geometries plus JSON governance.
    gpkg=products/'buildings.gpkg';tmp=products/'buildings.part.gpkg'
    if tmp.exists():tmp.unlink()
    states={}
    for r in j.db.execute('SELECT pair,state,before_ids,after_ids FROM events'):
        for uid in json.loads(r['before_ids'])+json.loads(r['after_ids']):
            current=states.setdefault(uid,{})
            if r['pair'] in current:raise ValueError('Duplicate interval assignment for object '+str(uid))
            current[r['pair']]=r['state']
    schema=dict(geometry='Unknown',properties=dict(uid='int64',object_id='str',epoch='str',area_m2='float',interval_states='str',governance='str'))
    with fiona.open(tmp,'w',driver='GPKG',layer='buildings',crs_wkt=CRS(j.cfg['metric_crs']).to_wkt(),schema=schema) as dst:
        batch=[]
        for r in j.db.execute('SELECT * FROM objects WHERE retained=1'):
            g=j.metric(decode(r['geom']));batch.append(dict(geometry=mapping(g),properties=dict(uid=r['uid'],object_id=r['oid'],epoch=r['epoch'],area_m2=g.area,interval_states=json.dumps(states.get(r['uid'],{})),governance=r['meta'])))
            if len(batch)==500:dst.writerecords(batch);batch=[]
        if batch:dst.writerecords(batch)
    os.replace(tmp,gpkg)
    schema=dict(geometry='Unknown',properties=dict(event_id='int',interval='str',state='str',area_m2='float',before_ids='str',after_ids='str',evidence='str'))
    with fiona.open(products/'events.gpkg','w',driver='GPKG',layer='events',crs_wkt=CRS(j.cfg['metric_crs']).to_wkt(),schema=schema) as dst:
        batch=[]
        for r in j.db.execute('SELECT * FROM events'):
            g=j.metric(decode(r['geom']));batch.append(dict(geometry=mapping(g),properties=dict(event_id=r['eid'],interval=r['pair'],state=r['state'],area_m2=g.area,before_ids=r['before_ids'],after_ids=r['after_ids'],evidence=r['meta'])))
            if len(batch)==500:dst.writerecords(batch);batch=[]
        if batch:dst.writerecords(batch)
    summaries=[]
    for e in j.epochs:summaries.append(raster_export(j,products/e['label'],'buildings_'+e['label'],'objects','object_index','uid','AND t.epoch=? AND t.retained=1',(e['label'],),{'building':1}))
    for a,b in zip(j.epochs,j.epochs[1:]):
        pair=a['label']+'_'+b['label'];summaries.append(raster_export(j,products/pair,'states_'+pair,'events','event_index','eid','AND t.pair=?',(pair,),{'stable':1,'demolition':3,'addition':2}))
    with (products/'area_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['product','class','area_m2','pixels'])
        for s in summaries:
            for label,code in s['class_codes'].items():writer.writerow([Path(s['path']).stem,label,s['class_area_m2'][str(code)],s['class_pixels'][str(code)]])
    save(products/'PRODUCTS.json',summaries)

def audit(j):
    pending={t:j.db.execute(f'SELECT count(*) FROM {t} WHERE reviewed=0').fetchone()[0] for t in ['objects','events']}
    pending['alignment']=j.db.execute('SELECT count(*) FROM objects WHERE aligned=0').fetchone()[0]
    pending['geometry_repairs']=j.db.execute("SELECT count(*) FROM objects WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1").fetchone()[0]
    invalid=j.db.execute("SELECT count(*) FROM events WHERE state IS NULL OR state NOT IN ('stable','addition','demolition')").fetchone()[0]
    if any(pending.values()) or invalid:raise ValueError('Incomplete governance: '+str(pending))
    if j.db.execute("SELECT 1 FROM sqlite_master WHERE name='recovery'").fetchone():
        missing=j.db.execute("SELECT count(*) FROM recovery WHERE status!='RECOVERED'").fetchone()[0]
        if missing:raise ValueError(f'{missing} visual-presence / geometry contradictions require further review; no final receipt written')
    accounted={}
    for a,b in zip(j.epochs,j.epochs[1:]):
        pair=a['label']+'_'+b['label'];ids=[]
        for r in j.db.execute('SELECT before_ids,after_ids FROM events WHERE pair=?',(pair,)):ids+=json.loads(r[0])+json.loads(r[1])
        expected=[r[0] for r in j.db.execute('SELECT uid FROM objects WHERE retained=1 AND epoch IN (?,?)',(a['label'],b['label']))]
        if len(ids)!=len(set(ids)) or set(ids)!=set(expected):raise ValueError('Temporal object conservation failed '+pair)
        accounted[pair]=len(ids)
    products=json.loads((j.out/'products/PRODUCTS.json').read_text())
    if len(products)!=len(j.epochs)*2-1:raise ValueError('Missing required products')
    for p in products:
        if sha(p['path'])!=p['sha256']:raise ValueError('Product hash changed')
        outline=Path(p['path']).with_name(Path(p['path']).stem+'_outline.tif')
        if sha(outline)!=p['outline_sha256']:raise ValueError('Outline product hash changed')
        with rasterio.open(p['path']) as ds:
            if ds.shape!=(j.height,j.width) or ds.transform!=j.aff or ds.crs!=j.crs:raise ValueError('Export grid changed')
            allowed={0,255,*p['class_codes'].values()}
            for _,win in ds.block_windows(1):
                if not set(np.unique(ds.read(1,window=win))).issubset(allowed):raise ValueError('Invalid business raster code')
    j.db.commit();j.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    manifest=[]
    for folder in ['products','visual_evidence','tracking']:
        for p in sorted((j.out/folder).rglob('*')):
            if p.is_file():manifest.append(dict(path=str(p.relative_to(j.out)),bytes=p.stat().st_size,sha256=sha(p)))
    for p in sorted(j.out.glob('registration_*.jsonl')):manifest.append(dict(path=str(p.relative_to(j.out)),bytes=p.stat().st_size,sha256=sha(p)))
    for p in [j.path,j.out/'INPUT_BINDINGS.json',j.out/'COVERAGE_REPAIR_COMPLETE.json',*sorted((j.out/'source_repair').glob('*/REPAIR_COMPLETE.json'))]:
        if p.is_file() and p.is_relative_to(j.out):manifest.append(dict(path=str(p.relative_to(j.out)),bytes=p.stat().st_size,sha256=sha(p)))
    archived=j.out/'ARCHIVED_FILES.json'
    if archived.exists():
        combined={r['path']:r for r in json.loads(archived.read_text())}
        combined.update({r['path']:r for r in manifest});manifest=list(combined.values())
    manifest.append(dict(path='governance.sqlite',bytes=(j.out/'governance.sqlite').stat().st_size,sha256=sha(j.out/'governance.sqlite')))
    deterministic=j.cfg.get('review_mode')=='deterministic'
    extra=dict(review_mode='DETERMINISTIC_NO_VLM',confidence_tiers=__import__('urban_monitor.submeter.auto_review',fromlist=['x']).tier_summary(j.db)) if deterministic else {}
    if review_mode(j.cfg) == 'api':
        opts = api_settings(j.cfg)
        counts = dict.fromkeys(REVIEW_STAGES, 0)
        counts.update(j.db.execute(
            "SELECT coalesce(json_extract(response,'$.stage'),'legacy_unclassified'),count(*) "
            "FROM reviews GROUP BY 1"))
        extra.update(review_mode='API_VISION', review_model=opts['model'],
                     review_endpoint=opts['endpoint'], review_count=sum(counts.values()),
                     review_records_by_stage=counts)
    claim='BEST_ESTIMATE_DETERMINISTIC_NO_VISUAL_REVIEW_NOT_GT_VALIDATED' if deterministic else 'BEST_ESTIMATE_WITH_REVIEW_NOT_INDEPENDENT_GT_CERTIFIED'
    save(j.out/'DELIVERY.json',dict(stage='AUTOMATED_PROCESSING_COMPLETE',final_delivery_ready=True,unknown_business_states=invalid,unreviewed=pending,temporal_objects_accounted=accounted,files=manifest,accuracy_claim=claim,perfect_recall_certified=False,local_transfer_verified=False,**extra))

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--stage',choices=STAGES,required=True);a=p.parse_args();j=Job(a.manifest)
    try:
        if a.stage=='coverage_repair':
            from .coverage_repair import repair
            repair(j)
        elif a.stage in ('object_review','event_review','geometry_review'):
            if j.cfg.get('review_mode')=='deterministic':
                from .auto_review import run_auto_review
                run_auto_review(j,a.stage)
            else:
                from .visual_review import run_review
                run_review(j,a.stage)
        else:globals()[a.stage](j)
    finally:j.close()

if __name__=='__main__':main()
