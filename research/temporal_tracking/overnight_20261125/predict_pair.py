"""Reusable research inference for the delivered checkpoint, with explicit grid/date scope."""
from pathlib import Path
from datetime import date
import argparse,hashlib,json,time
import numpy as np
from PIL import Image
import torch
from train import StateModel,save_json

HEADS=('cd','new','dem','stable','presence1','presence2')

def read_image(path):
    path=Path(path)
    if path.suffix.lower() in ('.tif','.tiff'):
        import rasterio
        with rasterio.open(path) as src:
            if src.count<3 or src.dtypes[0]!='uint8':raise ValueError('Expected 8-bit RGB imagery; supply an explicit radiometric conversion for other inputs')
            image=src.read([1,2,3]).transpose(1,2,0)
            valid=src.dataset_mask()>0
            grid=dict(crs=str(src.crs) if src.crs else None,transform=list(src.transform),width=src.width,height=src.height)
        return image,valid,grid
    with Image.open(path) as im:
        valid=np.asarray(im.getchannel('A'))>0 if 'A' in im.getbands() else np.ones((im.height,im.width),bool)
        image=np.asarray(im.convert('RGB')).copy()
    return image,valid,None

def temporal_status(first,second):
    if not first and not second:return 'UNDATED_RESEARCH_PAIR'
    if not first or not second:raise ValueError('Provide both actual acquisition dates, or omit both')
    a,b=date.fromisoformat(first),date.fromisoformat(second)
    if a==b:raise ValueError('DUPLICATE_EPOCH: identical acquisition dates do not establish an independent temporal interval')
    if b<a:raise ValueError('T2 acquisition date must be later than T1; refusing to silently invert event directions')
    return 'DATED_RESEARCH_PAIR'

def validate_pair(a,b,g1,g2):
    if a.shape!=b.shape:raise ValueError('T1/T2 pixel dimensions differ')
    if (g1 is None)!=(g2 is None):raise ValueError('Mixed georeferenced and ungeoreferenced inputs need explicit alignment')
    if g1!=g2:raise ValueError('T1/T2 CRS or pixel grid differs; explicit co-registration is required')

@torch.no_grad()
def predict(model,a,b,device):
    h,w=a.shape[:2]
    if h*w>16_777_216:raise ValueError('This research entry point accepts AOI clips up to4096x4096 pixels; use a windowed city runner for larger scenes')
    result={k:np.zeros((h,w),np.float32) for k in HEADS}
    result.update(semantic_id1=np.zeros((h,w),'uint8'),semantic_id2=np.zeros((h,w),'uint8'))
    model.eval()
    for y in range(0,h,256):
        for x in range(0,w,256):
            dy=min(256,h-y);dx=min(256,w-x)
            pa=np.zeros((256,256,3),'uint8');pb=pa.copy();pa[:dy,:dx]=a[y:y+dy,x:x+dx];pb[:dy,:dx]=b[y:y+dy,x:x+dx]
            aa=torch.from_numpy(pa.transpose(2,0,1).copy()).float().to(device)[None]/255
            bb=torch.from_numpy(pb.transpose(2,0,1).copy()).float().to(device)[None]/255
            with torch.autocast('cuda',enabled=device.type=='cuda'):out=model(aa,bb)
            for k in HEADS:result[k][y:y+dy,x:x+dx]=out[k].float().sigmoid()[0,:dy,:dx].cpu().numpy()
            for source,target in [('sem1','semantic_id1'),('sem2','semantic_id2')]:
                result[target][y:y+dy,x:x+dx]=out[source].argmax(1)[0,:dy,:dx].cpu().numpy().astype('uint8')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--variant',choices=['baseline','factorized','factorized_scan'])
    p.add_argument('--t1',required=True);p.add_argument('--t2',required=True);p.add_argument('--date1');p.add_argument('--date2')
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');args=p.parse_args()
    status=temporal_status(args.date1,args.date2)
    a,v1,g1=read_image(args.t1);b,v2,g2=read_image(args.t2);validate_pair(a,b,g1,g2)
    torch.set_num_threads(4);device=torch.device(args.device)
    payload=torch.load(args.checkpoint,map_location='cpu')
    variant=payload.get('variant',args.variant) if isinstance(payload,dict) else args.variant
    if variant not in ('baseline','factorized','factorized_scan'):raise ValueError('Checkpoint has no variant; provide --variant explicitly')
    if args.variant and args.variant!=variant:raise ValueError('Requested model variant differs from checkpoint metadata')
    model=StateModel(variant).to(device);model.load_state_dict(payload.get('model',payload),strict=True)
    result=predict(model,a,b,device);valid=v1&v2
    for k in HEADS:result[k][~valid]=np.nan
    result['valid']=valid
    folder=Path(args.output);folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'research_probabilities.npz',**result)
    for k in HEADS:
        preview=np.nan_to_num(result[k],nan=0.)
        Image.fromarray((preview*255).round().astype('uint8')).save(folder/(k+'_probability.png'))
    if g1 is not None:
        import rasterio
        from affine import Affine
        for k in HEADS:
            with rasterio.open(folder/(k+'_probability.tif'),'w',driver='GTiff',width=a.shape[1],height=a.shape[0],count=1,dtype='float32',
                crs=g1['crs'],transform=Affine(*g1['transform'][:6]),nodata=float('nan'),compress='deflate') as dst:dst.write(result[k],1)
    metadata=dict(variant=variant,checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        t1=str(Path(args.t1).resolve()),t2=str(Path(args.t2).resolve()),acquisition_date1=args.date1,acquisition_date2=args.date2,temporal_status=status,
        grid=g1,shape=list(a.shape),valid_pixels=int(valid.sum()),created=time.time(),ground_truth_read_during_inference=False,
        directional_temporal_order_status='unqualified_mixed_source_order',
        directional_interpretation='Training used S2Looking Image1/Image2 and other source protocols without full chronological harmonization. New/dem heads are source-protocol research outputs; ordered input dates alone do not qualify physical event directions.',
        interpretation='Raw research probabilities. Dated pairs do not certify physical identity, ground footprints, or event accuracy. PNG previews use0 for invalid pixels; authoritative NPZ/TIF use valid/nodata.',
        semantic_scope='SECOND training categories1..6, only building5 name verified; semantic channel0 had no valid categorical GT',
        preprocessing='RGB/255 then model ImageNet normalization; native256 nonoverlapping tiles, identical to validation tiling')
    save_json(folder/'INFERENCE_RECEIPT.json',metadata);print(json.dumps(metadata,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
