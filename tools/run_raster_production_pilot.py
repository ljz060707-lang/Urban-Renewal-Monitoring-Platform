"""Compare serial/batched retained inference and inspect optional native flips."""
from pathlib import Path
import argparse,json,time
import numpy as np
import rasterio
from PIL import Image,ImageDraw
from urban_monitor.submeter.raster_inference import RetainedModels,source_blocks


def main():
    p=argparse.ArgumentParser();p.add_argument('--models',required=True);p.add_argument('--inputs',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    models=RetainedModels(a.models,batch=16);torch=models.torch
    items=json.loads((Path(a.inputs)/'PILOTS.json').read_text());results=[]
    tested_batches=[]
    with rasterio.open(Path(a.inputs)/items[0]['path']) as d:tile=d.read([1,2,3],window=rasterio.windows.Window(256,256,256,256)).transpose(1,2,0)
    for batch in [8,16,24,32,48,64]:
        try:
            torch.cuda.reset_peak_memory_stats();t=time.monotonic()
            for _ in range(3):models.roof_batch([tile]*batch)
            torch.cuda.synchronize();elapsed=time.monotonic()-t
            tested_batches.append(dict(batch=batch,tiles_per_second=3*batch/elapsed,peak_bytes=torch.cuda.max_memory_allocated()))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache();break
    selected=max(tested_batches,key=lambda x:x['tiles_per_second'])['batch'];models.batch=selected
    for item in items:
        with rasterio.open(Path(a.inputs)/item['path']) as d:
            rgb=d.read([1,2,3]).transpose(1,2,0);block=next(source_blocks(d.width,d.height,core=max(d.width,d.height)))
            t=time.monotonic();base,_,_=models.roof_context(rgb,block)
            refined,spread,count=models.roof_context(rgb,block,refine=True)
            facade=models.facade_core(d,block)
            serial=None
            if item['epoch']==items[0]['epoch']:
                models.batch=1;serial,_,_=models.roof_context(rgb,block);models.batch=selected
            record=dict(**item,batch=selected,seconds=time.monotonic()-t,roof_pixels=int((base>.5).sum()),refined_pixels=int((refined>.5).sum()),refined_tiles=count,
                        tta_changed_pixels=int(((base>.5)!=(refined>.5)).sum()),tta_mean_disagreement=float(spread.mean()),facade_pixels=int((facade>.5).sum()))
            if serial is not None:
                union=((base>.5)|(serial>.5)).sum();inter=((base>.5)&(serial>.5)).sum()
                record.update(batch_iou=float(inter/max(1,union)) if union else 1.,batch_crossing_fraction=float(((base>.5)!=(serial>.5)).mean()),batch_max_difference=float(np.abs(base-serial).max()))
            results.append(record)
            canvas=Image.new('RGB',(2048,1054),'white');draw=ImageDraw.Draw(canvas)
            variants=[('Source',rgb),('B0 retained',np.where((base>.5)[:,:,None],rgb*.45+np.array([30,170,50]),rgb)),
                      ('Native flip refinement',np.where((refined>.5)[:,:,None],rgb*.45+np.array([30,170,50]),rgb)),
                      ('E3 facade diagnostic',np.where((facade>.5)[:,:,None],rgb*.45+np.array([210,40,30]),rgb))]
            for i,(title,img) in enumerate(variants):
                small=Image.fromarray(np.clip(img,0,255).astype('uint8')).resize((512,1024//2))
                # Two rows: complete 1024 view and a central detail at native size.
                canvas.paste(small,(i*512,30));canvas.paste(Image.fromarray(np.clip(img[256:768,256:768],0,255).astype('uint8')),(i*512,542));draw.text((i*512+8,8),title,fill='black')
            canvas.save(out/(Path(item['path']).stem+'.jpg'),quality=90)
            np.savez_compressed(out/(Path(item['path']).stem+'.npz'),base=base.astype('float16'),refined=refined.astype('float16'),facade=facade.astype('float16'),spread=spread.astype('float16'))
            print(json.dumps(record),flush=True)
            (out/'PROGRESS.json').write_text(json.dumps(dict(completed=len(results),total=len(items),records=results),indent=2))
    comparisons=[r for r in results if 'batch_iou' in r]
    verdict=all(r['batch_iou']>.999 and r['batch_crossing_fraction']<.001 for r in comparisons)
    (out/'PILOT_RECEIPT.json').write_text(json.dumps(dict(batch_gate_pass=verdict,batch_benchmarks=tested_batches,selected_batch=selected,
        visual_review_required=True,accuracy_gt_used=False,tta_not_automatically_promoted=True,records=results),indent=2))
    if not verdict:raise SystemExit('Batched inference deviated beyond scheduling tolerance')

if __name__=='__main__':main()
