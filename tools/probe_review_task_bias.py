"""Isolated image/prompt ablations; diagnostic evidence, never human labels.

Uses the sealed model and original image pixels. No production decisions are
written. Open descriptions, broad surface classes and prompt order are compared
before considering a new review policy.
"""
import argparse,hashlib,json,time
from pathlib import Path
import rasterio
from PIL import Image
from shapely.geometry import box
from urban_monitor.submeter.full_delivery import Job,bounds_window,review_image,save
from urban_monitor.submeter.visual_review import Reviewer


def run(root):
    root=Path(root);cfg=json.loads((root/'outputs/full_delivery_v6/REPAIRED_MANIFEST.json').read_text())
    cfg['output']='outputs/review_task_bias_20261204';out=root/cfg['output'];out.mkdir(exist_ok=True)
    save(out/'MANIFEST.json',cfg);j=Job(out/'MANIFEST.json');reviewer=Reviewer(j)
    previous=json.loads((root/'outputs/semantic_controls_20261204/RESULT.json').read_text())['results']
    results=[]
    def ask(im,prompt,key):
        path=out/(key+'.jpg');im.save(path,quality=95);im=Image.open(path).convert('RGB')
        digest=hashlib.sha256(path.read_bytes()).hexdigest();record=out/(key+'.json')
        if record.exists():
            v=json.loads(record.read_text())
            if v['image_sha256']==digest and v['prompt']==prompt and v['model_manifest_sha256']==reviewer.identity:return v
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text=reviewer.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=reviewer.processor(text=[text],images=[im],return_tensors='pt').to('cuda');start=time.monotonic()
        with reviewer.torch.inference_mode():generated=reviewer.model.generate(**inputs,max_new_tokens=256,do_sample=False)
        raw=reviewer.processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        v=dict(prompt=prompt,image_sha256=digest,model_manifest_sha256=reviewer.identity,response=raw,seconds=time.monotonic()-start)
        save(record,v);return v
    try:
        for case in previous:
            g=box(*case['bounds']);panel=review_image(j,[case['epoch']],g,g)
            with rasterio.open(j.by_year[case['epoch']]['source']) as ds:
                w=bounds_window(g,ds.width,ds.height,pad=32);native=Image.fromarray(ds.read([1,2,3],window=w).transpose(1,2,0))
                w=bounds_window(g,ds.width,ds.height,pad=2);target=Image.fromarray(ds.read([1,2,3],window=w).transpose(1,2,0))
            native.thumbnail((768,768));target.thumbnail((768,768))
            # Qwen requires both input dimensions >=28. Nearest-neighbour
            # display enlargement preserves source support; it adds no detail.
            if min(target.size)<28:
                factor=28/min(target.size);target=target.resize(tuple(max(28,round(v*factor)) for v in target.size),Image.Resampling.NEAREST)
            prompts=[
                ('panel_surface',panel,'Look at the cyan rectangle in the right panel; the left panel is unannotated. '),
                ('native_surface',native,'Look at the centre of this unannotated satellite crop. '),
                ('target_surface',target,'Look at this small unannotated satellite crop. '),
            ]
            base='First describe the visible texture and context without assuming a structure. Then identify the main surface. Return JSON with evidence and surface, where surface is one of ROAD, VEGETATION, ROOF, WALL, WATER, OTHER, UNRESOLVED. Do not infer a building from an outline.'
            for variant,im,prefix in prompts:
                results.append(dict(case=case['name'],variant=variant,**ask(im,prefix+base,case['name']+'_'+variant)))
                save(out/'RESULT.json',dict(status='RUNNING',results=results,human_ground_truth=False,production_modified=False))
            reverse='Look at the cyan rectangle in the right panel; the left panel is unannotated. '+base.replace('ROAD, VEGETATION, ROOF, WALL, WATER, OTHER, UNRESOLVED','UNRESOLVED, OTHER, WATER, WALL, ROOF, VEGETATION, ROAD')
            results.append(dict(case=case['name'],variant='reverse_enum',**ask(panel,reverse,case['name']+'_reverse_enum')))
            staged='An earlier unconstrained description of these same pixels was: '+case['free_description']+'\nTreat that description as fallible context, not truth. Verify it against the actual image. '+prompts[0][2]+base
            results.append(dict(case=case['name'],variant='description_then_surface',**ask(panel,staged,case['name']+'_description_then_surface')))
        save(out/'RESULT.json',dict(status='COMPLETE',results=results,human_ground_truth=False,production_modified=False,automatic_promotion=False))
    finally:j.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
