"""Small real-image semantic controls for prompt anchoring; no label promotion."""
import argparse,json
from pathlib import Path
from shapely.geometry import box
from urban_monitor.submeter.full_delivery import Job,review_image,save
from urban_monitor.submeter.visual_review import Reviewer,OBJECT_PROMPT


NEUTRAL='''The outline is only a location marker; it is not a model prediction and does not imply a building. Inspect the actual pixels inside the cyan polygon in the right panel and the same unannotated left panel. Describe whether those pixels show pavement or road lanes, vegetation or field beds, a vertical wall, or a constructed horizontal roof. Choose candidate_class from roof_only, facade_only, roof_and_facade, nonbuilding, indeterminate. Use roof_coverage complete, incomplete, or indeterminate. Return candidate_class, roof_coverage, confidence (0..1), reason. A road or vegetation must be nonbuilding even if it is smooth or enclosed by an outline. Do not count a roof elsewhere in the image as inside this target.'''


def run(root):
    root=Path(root);cfg=json.loads((root/'outputs/full_delivery_v6/REPAIRED_MANIFEST.json').read_text());cfg['output']='outputs/semantic_controls_20261204';out=root/cfg['output'];out.mkdir(exist_ok=True);save(out/'MANIFEST.json',cfg);j=Job(out/'MANIFEST.json');reviewer=Reviewer(j);results=[]
    cases=[dict(name='road_lanes',epoch='2019',bounds=[6878,55354,6902,55372]),dict(name='vegetated_target',epoch='2019',bounds=[6775,55361,6790,55372]),dict(name='blue_roof',epoch='2018',bounds=[6325,55530,6355,55550])]
    try:
        for c in cases:
            g=box(*c['bounds']);im=review_image(j,[c['epoch']],g,g,context=1);im.save(out/(c['name']+'.jpg'),quality=95)
            a=reviewer.ask(im,OBJECT_PROMPT,'object',c['name']+'_production_prompt')
            b=reviewer.ask(im,NEUTRAL,'object',c['name']+'_neutral_prompt')
            # Unconstrained description distinguishes target-class prompt bias
            # from a more general failure to read the retained source pixels.
            from PIL import Image
            exact=Image.open(out/(c['name']+'.jpg')).convert('RGB')
            description_prompt='Describe what is visibly present in this overhead image. Identify the surface inside the cyan rectangle, using the unannotated left panel for reference. Do not assume a building. Answer in plain text.'
            messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':description_prompt}]}]
            text=reviewer.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=reviewer.processor(text=[text],images=[exact],return_tensors='pt').to('cuda')
            with reviewer.torch.inference_mode():generated=reviewer.model.generate(**inputs,max_new_tokens=256,do_sample=False)
            description=reviewer.processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
            results.append(dict(**c,production_prompt=a,neutral_prompt=b,free_description_prompt=description_prompt,free_description=description))
            save(out/'RESULT.json',dict(status='RUNNING',results=results,human_ground_truth=False,production_modified=False))
        save(out/'RESULT.json',dict(status='COMPLETE',results=results,human_ground_truth=False,production_modified=False,automatic_promotion=False))
    finally:j.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
