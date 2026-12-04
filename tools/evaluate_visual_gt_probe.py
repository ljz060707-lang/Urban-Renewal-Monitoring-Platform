"""Queued, resumable existing-GT review comparison; never edits production."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
from PIL import Image
from urban_monitor.submeter.full_delivery import Job,save
from urban_monitor.submeter.visual_review import Reviewer,OBJECT_PROMPT


PRESENCE_PROMPT='''Inspect only the area inside the cyan rectangle in the right panel. The left panel is the same unannotated image. Describe the actual surface and its surroundings first. Decide whether a visible constructed building roof occupies a substantial part of the target. Do not assume a building from the outline. Roads, fields, vegetation, water and bare ground are not roofs. Return JSON with evidence, presence (yes, no, or uncertain), and confidence (0..1). This is a presence question only; do not assess complete boundaries or temporal changes.'''


def run(root,probe,wait_unit=None,wait_queue=None):
    root=Path(root);probe=Path(probe)
    while wait_unit:
        state=subprocess.check_output(['systemctl','show','--property=ActiveState','--value',wait_unit],text=True).strip()
        terminal=True
        if wait_queue:
            queue=json.loads((root/wait_queue).read_text())
            for path in queue['manifests']:
                cfg=json.loads(Path(path).read_text());p=root/cfg['output']/'PROFILE.json'
                terminal=terminal and p.exists() and json.loads(p.read_text()).get('status') in ('COMPLETE','AUDIT_BLOCKED','FAILED')
        # 'activating (auto-restart)' and failed are not a released GPU lease.
        if state=='inactive' and terminal:break
        time.sleep(10)
    cfg=json.loads((root/'outputs/full_delivery_v6/REPAIRED_MANIFEST.json').read_text());cfg['output']='outputs/visual_gt_probe_20261204'
    selection=json.loads((probe/'SELECTION.json').read_text())
    if selection.get('label_codec')!='WHU_VISIBLE_WHITE_BINARY_PIL_V1' or selection.get('test_read') is not False:raise ValueError('Unverified or prohibited GT encoding')
    for row in selection['samples']:
        if hashlib.sha256((probe/row['gt_patch']).read_bytes()).hexdigest()!=row['gt_patch_sha256']:raise ValueError('Probe GT changed')
    out=root/cfg['output'];out.mkdir(exist_ok=True);save(out/'MANIFEST.json',cfg);j=Job(out/'MANIFEST.json');reviewer=Reviewer(j)
    results=[]
    try:
        for row in selection['samples']:
            if hashlib.sha256((probe/row['image']).read_bytes()).hexdigest()!=row['image_sha256']:raise ValueError('Probe image changed')
            im=Image.open(probe/row['image']).convert('RGB')
            # The baseline uses its actual parser. The candidate's raw response
            # is retained separately; malformed/uncertain is not counted correct.
            target='whu_'+row['id'];name=hashlib.sha256((target+OBJECT_PROMPT+hashlib.sha256(im.tobytes()).hexdigest()).encode()).hexdigest()
            baseline=reviewer.ask(im,OBJECT_PROMPT,'object',target)
            # Compare prompts on exactly the JPEG bytes the baseline retained
            # and actually consumed, not an earlier pre-recompression image.
            exact=out/'visual_evidence/object'/(name+'.jpg');im=Image.open(exact).convert('RGB');image_sha=hashlib.sha256(exact.read_bytes()).hexdigest()
            cache=out/(row['id']+'_presence.json')
            candidate=json.loads(cache.read_text()) if cache.exists() else {}
            if not(candidate.get('image_sha256')==image_sha and candidate.get('prompt')==PRESENCE_PROMPT and candidate.get('model_manifest_sha256')==reviewer.identity):
                messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':PRESENCE_PROMPT}]}]
                text=reviewer.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                inputs=reviewer.processor(text=[text],images=[im],return_tensors='pt').to('cuda');start=time.monotonic()
                with reviewer.torch.inference_mode():generated=reviewer.model.generate(**inputs,max_new_tokens=256,do_sample=False)
                raw=reviewer.processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
                try:
                    v=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);presence=v.get('presence');prediction={'yes':True,'no':False}.get(presence)
                except (ValueError,TypeError):prediction=None
                candidate=dict(raw_response=raw,prediction=prediction,prompt=PRESENCE_PROMPT,seconds=time.monotonic()-start,model_manifest_sha256=reviewer.identity,image_sha256=image_sha)
                save(cache,candidate)
            category=baseline.get('candidate_class');prediction=True if category in ('roof_only','roof_and_facade') else False if category=='nonbuilding' else None
            results.append(dict(id=row['id'],gt=row['gt_building_present'],gt_fraction=row['gt_fraction'],baseline=baseline,baseline_presence=prediction,candidate=candidate))
            save(out/'RESULT.json',dict(status='RUNNING',results=results,total=len(selection['samples']),city_calibration=False,production_modified=False))
        metrics={}
        for name in ('baseline','candidate'):
            pairs=[(r['gt'],r['baseline_presence'] if name=='baseline' else r['candidate']['prediction']) for r in results]
            metrics[name]=dict(total=len(pairs),correct=sum(g==p for g,p in pairs if p is not None),unresolved=sum(p is None for g,p in pairs),false_positive=sum(not g and p is True for g,p in pairs),false_negative=sum(g and p is False for g,p in pairs),gt_positive=sum(g for g,p in pairs),gt_negative=sum(not g for g,p in pairs))
        save(out/'RESULT.json',dict(status='COMPLETE',results=results,metrics=metrics,city_calibration=False,test_read=False,production_modified=False,automatic_promotion=False))
    finally:j.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--probe',required=True);p.add_argument('--wait-unit');p.add_argument('--wait-queue');a=p.parse_args();run(a.root,a.probe,a.wait_unit,a.wait_queue)
