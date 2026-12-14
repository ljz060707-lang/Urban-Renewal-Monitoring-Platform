"""Local, image-grounded visual adjudication with immutable response receipts.

The model is an auxiliary reviewer, not a ground-truth oracle. No missing model,
parse error, or failed inference is silently converted into a business state.
"""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
from shapely.ops import unary_union
from shapely.geometry import GeometryCollection
from .full_delivery import decode,encode,review_image,STATES

def parse_review(raw,kind,prompt):
    answer=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    if kind=='object':
        if 'candidate_class' in answer:
            category=answer['candidate_class'];coverage=answer.get('roof_coverage')
            if category not in ['roof_only','facade_only','roof_and_facade','nonbuilding','indeterminate'] or coverage not in ['complete','incomplete','indeterminate']:raise ValueError('Bad visual geometry category')
            answer.update(building=category!='nonbuilding',geometry='exclude' if category=='nonbuilding' else 'clean',
                          geometry_sufficient=category=='roof_only' and coverage=='complete',
                          facade_remaining=category in ['facade_only','roof_and_facade'],roof_missing=coverage=='incomplete')
        if type(answer.get('building')) is not bool or answer.get('geometry') not in ['clean','raw','exclude']:raise ValueError('Bad object decision')
        if answer['building'] and answer['geometry']=='exclude':raise ValueError('Contradictory object decision')
        if 'geometry_sufficient' in prompt and any(type(answer.get(k)) is not bool for k in ['geometry_sufficient','facade_remaining','roof_missing']):raise ValueError('Missing geometry assessment')
    elif answer.get('state') not in (*STATES,'not_building'):raise ValueError('Bad event state')
    confidence=float(answer['confidence'])
    if not 0<=confidence<=1 or not isinstance(answer.get('reason'),str):raise ValueError('Bad evidence fields')
    answer['confidence']=confidence
    return answer

class Reviewer:
    def __init__(self,j):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
        self.torch=torch;self.j=j
        receipt=Path(j.cfg['visual_receipt'])
        manifest=json.loads(receipt.read_text());self.identity=hashlib.sha256(receipt.read_bytes()).hexdigest()
        if j.cfg.get('visual_manifest_sha256',self.identity)!=self.identity:raise ValueError('Unselected visual model manifest')
        root=Path(j.cfg['visual_model'])
        # Verify downloaded model identity before executing it; no remote code.
        from .raster_inference import sha
        for name,digest in manifest['files'].items():
            if sha(root/name)!=digest:raise ValueError('Visual model binding mismatch: '+name)
        self.processor=AutoProcessor.from_pretrained(root,local_files_only=True,min_pixels=256*28*28,max_pixels=1536*28*28)
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(root,local_files_only=True,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
    def ask_many(self,requests):
        from .visual_review_queue import ask_many
        return ask_many(self,requests)

    def ask(self,image,prompt,kind,target):
        folder=self.j.out/'visual_evidence'/kind;folder.mkdir(parents=True,exist_ok=True)
        name=hashlib.sha256((str(target)+prompt+hashlib.sha256(image.tobytes()).hexdigest()).encode()).hexdigest()
        image_path=folder/(name+'.jpg');image.save(image_path,quality=95)
        digest=hashlib.sha256(image_path.read_bytes()).hexdigest()
        # The exact bytes retained as evidence are also the model input.
        from PIL import Image
        image=Image.open(image_path).convert('RGB')
        # Cache only a matching exact image + prompt + model result.
        cached=folder/(name+'.json')
        if cached.exists():
            r=json.loads(cached.read_text())
            if r['model_sha']==self.identity and r['image_sha']==digest:return r['answer']
        for attempt in range(3):
            messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt+' Return only one JSON object, no markdown.'}]}]
            text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=self.processor(text=[text],images=[image],return_tensors='pt').to('cuda')
            with self.torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=512,do_sample=False)
            raw=self.processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
            try:
                answer=parse_review(raw,kind,prompt)
            except (ValueError,KeyError,TypeError) as exc:
                (folder/(name+f'.parse_failure_{attempt}.txt')).write_text(raw,encoding='utf-8')
                prompt+=' Use strict JSON booleans and exactly the requested enum values.'
                if attempt==2:raise RuntimeError('Visual response invalid for '+str(target)) from exc
                continue
            record=dict(answer=answer,raw_response=raw,prompt=prompt,image_sha=digest,model_sha=self.identity,at=time.time())
            from .full_delivery import save
            save(cached,record)
            self.j.db.execute('INSERT INTO reviews(kind,target,response,image_sha,model_sha,created) VALUES(?,?,?,?,?,?)',(kind,str(target),json.dumps(record),digest,self.identity,time.time()));self.j.db.commit()
            return answer

OBJECT_PROMPT='''Inspect the actual satellite pixels inside the CYAN target outline in the RIGHT panel. The LEFT panel is the same image without annotations. Yellow is the previous candidate; colours of outlines are not evidence of building presence. Classify the cyan target as exactly one: roof_only (horizontal building roof), facade_only (vertical building wall), roof_and_facade (both), nonbuilding (vegetation, road, water, shadow or artefact), indeterminate. A wall with rows of windows is a facade, not a roof; not every image contains walls. Separately assess whether the target contains the complete visible roof belonging to the yellow candidate, using roof_coverage: complete, incomplete or indeterminate. Preserve small real roofs. Return one JSON with candidate_class, roof_coverage, confidence (0..1), and reason describing the actual texture and edges. Do not assert a roof based on the contour alone.'''

EVENT_PROMPT='''Compare the same yellow-marked target in the time-ordered satellite images. Determine stable (roof exists in both compared periods), addition (absent before, present after), demolition (present before, absent after), or not_building (no building in either). Look beyond the outline for shifted roofs. Roof colour, shadows, image seams, viewpoint, segmentation fragments and changed outline alone do not prove demolition/addition. Tiny buildings require inspection of the native image. Return {"state":"stable/addition/demolition/not_building","confidence":0..1,"reason":"specific visible before/after evidence"}. Choose the best supported state and record uncertainty in confidence.'''

def run_review(j,stage):
    from .review_backend import ApiReviewer, review_mode
    api = review_mode(j.cfg) == 'api'
    reviewer = ApiReviewer(j, stage) if api else Reviewer(j)
    count = 0
    if stage=='geometry_review':
        for r in list(j.db.execute("SELECT * FROM objects WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1")):
            g=decode(r['raw']);meta=json.loads(r['meta']);attempts=[];accepted=None
            for p in j.db.execute('SELECT * FROM geometry_proposals WHERE uid=? ORDER BY variant',(r['uid'],)):
                candidate=decode(p['geom'])
                if candidate.is_empty:continue
                im=review_image(j,[r['epoch']],g.union(candidate),candidate,context=2)
                answer=reviewer.ask(im,OBJECT_PROMPT+' This is an independently re-inferred geometry proposal. Judge the CYAN boundary strictly; do not accept residual vertical walls or missing top roofs.','object',str(r['uid'])+'_'+p['variant'])
                attempts.append(dict(variant=p['variant'],answer=answer))
                if answer.get('building') is True and answer.get('geometry')=='clean' and answer.get('geometry_sufficient') is True and answer.get('facade_remaining') is False and answer.get('roof_missing') is False and answer['confidence']>=.7:
                    accepted=(candidate,p['variant']);break
            meta['geometry_repair_attempts']=attempts
            if not accepted:
                # A threshold search can be empty even for a real tiny roof.
                # Recheck the original measured support at enlarged resolution
                # and with temporal context; do not invent a replacement polygon.
                candidate=decode(r['clean'])
                if candidate.is_empty:candidate=g
                im=review_image(j,[e['label'] for e in j.epochs],g,candidate,context=3)
                answer=reviewer.ask(im,OBJECT_PROMPT+' Re-examine period '+r['epoch']+' specifically. The prior threshold search did not find a supported replacement. Assess only the visible portion inside the image, and use other periods only as context.','object',str(r['uid'])+'_native_recheck')
                attempts.append(dict(variant='native_context_recheck',answer=answer))
                if answer['candidate_class']=='nonbuilding' and answer['confidence']>=.8:
                    meta.update(geometry_repair_required=False,exclusion_reason='VISUAL_NATIVE_RECHECK_NONBUILDING',visual_recheck=answer)
                    j.db.execute('UPDATE objects SET retained=0,aligned=0,meta=? WHERE uid=?',(json.dumps(meta),r['uid']))
                    j.db.commit();count+=1;continue
                if answer.get('geometry_sufficient') is True and answer['confidence']>=.8:
                    accepted=(candidate,'native_context_recheck')
            if accepted:
                candidate,variant=accepted;meta.update(geometry_repair_required=False,geometry_repair_selected=variant,geometry_repair_area_m2=j.area(candidate))
                j.db.execute('UPDATE objects SET clean=?,geom=?,aligned=0,meta=? WHERE uid=?',(encode(candidate),encode(candidate),json.dumps(meta),r['uid']))
            else:j.db.execute('UPDATE objects SET meta=? WHERE uid=?',(json.dumps(meta),r['uid']))
            j.db.commit();count+=1;j.progress(stage,dict(objects=count,uid=r['uid'],repair_accepted=accepted is not None))
        j.reindex('objects','uid','object_index')
    elif stage=='object_review':
        from .visual_review_queue import configured_workers
        workers=configured_workers(reviewer);pending=[]
        j.db.execute('CREATE INDEX IF NOT EXISTS objects_review_queue ON objects(reviewed,uid)');j.db.commit()
        while True:
            if not pending:
                rows=list(j.db.execute('SELECT * FROM objects WHERE reviewed=0 ORDER BY uid LIMIT ?',(workers*4 if workers>1 else 1,)))
                if not rows:break
                geometries=[(decode(r['raw']),decode(r['clean'])) for r in rows]
                images=[review_image(j,[r['epoch']],g,clean) for r,(g,clean) in zip(rows,geometries)]
                answers=reviewer.ask_many([(im,OBJECT_PROMPT,'object',r['uid']) for r,im in zip(rows,images)])
                pending=list(zip(rows,geometries,answers))
            r,(g,clean),answer=pending.pop(0)
            if answer['confidence']<.7 or (api and not answer['building']):
                image=review_image(j,[e['label'] for e in j.epochs],g,clean,context=3)
                answer=reviewer.ask(image,OBJECT_PROMPT+' Judge specifically period '+r['epoch']+'. Other periods are supporting context, not proof of presence in this period.','object',str(r['uid'])+'_context')
            retained=bool(answer['building'])
            chosen=g if answer['geometry']=='raw' else clean
            if retained and chosen.is_empty:
                # A visible roof cannot have an empty accepted geometry. The
                # original measured candidate is retained and this is recorded.
                chosen=g;answer['geometry']='raw';answer['empty_clean_replaced_by_source_geometry']=True
            if not retained:chosen=GeometryCollection()
            meta=json.loads(r['meta']);meta['visual_review']=answer;meta['accepted_facade_removed_pixels']=max(0,g.area-chosen.area) if retained else 0
            # Image review can reject both candidate geometries. Such failures
            # stay explicit; the final audit cannot certify them by filling labels.
            meta['geometry_repair_required']=bool(retained and (answer.get('geometry_sufficient') is not True or answer.get('facade_remaining') is True or answer.get('roof_missing') is True))
            meta['exclusion_reason']=None if retained else 'VISUALLY_NOT_BUILDING'
            j.db.execute('UPDATE objects SET clean=?,geom=?,reviewed=1,retained=?,meta=? WHERE uid=?',(encode(chosen),encode(chosen),int(retained),json.dumps(meta),r['uid']));j.db.commit();count+=1
            if count%10==0:j.progress(stage,dict(reviewed_this_run=count,remaining=j.db.execute('SELECT count(*) FROM objects WHERE reviewed=0').fetchone()[0]))
        j.reindex('objects','uid','object_index')
    else:
        j.db.execute('CREATE TABLE IF NOT EXISTS recovery(target TEXT PRIMARY KEY,epoch TEXT,geom BLOB,reason TEXT,status TEXT DEFAULT \'PENDING\')')
        escalate=bool(j.cfg.get('escalate_low_confidence_events',False))
        while True:
            query='SELECT * FROM events WHERE reviewed=0'
            if escalate:query+=" AND coalesce(json_extract(meta,'$.review_escalated'),0)=0"
            r=j.db.execute(query+' ORDER BY eid LIMIT 1').fetchone()
            if r is None:break
            years=r['pair'].split('_');ids=json.loads(r['before_ids'])+json.loads(r['after_ids'])
            parents=[j.db.execute('SELECT * FROM objects WHERE uid=?',(uid,)).fetchone() for uid in ids]
            # Review in original image coordinates; do not overlay shifted
            # reference-frame geometry on an unshifted source image.
            g=unary_union([decode(p['raw']) for p in parents]);image=review_image(j,years,g)
            prompt=EVENT_PROMPT+' Compared periods: '+years[0]+' then '+years[1]+'.'
            answer=reviewer.ask(image,prompt,'event',r['eid'])
            if answer['confidence']<.7 or (api and answer['state']=='not_building'):
                answer=reviewer.ask(review_image(j,[e['label'] for e in j.epochs],g,context=3),prompt+' The third period is contextual only. Re-examine the larger surrounding region.','event',str(r['eid'])+'_context')
            meta=json.loads(r['meta']);meta['visual_review']=answer
            if escalate and answer['confidence']<.7:
                # A second weak answer is a proposal, not an accepted event.
                # Keep the original candidate state and an explicit unresolved
                # queue entry; normal retries must not repeat unchanged evidence.
                meta.update(review_escalated=True,escalation_reason='LOW_CONFIDENCE_AFTER_CONTEXT_RECHECK',proposed_visual_state=answer['state'])
                j.db.execute('UPDATE events SET meta=?,reviewed=0 WHERE eid=?',(json.dumps(meta),r['eid']));j.db.commit()
                continue
            if answer['state']=='not_building':
                # Retain an exclusion receipt, then rebuild BOTH intervals. No
                # orphan event or silently deleted observation is left behind.
                for p in parents:
                    pm=json.loads(p['meta']);pm['event_visual_exclusion']=answer
                    j.db.execute('UPDATE objects SET retained=0,meta=? WHERE uid=?',(json.dumps(pm),p['uid']))
                meta['excluded_by_visual']=True;state=r['state']
            else:state=answer['state']
            missing=[]
            if state=='stable':
                if not json.loads(r['before_ids']):missing.append(years[0])
                if not json.loads(r['after_ids']):missing.append(years[1])
            for year in missing:
                target=hashlib.sha256((year+g.wkb_hex).encode()).hexdigest()
                j.db.execute('INSERT OR IGNORE INTO recovery(target,epoch,geom,reason) VALUES(?,?,?,?)',(target,year,encode(g),json.dumps(answer)))
            meta['missing_epoch_recovery_required']=missing
            # A revised state uses the appropriate date's measured geometry.
            selected=[p for p in parents if p['epoch']==(years[0] if state=='demolition' else years[1])]
            geometry=unary_union([decode(p['geom']) for p in selected]) if selected else decode(r['geom'])
            # Keep evidence-backed interpretation; recovery must supply missing
            # geometry before delivery can pass the completeness audit.
            j.db.execute('UPDATE events SET state=?,geom=?,meta=?,reviewed=1 WHERE eid=?',(state,encode(geometry),json.dumps(meta),r['eid']));j.db.commit();count+=1
            if count%10==0:j.progress(stage,dict(reviewed_this_run=count,remaining=j.db.execute('SELECT count(*) FROM events WHERE reviewed=0').fetchone()[0]))
        j.reindex('events','eid','event_index')
        if escalate:
            pending=j.db.execute("SELECT count(*) FROM events WHERE reviewed=0 AND json_extract(meta,'$.review_escalated')=1").fetchone()[0]
            j.progress(stage,dict(complete=pending==0,reviewed_this_run=count,escalated=pending));return
    j.progress(stage,dict(complete=True,reviewed_this_run=count))
