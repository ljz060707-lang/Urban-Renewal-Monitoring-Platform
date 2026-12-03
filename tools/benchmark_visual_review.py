"""Read-only replay of sealed image reviews with independent batch requests.

Never writes production decisions. Same JPEG bytes, prompts, weights and image
limits are used for every arm; historical answers are an equivalence reference,
not ground truth. Each candidate arm must still pass the decision-path gate.
"""
import argparse,hashlib,json,random,sqlite3,time,gc
from pathlib import Path
from types import SimpleNamespace
from PIL import Image


def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)


def decision(answer,kind):
    confidence=float(answer['confidence'])
    if not 0<=confidence<=1:raise ValueError('Invalid confidence')
    if kind=='object':
        label=answer['candidate_class'];coverage=answer['roof_coverage']
        if label not in ['roof_only','facade_only','roof_and_facade','nonbuilding','indeterminate']:raise ValueError('Invalid category')
        if coverage not in ['complete','incomplete','indeterminate']:raise ValueError('Invalid coverage')
        return [label,coverage,confidence>=.7,confidence>=.8]
    if answer['state'] not in ['stable','addition','demolition','not_building']:raise ValueError('Invalid state')
    return [answer['state'],confidence>=.7]


def collect(sources,out,count):
    rows=[];seen=set()
    for source in sources:
        source=Path(source)
        paths={}
        for p in (source/'visual_evidence').glob('*/*.json'):
            if not p.with_suffix('.jpg').is_file():continue
            r=json.loads(p.read_text());paths[(r['image_sha'],r['prompt'])]=p.with_suffix('.jpg')
        db=sqlite3.connect('file:'+str(source/'governance.sqlite')+'?mode=ro',uri=True)
        for kind,target,response in db.execute('SELECT kind,target,response FROM reviews ORDER BY id'):
            rec=json.loads(response);identity=(kind,rec['image_sha'],rec['prompt'])
            if identity in seen or (rec['image_sha'],rec['prompt']) not in paths:continue
            try:expected=decision(rec['answer'],kind)
            except (KeyError,ValueError):continue
            seen.add(identity);category='|'.join(map(str,expected))
            row=dict(kind=kind,target=target,source=str(source),prompt=rec['prompt'],reference=rec['answer'],model_sha=rec['model_sha'],image_sha=rec['image_sha'],image=str(paths[(rec['image_sha'],rec['prompt'])]),stratum=category)
            rows.append(row)
        db.close()
    # Round-robin strata gives rare facade/nonbuilding/uncertain and event
    # decisions precedence. Fixed seed; no selection on speed-test outputs.
    rng=random.Random(20261203);groups={}
    for row in rows:groups.setdefault(row['kind']+'|'+row['stratum'],[]).append(row)
    for group in groups.values():rng.shuffle(group)
    selected=[]
    while len(selected)<count and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected)<count:selected.append(groups[key].pop())
    folder=out/'images';folder.mkdir(parents=True,exist_ok=True)
    for row in selected:
        data=Path(row['image']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['image_sha']:raise ValueError('Review evidence changed')
        p=folder/(row['image_sha']+'.jpg');p.write_bytes(data);row['image']=str(p)
    save(out/'SAMPLES.json',selected);return selected


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--source',action='append',required=True);p.add_argument('--output',required=True);p.add_argument('--count',type=int,default=1000);p.add_argument('--validate-count',type=int,default=0);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);samples=collect(a.source,out,a.count)
    if len(samples)<32:raise ValueError('Insufficient sealed reviews')
    from urban_monitor.submeter.visual_review import Reviewer
    cfg=json.loads(Path(a.manifest).read_text());reviewer=Reviewer(SimpleNamespace(cfg=cfg));torch=reviewer.torch
    assert all(x['model_sha']==reviewer.identity for x in samples)
    reviewer.processor.tokenizer.padding_side='left'
    suffix=' Return only one JSON object, no markdown.'
    def infer(chunk):
        images=[Image.open(x['image']).convert('RGB') for x in chunk]
        texts=[reviewer.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':x['prompt']+suffix}]}],tokenize=False,add_generation_prompt=True) for x in chunk]
        inputs=reviewer.processor(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():ids=reviewer.model.generate(**inputs,max_new_tokens=512,do_sample=False)
        raw=reviewer.processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        return raw
    def arm(name,bs,rows):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();results=[]
        try:
            for i in range(0,len(rows),bs):
                chunk=rows[i:i+bs];raws=infer(chunk)
                for row,raw in zip(chunk,raws):
                    answer=None;error=None
                    try:answer=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);matched=decision(answer,row['kind'])==decision(row['reference'],row['kind'])
                    except (ValueError,KeyError,TypeError) as exc:matched=False;error=str(exc)
                    results.append(dict(index=i+len(results)%bs,kind=row['kind'],target=row['target'],image_sha=row['image_sha'],answer=answer,reference=row['reference'],decision_match=matched,error=error,raw=raw))
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                save(out/'PROGRESS.json',dict(arm=name,batch=bs,completed=len(results),total=len(rows),seconds=elapsed,per_second=len(results)/elapsed,mismatches=sum(not x['decision_match'] for x in results)))
        except torch.OutOfMemoryError:
            gc.collect();torch.cuda.empty_cache();result=dict(arm=name,batch=bs,oom=True,completed=len(results));save(out/(name+'.json'),result);return result
        elapsed=time.perf_counter()-start
        result=dict(arm=name,batch=bs,oom=False,count=len(results),seconds=elapsed,per_second=len(results)/elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),mismatches=sum(not x['decision_match'] for x in results),results=results)
        save(out/(name+'.json'),result);print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True);return result
    infer(samples[:1])
    arms=[arm('batch_'+str(bs),bs,samples[:32]) for bs in [1,2,4,8]]
    # Reject on the small replay before spending time on an extended run.
    viable=[x for x in arms if not x['oom'] and x['batch']>1 and x['mismatches']==0]
    if viable and a.validate_count:
        best=max(viable,key=lambda x:x['per_second']);validation=arm('validation_'+str(a.validate_count),best['batch'],samples[:a.validate_count])
    else:validation=dict(oom=True)
    baseline=arms[0]
    approved=not validation.get('oom') and validation['count']>=1000 and validation['mismatches']==0 and baseline['mismatches']==0
    save(out/'RESULT.json',dict(approved_for_batch_equivalence=approved,independent_accuracy_certified=False,model_sha=reviewer.identity,samples=len(samples),arms=[{k:v for k,v in x.items() if k!='results'} for x in arms],validation={k:v for k,v in validation.items() if k!='results'}))


if __name__=='__main__':main()
