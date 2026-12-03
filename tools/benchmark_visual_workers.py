"""Benchmark the actual single-image worker backend on sealed evidence."""
import argparse,hashlib,json,time,gc
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from benchmark_visual_review import decision,save


def main():
    p=argparse.ArgumentParser()
    for name in ('manifest','samples','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--validate-count',type=int,default=1000)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    from urban_monitor.submeter.visual_review import Reviewer
    from urban_monitor.submeter.visual_workers import SingleImageWorkers
    reviewer=Reviewer(SimpleNamespace(cfg=json.loads(Path(a.manifest).read_text())))
    torch=reviewer.torch;samples=json.loads(Path(a.samples).read_text())
    assert len(samples)>=a.validate_count>=1000
    for row in samples:
        assert row['model_sha']==reviewer.identity
        assert hashlib.sha256(Path(row['image']).read_bytes()).hexdigest()==row['image_sha']
    source_sha=hashlib.sha256(Path(__import__('urban_monitor.submeter.visual_workers',fromlist=['x']).__file__).read_bytes()).hexdigest()
    def arm(name,workers,rows):
        pool=SingleImageWorkers(reviewer,workers);pool.map([(Image.open(rows[0]['image']).convert('RGB'),rows[0]['prompt'])])
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();results=[]
        try:
            for i in range(0,len(rows),max(1,workers*4)):
                chunk=rows[i:i+max(1,workers*4)]
                raws=pool.map([(Image.open(r['image']).convert('RGB'),r['prompt']) for r in chunk])
                for row,raw in zip(chunk,raws):
                    answer=None;error=None
                    try:
                        if isinstance(raw,Exception):raise raw
                        answer=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);match=decision(answer,row['kind'])==decision(row['reference'],row['kind'])
                    except Exception as exc:match=False;error=repr(exc);raw=str(raw)
                    results.append(dict(index=len(results),kind=row['kind'],target=row['target'],image_sha=row['image_sha'],answer=answer,reference=row['reference'],decision_match=match,error=error,raw=raw))
                elapsed=time.perf_counter()-start
                save(out/'PROGRESS.json',dict(arm=name,workers=workers,completed=len(results),total=len(rows),seconds=elapsed,mismatches=sum(not x['decision_match'] for x in results)))
                save(out/(name+'_partial.json'),results)
                if name.startswith('validation') and any(not x['decision_match'] for x in results):break
        finally:pool.close();del pool;gc.collect()
        elapsed=time.perf_counter()-start
        result=dict(arm=name,workers=workers,count=len(results),seconds=elapsed,per_second=len(results)/elapsed,mismatches=sum(not x['decision_match'] for x in results),peak_allocated_bytes=torch.cuda.max_memory_allocated(),results=results)
        save(out/(name+'.json'),result);print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True);return result
    arms=[arm('workers_'+str(w),w,samples[:32]) for w in (1,2,4,8)]
    baseline=arms[0]
    viable=sorted([x for x in arms[1:] if x['mismatches']==0 and x['per_second']>baseline['per_second']*1.05],key=lambda x:-x['per_second'])
    validations=[];chosen=None
    if baseline['mismatches']==0:
        for candidate in viable:
            result=arm('validation_'+str(candidate['workers']),candidate['workers'],samples[:a.validate_count]);validations.append(result)
            if result['count']>=a.validate_count and result['mismatches']==0:chosen=result;break
    save(out/'RESULT.json',dict(approved=chosen is not None,workers=chosen['workers'] if chosen else None,model_sha=reviewer.identity,backend_sha256=source_sha,independent_accuracy_certified=False,validation_count=chosen['count'] if chosen else 0,arms=[{k:v for k,v in x.items() if k!='results'} for x in arms],validations=[{k:v for k,v in x.items() if k!='results'} for x in validations]))


if __name__=='__main__':main()
