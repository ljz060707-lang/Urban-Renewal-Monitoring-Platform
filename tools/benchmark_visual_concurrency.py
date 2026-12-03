"""Read-only sealed-review replay with shared weights and isolated requests.

Each worker owns its model wrapper, processor and CUDA stream. Only immutable
parameter/buffer tensors are shared. This is an experiment, not a production
backend. Agreement with historical reviews is not accuracy against ground truth.
"""
import argparse,copy,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from benchmark_visual_review import save,decision


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--samples',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--validate-count',type=int,default=0,help='Opt-in extended replay; 1000 required for the equivalence gate')
    a=parser.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    samples=json.loads(Path(a.samples).read_text())
    from urban_monitor.submeter.visual_review import Reviewer
    reviewer=Reviewer(SimpleNamespace(cfg=json.loads(Path(a.manifest).read_text())))
    torch=reviewer.torch
    assert all(x['model_sha']==reviewer.identity for x in samples)
    # Qwen's rope_deltas is mutable request state: never share the model wrapper.
    model=reviewer.model;model.rope_deltas=None
    shared={id(t):t for t in list(model.parameters())+list(model.buffers())}
    other=copy.deepcopy(model,shared)
    assert other is not model
    assert all(x.data_ptr()==y.data_ptr() for x,y in zip(model.parameters(),other.parameters()))
    processors=[reviewer.processor,copy.deepcopy(reviewer.processor)]
    models=[model,other];streams=[torch.cuda.Stream(),torch.cuda.Stream()]
    torch.cuda.synchronize()
    def infer(worker,row):
        import hashlib
        if hashlib.sha256(Path(row['image']).read_bytes()).hexdigest()!=row['image_sha']:raise ValueError('Image mismatch')
        processor=processors[worker]
        image=Image.open(row['image']).convert('RGB')
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['prompt']+' Return only one JSON object, no markdown.'}]}]
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        with torch.cuda.stream(streams[worker]),torch.inference_mode():
            inputs=processor(text=[text],images=[image],return_tensors='pt').to('cuda')
            ids=models[worker].generate(**inputs,max_new_tokens=512,do_sample=False)
            streams[worker].synchronize()
            raw=processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        answer=None;error=None
        try:
            answer=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
            match=decision(answer,row['kind'])==decision(row['reference'],row['kind'])
        except (ValueError,KeyError,TypeError) as exc:match=False;error=str(exc)
        return dict(kind=row['kind'],target=row['target'],image_sha=row['image_sha'],answer=answer,reference=row['reference'],decision_match=match,error=error,raw=raw)
    def arm(name,workers,rows):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();results=[]
        def run_worker(worker):
            completed=[]
            for index in range(worker,len(rows),workers):
                completed.append((index,infer(worker,rows[index])))
                save(out/(name+f'_worker_{worker}_progress.json'),dict(completed=len(completed),total=len(range(worker,len(rows),workers)),mismatches=sum(not r['decision_match'] for _,r in completed),seconds=time.perf_counter()-start))
                if len(completed)%16==0:save(out/(name+f'_worker_{worker}_partial.json'),completed)
            return completed
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending=[pool.submit(run_worker,w) for w in range(workers)]
            for future in pending:results.extend(future.result())
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        results=[dict(index=i,**r) for i,r in sorted(results)]
        result=dict(arm=name,workers=workers,count=len(rows),seconds=elapsed,per_second=len(rows)/elapsed,mismatches=sum(not r['decision_match'] for r in results),peak_allocated_bytes=torch.cuda.max_memory_allocated(),results=results)
        save(out/(name+'.json'),result);print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)
        return result
    infer(0,samples[0]);infer(1,samples[0])
    baseline=arm('single',1,samples[:32])
    concurrent=arm('concurrent_2',2,samples[:32])
    speedup=concurrent['per_second']/baseline['per_second']
    validation=None
    if a.validate_count and baseline['mismatches']==0 and concurrent['mismatches']==0 and speedup>1.1:
        validation=arm('validation_'+str(a.validate_count),2,samples[:a.validate_count])
    approved=bool(validation and validation['count']>=1000 and validation['mismatches']==0)
    save(out/'RESULT.json',dict(approved=approved,independent_accuracy_certified=False,model_sha=reviewer.identity,speedup=speedup,baseline={k:v for k,v in baseline.items() if k!='results'},concurrent={k:v for k,v in concurrent.items() if k!='results'},validation={k:v for k,v in validation.items() if k!='results'} if validation else None))


if __name__=='__main__':main()
