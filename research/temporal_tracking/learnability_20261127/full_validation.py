"""Matched full development validation for parent and SECOND diversity decoder."""
from pathlib import Path
import datetime, importlib.util, json, time, traceback
import torch

spec=importlib.util.spec_from_file_location('learnability',Path(__file__).with_name('run.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=m.ROOT/'work/temporal_second_diversity_fullval_20261128_v1'
SOURCE=m.ROOT/'work/temporal_second_diversity_20261128_v1/second/decoder/last.pth'
STOP=datetime.datetime(2026,11,28,8,45,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()


class Combined(m.DirectionModel):
    variant='factorized'
    def forward(self,first,second):
        out=self.student(first,second)
        out.update(super().forward(first,second))
        return out


class ProgressLoader:
    def __init__(self,loader,name):self.loader=loader;self.name=name;self.completed=False;self.batches=0
    def __iter__(self):
        for batch in self.loader:
            if time.time()>=STOP:return
            self.batches+=1
            if self.batches%64==0:
                m.status(OUT,'full_validation',model=self.name,batches=self.batches,total_batches=len(self.loader))
                print(self.name,self.batches,len(self.loader),flush=True)
            yield batch
        self.completed=True


def main():
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False
        m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        val=m.b.old.expand_validation([r for r in rows if r['split']=='validation'])
        m.save(OUT/'PROTOCOL.json',dict(parent_sha256=m.a.PARENT_SHA,candidate_sha256=m.b.digest(SOURCE),
            manifest_sha256=m.b.MANIFEST_SHA,validation_windows=len(val),threshold=.5,
            candidate='SECOND256-window decoder after500updates; full outputs composed with unchanged parent',
            test_images_read=0,evaluation_images_read=0,promotion_allowed=False,deadline_unix=STOP))
        for name in ('parent','candidate'):
            m.status(OUT,'initializing_full_validation',model=name)
            model=m.load_parent()
            if name=='candidate':
                model=Combined(model,'decoder').cuda()
                payload=torch.load(SOURCE,map_location='cpu',weights_only=False)
                model.head.load_state_dict(payload['head']);model.decoder.load_state_dict(payload['decoder']);del payload
            loader=ProgressLoader(torch.utils.data.DataLoader(m.b.Pairs(val),batch_size=2,num_workers=0),name)
            metrics=m.b.old.evaluate(model,loader,torch.device('cuda'),temporal=True)
            m.save(OUT/(name+'.json'),dict(metrics=metrics,complete=loader.completed,batches=loader.batches))
            del model;m.e.recovery.release()
            if not loader.completed:
                m.status(OUT,'incomplete_deadline',model=name);return
        parent=json.loads((OUT/'parent.json').read_text('utf8'))['metrics']
        candidate=json.loads((OUT/'candidate.json').read_text('utf8'))['metrics']
        changes={k:dict(parent=parent[k],candidate=v) for k,v in candidate.items() if isinstance(v,dict)}
        m.save(OUT/'COMPARISON.json',dict(metrics=changes,selection=m.e.choose(candidate,parent),
            promotion_allowed=False,note='selection against matched current parent; historical production gates remain separate'))
        m.status(OUT,'complete',full_development_validation=True,production_qualified=False)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
