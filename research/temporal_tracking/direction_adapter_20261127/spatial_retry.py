"""Retain small directional residuals; sealed v1 remains unchanged."""
from pathlib import Path
import hashlib,importlib.util,json,shutil,sys,traceback
import torch

spec=importlib.util.spec_from_file_location('sealed_direction_adapter',Path(__file__).with_name('train.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
WORK=a.ROOT/'work/temporal_direction_spatial_retry_20261127_v1'


def fuse_direction(base,residual):
    return base.float()+residual.float()


class PreciseResidualModel(a.Model):
    def forward(self,first,second):
        with torch.no_grad():out=self.student(first,second)
        delta=self.adapter(self.feature);self.feature=None
        out['new']=fuse_direction(out['new'],delta[:,0])
        out['dem']=fuse_direction(out['dem'],delta[:,1])
        out['delta']=delta
        return out


def main():
    if WORK.exists():raise FileExistsError('Choose a new retry version')
    WORK.mkdir()
    paths=[Path(__file__),Path(__file__).with_name('train.py')]
    paths+=list((a.ROOT/'research/temporal_tracking/protected_state_20261126').glob('*.py'))
    paths+=[a.ROOT/x for x in ['research/temporal_tracking/event_balance_20261126/train.py','research/temporal_tracking/continuation_20261126/train.py','research/temporal_tracking/continuation_20261126/recover.py','research/temporal_tracking/overnight_20261125/train.py','src/urban_monitor/change/models/siamese_unet.py','src/urban_monitor/change/models/temporal_scan.py']]
    hashes={}
    for path in paths:
        target=WORK/'source'/path.relative_to(a.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        hashes[str(path.relative_to(a.ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    a.b.SAVE(WORK/'RETRY_PROTOCOL.json',dict(source_hashes=hashes,numerical_change='FP32 addition of frozen directional logits and learned residual; all protected outputs unchanged',
        source_failure='spatial smoke quantized nonzero delta away in FP16',old_run_preserved=True,linear_v1_not_retrained=True,
        comparison_limit='v1 linear used FP16 fusion; not an otherwise identical numerical ablation',test_images_read=0,production_qualified=False))
    a.Model=PreciseResidualModel;a.WORK=WORK
    sys.argv=[sys.argv[0],'--kind','spatial']
    a.main()
    value=json.loads((WORK/'spatial/RESULTS.json').read_text(encoding='utf-8'))
    metrics=value['validation']
    keys=['s2looking/cd','second/new','second/dem','sn7/stable','sn7/new','sn7/dem']
    body='<meta charset="utf-8"><h1>空间方向适配器补训</h1><p>仅修复残差相加精度；保留旧失败日志和原权重。内部验证用于内选，未验证城市泛化。</p>'
    body+='<p>入选轮次：'+str(value['selected_epoch'])+'；完整验证：'+str(value['validation_complete'])+'。轮次0表示未超过原候选。</p>'
    body+='<table border="1"><tr><th>指标</th><th>F1</th></tr>'+''.join('<tr><td>'+k+'</td><td>%.4f</td></tr>'%metrics.get(k,{}).get('f1',float('nan')) for k in keys)+'</table>'
    (WORK/'report/训练报告.html').write_text(body,encoding='utf-8')
    a.e.status('complete' if value['validation_complete'] else 'partial_validation',report=str(WORK/'report/训练报告.html'))


if __name__=='__main__':
    try:main()
    except Exception:
        if WORK.exists():a.b.SAVE(WORK/'RETRY_FAILURE.json',dict(traceback=traceback.format_exc()))
        raise
