"""Replay joint-training endpoints on both full internal validation sets."""
import json
import shutil
import traceback
from pathlib import Path
import torch
import train_second_joint_feature_route as run

m,t,base=run.m,run.t,run.base
SOURCE=m.ROOT/'work/temporal_second_joint_20261128_v4'
OUT=m.ROOT/'work/temporal_second_joint_audit_20261128_v4'


@torch.no_grad()
def main():
    assert json.loads((SOURCE/'RESULTS.json').read_text('utf8'))['complete']
    OUT.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        for path,digest in json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8')).items():
            assert m.b.digest(m.ROOT/path)==digest and m.b.digest(SOURCE/'source'/path)==digest
        protocol=json.loads((SOURCE/'PROTOCOL.json').read_text('utf8'))
        source=base.SOURCE/'frozen/last.pth';assert m.b.digest(source)==protocol['source_sha256']
        previous=m.ROOT/'work/temporal_second_joint_20261128_v2'
        for name in ['EXPOSURES.json','SECOND_WINDOWS.json','INITIAL_REPLAY.json']:
            assert json.loads((SOURCE/name).read_text('utf8'))==json.loads((previous/name).read_text('utf8'))
        assert protocol['source_sha256']==json.loads((previous/'PROTOCOL.json').read_text('utf8'))['source_sha256']
        assert protocol['second_ce_weights']==[1,1,1]
        assert protocol['second_gradient_route']=='FPN only; SN7 head and FPN gradients retained'
        for repeat in [0,1]:
            route=json.loads((m.ROOT/f'work/temporal_second_joint_smoke_20261128_v4/ROUTE_CHECK_{repeat}.json').read_text('utf8'))
            assert route['passed'] and route['second_forward_unchanged'] and route['second_head_gradient_absent']
            assert route['second_fpn_gradient_l1']>0 and route['sn7_fpn_gradient_l1']>0 and route['sn7_head_gradient_l1']>0
        original=torch.load(source,map_location='cpu',weights_only=False)
        checks={}
        for step in [2250,2500]:
            p=SOURCE/f'step_{step}.pth';ck=torch.load(p,map_location='cpu',weights_only=False)
            assert ck['updates']==step and ck['parent_sha256']==m.a.PARENT_SHA
            assert all(float(v['step'])==step for v in ck['optimizer']['state'].values())
            for k,v in original['layer4'].items():torch.testing.assert_close(v,ck['layer4'][k],rtol=0,atol=0)
            checks[str(step)]=m.b.digest(p)
        assert checks['2500']==m.b.digest(SOURCE/'last.pth');del ck,original
        exposure=json.loads((SOURCE/'EXPOSURES.json').read_text('utf8'))
        assert exposure['sn7']==base.c.order_for(2500,1024)[4000:5000]
        assert exposure['second']==base.c.order_for(500,256)
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        byid={r['id']:r for r in rows if r['dataset']=='second'}
        receipts=json.loads((SOURCE/'SECOND_WINDOWS.json').read_text('utf8'))
        for r in receipts:assert byid[r['id']]['split']=='train' and m.b.digest(r['cache'])==r['cache_sha256']
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        model,opt,scaler=base.restore();del opt,scaler
        history=json.loads((SOURCE/'history.json').read_text('utf8'));assert [r['step'] for r in history]==[2250,2500]
        control_history=json.loads((run.CONTROL/'history.json').read_text('utf8'))
        results=json.loads((SOURCE/'RESULTS.json').read_text('utf8'))
        assert results['final']==history[-1]
        for item in history:
            ck=torch.load(SOURCE/f"step_{item['step']}.pth",map_location='cpu',weights_only=False)
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
            del ck
            sn7=t.evaluate(model,loaders['sn7'],OUT,str(item['step']),temporal=True)
            second=run.second_eval(model,loaders['second'],OUT,str(item['step']))
            assert sn7==item['sn7'] and second==item['second']
            control=next(r for r in control_history if r['step']==item['step'])['validation']['metrics']
            for key,value in sn7['metrics'].items():assert value['support']==control[key]['support'] and value['pixels']==control[key]['pixels']
            baseline=json.loads((m.ROOT/'work/temporal_second_full_baseline_20261128_v1/RESULTS.json').read_text('utf8'))['metrics']
            for key,value in second.items():assert value['support']==baseline['parent/'+key]['support'] and value['pixels']==baseline['parent/'+key]['pixels']
        assert m.b.digest(source)==protocol['source_sha256'] and m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(OUT/'RESULTS.json',dict(complete=True,full_validation_replay_exact=True,checkpoint_sha256=checks,optimizer_steps_verified=True,
            layer4_unchanged=True,source_and_parent_unchanged=True,sample_order_replayed=True,matched_v2_initialization_and_exposures=True,matched_supports=True,production_qualified=False,
            scope='Both saved joint checkpoints replayed exactly on full existing internal SN7 and SECOND validation. No independent holdout evidence.'))
        report=[]
        initial=json.loads((SOURCE/'INITIAL_REPLAY.json').read_text('utf8'))
        for label,sn7,second in [('Source2000',initial['sn7'],initial['second']),
                                 ('SN7-only2500',results['control_sn7'],results['control_second'])]+[(f"Joint{r['step']}",r['sn7'],r['second']) for r in history]:
            metrics=sn7['metrics']
            report.append(dict(arm=label,second_new=second['new']['f1'],second_dem=second['dem']['f1'],
                sn7_new=metrics['sn7/new']['f1'],sn7_dem=metrics['sn7/dem']['f1'],sn7_stable=metrics['sn7/stable']['f1'],
                stable_missing=metrics['sn7/temporal_stable_missing']['false_positive_rate'],
                presence_flicker=metrics['sn7/temporal_presence_flicker']['false_positive_rate']))
        old=json.loads((previous/'RESULTS.json').read_text('utf8'))
        v=old['final']['sn7']['metrics'];w=old['final']['second']
        report.append(dict(arm='UnroutedJoint2500',second_new=w['new']['f1'],second_dem=w['dem']['f1'],sn7_new=v['sn7/new']['f1'],sn7_dem=v['sn7/dem']['f1'],sn7_stable=v['sn7/stable']['f1'],stable_missing=v['sn7/temporal_stable_missing']['false_positive_rate'],presence_flicker=v['sn7/temporal_presence_flicker']['false_positive_rate']))
        m.save(OUT/'COMPARISON.json',report)
        columns=list(report[0]);header=''.join('<th>'+k+'</th>' for k in columns)
        body=''.join('<tr>'+''.join('<td>'+(v if isinstance(v,str) else f'{v*100:.3f}%')+'</td>' for v in row.values())+'</tr>' for row in report)
        (OUT/'comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>联合训练验证对照</title><style>body{font:16px system-ui;margin:40px}table{border-collapse:collapse}td,th{padding:12px;border:1px solid #ccc}th{background:#eee}</style><h1>SN7＋SECOND 联合训练验证对照</h1><p>完整内部验证；两份联合训练 checkpoint 已重新加载并精确复现指标。F1 越高越好，missing / flicker 越低越好。</p><table><tr>'+header+'</tr>'+body+'</table><p>本轮增加 SECOND 监督和计算量；其余 SN7 更新顺序及源优化器状态一致。开发验证已经重复使用，不代表独立泛化证明。没有替换生产权重。</p>','utf8')
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
