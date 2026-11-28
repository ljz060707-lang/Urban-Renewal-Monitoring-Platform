"""Decompose verified SN7 endpoints by validation AOI, without selecting models."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_bandon_aoi_tradeoff_20261128_v1'


def main():
    folders={'control':'temporal_second_coverage_expanded_20261128_v1','full':'temporal_bandon_joint_20261128_v1','without_joint':'temporal_bandon_without_joint_20261128_v1'}
    audits={'control':('temporal_second_coverage_audit_20261128_v1','all_six_checkpoint_validation_replays_exact'),'full':('temporal_bandon_joint_audit_20261128_v1','all_three_sn7_second_replays_exact'),'without_joint':('temporal_bandon_without_joint_audit_20261128_v1','all_three_sn7_second_replays_exact')}
    metrics={};hashes={}
    for arm,folder in folders.items():
        audit,gate=audits[arm]
        assert json.loads((ROOT/'work'/audit/'RESULTS.json').read_text('utf8'))[gate]
        path=ROOT/'work'/folder/'RESULTS.json';raw=path.read_bytes();hashes[arm]=hashlib.sha256(raw).hexdigest()
        result=json.loads(raw);assert result['complete']
        metrics[arm]=result['final']['sn7']['metrics']
    rows=[];summary={}
    for task in ['new','dem','stable']:
        keys=sorted(k for k in metrics['control'] if k.startswith('aoi/') and k.endswith('/'+task))
        assert len(keys)==5
        for key in keys:
            values={arm:m[key] for arm,m in metrics.items()}
            assert len({(v['support'],v['pixels']) for v in values.values()})==1
            rows.append(dict(aoi=key.split('/')[1],task=task,metrics=values))
        summary[task]={}
        for arm,m in metrics.items():
            counts={name:sum(m[key][name] for key in keys) for name in ['tp','fp','fn','tn','support','pixels']}
            assert all(value==m['sn7/'+task][name] for name,value in counts.items())
            total_tp=counts['tp'];largest=max(m[key]['tp'] for key in keys)
            summary[task][arm]=dict(aoi_with_gt=sum(m[key]['support']>0 for key in keys),aoi_with_tp=sum(m[key]['tp']>0 for key in keys),largest_aoi_share_of_tp=largest/total_tp if total_tp else None)
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,summary=summary,source_sha256=hashes,all_regional_counts_reconcile=True,optimizer_updates=0,production_qualified=False,scope='Five existing internal validation AOIs; regional heterogeneity only, no independent test, no region-based tuning or physical building count.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8')
    print(json.dumps(summary))


if __name__=='__main__':main()
