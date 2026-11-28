"""Package audited candidate weights and register them without promotion."""
import json
from pathlib import Path
import shutil
import sys
import yaml

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from urban_monitor.change.models.scannet_adapter import sha256

OUT=ROOT/'work/temporal_scannet_consistency_duration_20261128_v1'
ASSETS=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/时序检测/SCanNet_SECOND_20261128')


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def preserve_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha256(source)==sha256(target), str(target)
    else:shutil.copy2(source,target)
    assert sha256(source)==sha256(target)


def main():
    result=read(OUT/'RESULTS.json');audit=read(OUT/'INTEGRATION_AUDIT.json')
    assert result['complete'] and result['matched_cumulative_contrast'] and audit['complete']
    assert audit['adapter_sha256']==sha256(ROOT/'src/urban_monitor/change/models/scannet_adapter.py')
    parent=ROOT/'work/temporal_protected_state_20261126_v1/staged_anchored/best.pth'
    assert sha256(parent)=='54bbcfba7504959d2c7d5656f67299b1fb926f43d49f151011c5f2868079b5b8'
    review=ROOT/'work/temporal_external_baseline_review_20261128_v1'
    preserve_copy(review/'SOURCE_RECEIPT.json',ASSETS/'SOURCE_RECEIPT.json')
    for row in read(review/'SOURCE_RECEIPT.json'):
        if row['repository']=='DingLei14/SCanNet':
            src=review/'sources/SCanNet'/row['path']
            assert sha256(src)==row['sha256']
            preserve_copy(src,ASSETS/'sources/SCanNet'/row['path'])
    evidence=ROOT/'docs/validation/temporal_closeout_20261128';evidence.mkdir(parents=True,exist_ok=True)
    for name in ('RESULTS.json','INTEGRATION_AUDIT.json','SELECTION_REVIEW.json'):
        preserve_copy(OUT/name,evidence/name)
        preserve_copy(OUT/name,ASSETS/name)
    for arm in ('control','consistent'):
        for name in ('RESULTS.json','PROTOCOL.json','CHECK.json'):
            preserve_copy(OUT/arm/name,ASSETS/arm/name)
        src=OUT/arm/'last.pth';digest=result['arms'][arm]['checkpoint_sha256']
        assert sha256(src)==digest
        preserve_copy(src,ASSETS/arm/'last.pth')
        config=dict(architecture='scannet_second_256',status='research_candidate',
            source_root=str(ASSETS/'sources/SCanNet'),source_receipt=str(ASSETS/'SOURCE_RECEIPT.json'),
            checkpoint=str(ASSETS/arm/'last.pth'),checkpoint_sha256=digest,
            dependency_path=str(review/'dependencies'),
            production_default=False,validation_scope='SECOND internal development; not independent test')
        path=ROOT/f'configs/temporal/scannet_{arm}_20261128.json';path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    registry=ROOT/'configs/registry/models.yaml'
    data=yaml.safe_load(registry.read_text(encoding='utf-8'))
    existing={r['model_id'] for r in data['models']}
    for arm in ('control','consistent'):
        model_id=f'scannet_second_{arm}_20261128'
        if model_id in existing:continue
        row=dict(model_id=model_id,display_name=f'SCanNet SECOND {arm} 10000',
            task=['any_change','new_building','demolition'],architecture='scannet_second_256',
            training_datasets=['second'],validation_datasets=['second_internal_development'],
            test_status='not_evaluated',run_id=f'temporal_scannet_consistency_duration_20261128_v1/{arm}',
            checkpoint=str(ASSETS/arm/'last.pth'),checkpoint_sha256=result['arms'][arm]['checkpoint_sha256'],
            config=f'configs/temporal/scannet_{arm}_20261128.json',
            metrics_file='docs/validation/temporal_closeout_20261128/RESULTS.json',
            status='validation_candidate',inference_ready=True,production_default=False,
            inference_entrypoint='python -m urban_monitor.change.scannet_inference',
            known_limitations=['Repeated internal validation; no independent test','No stable-building or identity head',
                'Neither arm exceeds inherited SECOND reference for both event tasks; no promotion'],
            supersedes=None,superseded_by=None)
        block=yaml.safe_dump([row],allow_unicode=True,sort_keys=False)
        with registry.open('a',encoding='utf-8') as f:f.write('\n'+''.join('  '+line+'\n' for line in block.splitlines()))
    receipt=dict(complete=True,asset_root=str(ASSETS),production_weights_replaced=False,
        retained_parent_sha256=sha256(parent),candidate_configs=[f'configs/temporal/scannet_{a}_20261128.json' for a in ('control','consistent')],
        independent_test=False,source_receipt_sha256=sha256(ASSETS/'SOURCE_RECEIPT.json'))
    (evidence/'PACKAGE.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
