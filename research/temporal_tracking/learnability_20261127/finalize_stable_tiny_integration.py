"""Append final integration evidence without overwriting the weight archive."""
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import yaml
import package_stable_tiny_update as archive

ROOT,DOC=archive.ROOT,archive.DOC


def main():
    package=archive.read(DOC/'PACKAGE.json');assert package['complete']
    backend=archive.read(DOC/'BACKEND_REPLAY.json');assert backend['complete'] and backend['all_confusion_counts_exact']
    source=ROOT/'src/urban_monitor/change/models/presence_adapter.py'
    config=ROOT/'configs/temporal/sn7_presence_detail_20261129.json'
    assert archive.digest(source)==backend['backend_source_sha256']
    assert archive.digest(config)==backend['config_sha256']
    rules=ROOT/'src/urban_monitor/temporal/state_engine.py'
    assert archive.digest(rules)==archive.read(DOC/'RULE_REPLAY.json')['current_source_sha256']
    assert archive.digest(archive.FORMAL)==archive.FORMAL_SHA
    old=archive.read(ROOT/'work/temporal_stable_tiny_bottlenecks_20261128_v1/PROTOCOL.json')['cache_sha256']
    assert all(archive.digest(Path(p))==sha for p,sha in old.items())
    registry=yaml.safe_load((ROOT/'configs/registry/models.yaml').read_text(encoding='utf-8'))
    rows=registry['models'] if isinstance(registry,dict) else registry
    candidate=[r for r in rows if r['model_id']=='sn7_native_presence_detail_20261129'];assert len(candidate)==1
    candidate=candidate[0]
    assert candidate['status']=='validation_candidate' and candidate['inference_ready'] and not candidate['production_default']
    assert candidate['task']==['building_presence'] and candidate['checkpoint_sha256']==backend['checkpoint_sha256']
    xml=ROOT/'work/stable_tiny_final_regression.xml';root=ET.parse(xml).getroot();suites=list(root.iter('testsuite'))
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    assert counts['tests']==47 and counts['failures']==counts['errors']==counts['skipped']==0
    tests=dict(complete=True,counts=counts,xml_sha256=archive.digest(xml),
        state_evidence_tests=16,native_backend_contract_tests=7,bn_retry_tests=2,
        scope='Final temporal, registry, backend, finite retry, SECOND, and geometry code regression; not accuracy')
    archive.save(DOC/'TESTS_FINAL.json',tests)
    integration=dict(complete=True,state_rules_integrated=True,presence_backend_integrated=True,
        registry_model_id=candidate['model_id'],production_default=False,production_weights_replaced=False,
        tiny_demolition_issue_resolved=False,accuracy_scope='SN7 development per-date presence only; no sub-metre or independent city/event qualification',
        tests=counts,validation_windows=backend['validation_windows'],all_backend_confusion_counts_exact=True,
        original_caches_reverified=len(old),retained_parent_sha256=archive.FORMAL_SHA,
        source_sha256={str(p.relative_to(ROOT)):archive.digest(p) for p in [source,rules,config,ROOT/'configs/temporal/default_rules.yaml',ROOT/'configs/registry/models.yaml']},
        weight_archive_receipt_sha256=archive.digest(DOC/'PACKAGE.json'),
        archive_phase='Append integration_v1; preserve earlier 40-test core/weight archive unchanged')
    archive.save(DOC/'INTEGRATION.json',integration)
    subprocess.run([sys.executable,str(Path(__file__).with_name('render_stable_tiny_report.py'))],cwd=ROOT,check=True)
    target=Path(package['asset_root'])/'integration_v1';files=[]
    for p in DOC.iterdir():
        if p.is_file():files.append(archive.copy(p,target/'evidence'/p.name))
    files.append(archive.copy(ROOT/'docs/STABLE_TINY_UPDATE_20261129.md',target/'STABLE_TINY_UPDATE_20261129.md'))
    for path in [source,rules,config,ROOT/'configs/temporal/default_rules.yaml',ROOT/'configs/registry/models.yaml',Path(__file__)]:
        files.append(archive.copy(path,target/'source_snapshot'/path.relative_to(ROOT)))
    delivery=dict(complete=True,asset_root=str(target),files=files,training_complete=True,
        backend_complete=True,regression_complete=True,production_weights_replaced=False,
        issue_boundary='State-confirmation bugs repaired; single-date research candidate callable; tiny-demolition accuracy unresolved',
        pending_publication='Git commit/push receipt is recorded separately')
    archive.save(DOC/'DELIVERY.json',delivery);archive.save(target/'DELIVERY.json',delivery)
    print('Final integration archived: 47 tests, full896 backend replay, retained defaults verified')


if __name__=='__main__':main()
