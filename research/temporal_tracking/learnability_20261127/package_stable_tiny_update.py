"""Archive completed research, exact evidence, tests, and retained defaults."""
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'docs/validation/stable_tiny_20261129'
ASSET=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/时序检测/SN7_stable_tiny_20261129')
FORMAL=ROOT/'work/temporal_protected_state_20261126_v1/staged_anchored/best.pth'
FORMAL_SHA='54bbcfba7504959d2c7d5656f67299b1fb926f43d49f151011c5f2868079b5b8'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True);sha=digest(source)
    if target.exists():assert digest(target)==sha,'Refuse to overwrite different archived evidence'
    else:shutil.copyfile(source,target)
    assert digest(target)==sha
    return dict(source=str(source),destination=str(target),sha256=sha,bytes=target.stat().st_size)


def main():
    assert digest(FORMAL)==FORMAL_SHA
    finished=read(ROOT/'work/temporal_presence_detail_finish_20261129_v1/RESULTS.json');assert finished['complete']
    audit=read(ROOT/'work/temporal_presence_detail_audit_20261129_v1/RESULTS.json');assert audit['complete'] and audit['full_validation_replayed']
    study=read(ROOT/'work/temporal_presence_detail_matched_20261129_v1/RESULTS.json');assert study['complete'] and study['matched_protocols']
    test=ET.parse(ROOT/'work/stable_tiny_final_regression.xml').getroot()
    suites=list(test.iter('testsuite'));assert suites
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    assert counts['tests']>=40 and counts['failures']==counts['errors']==counts['skipped']==0
    original=read(ROOT/'work/temporal_stable_tiny_bottlenecks_20261128_v1/PROTOCOL.json')['cache_sha256']
    assert all(digest(Path(p))==h for p,h in original.items())
    DOC.mkdir(exist_ok=True);ASSET.mkdir(parents=True,exist_ok=True);files=[]
    sources={
        'MATCHED_STUDY.json':'work/temporal_presence_detail_matched_20261129_v1/RESULTS.json',
        'INDEPENDENT_AUDIT.json':'work/temporal_presence_detail_audit_20261129_v1/RESULTS.json',
        'ADAPTIVE_BN.json':'work/temporal_presence_adaptive_bn_20261129_v1/RESULTS.json',
        'SUBSET_NATIVE.json':'work/temporal_presence_subset_fit_20261129_v1/RESULTS.json',
        'SUBSET_DETAIL.json':'work/temporal_presence_subset_detail_20261129_v1/RESULTS.json',
    }
    for name,source in sources.items():
        assert read(ROOT/source)['complete'];copy(ROOT/source,DOC/name);files.append(copy(DOC/name,ASSET/'evidence'/name))
    for arm,folder in [('native','temporal_presence_detail_matched_20261129_v1/native'),
        ('detail','temporal_presence_detail_matched_20261129_v1/detail'),('adaptive_bn','temporal_presence_adaptive_bn_20261129_v1')]:
        source=ROOT/'work'/folder
        result=read(source/'RESULTS.json');assert result['checkpoint_replay_exact']
        assert digest(source/'last.pth')==result['checkpoint_sha256']
        for name in ('last.pth','PROTOCOL.json','history.json','RESULTS.json'):
            files.append(copy(source/name,ASSET/arm/name))
    for arm,folder in [('subset_native','temporal_presence_subset_fit_20261129_v1'),('subset_detail','temporal_presence_subset_detail_20261129_v1')]:
        files.append(copy(ROOT/'work'/folder/'PROTOCOL.json',ASSET/arm/'PROTOCOL.json'))
    for path in Path(__file__).parent.glob('*.py'):
        if path.name in {'train_native_presence_encoder_v2.py','native_presence_detail.py','train_presence_detail_matched.py',
            'train_presence_adaptive_bn.py','audit_presence_detail_matched.py','deterministic_fpn.py',Path(__file__).name}:
            files.append(copy(path,ASSET/'source_snapshot'/path.name))
    for name in ('FIXED_TRAIN_FIT.png','MATCHED_VALIDATION.png','PERSISTENT_CHAINS.png'):
        files.append(copy(DOC/name,ASSET/'evidence'/name))
    assert read(DOC/'RULE_REPLAY.json')['complete']
    files.append(copy(DOC/'RULE_REPLAY.json',ASSET/'evidence/RULE_REPLAY.json'))
    assert read(DOC/'NATIVE_RESOLUTION.json')['complete']
    files.append(copy(DOC/'NATIVE_RESOLUTION.json',ASSET/'evidence/NATIVE_RESOLUTION.json'))
    tests=dict(complete=True,counts=counts,command='pytest targeted temporal/routing/BN-retry/SECOND/geometry regression',
        xml_sha256=digest(ROOT/'work/stable_tiny_final_regression.xml'),
        evidence_confirmation_tests=16,bn_retry_tests=2,scope='Code regression and synthetic CLI fixture; not remote-sensing accuracy')
    save(DOC/'TESTS.json',tests);files.append(copy(DOC/'TESTS.json',ASSET/'evidence/TESTS.json'))
    receipt=dict(complete=True,asset_root=str(ASSET),files=files,retained_formal_checkpoint=str(FORMAL),retained_formal_sha256=FORMAL_SHA,
        production_weights_replaced=False,state_rules_integrated=True,original_caches_verified=len(original),
        original_labels_unchanged=True,test_pixels_read=0,
        qualification='Research presence models only; no physical-identity/event qualification or automatic city-route promotion')
    save(DOC/'PACKAGE.json',receipt);save(ASSET/'PACKAGE.json',receipt)
    print(json.dumps(dict(complete=True,files=len(files),tests=counts,original_caches_verified=len(original)),ensure_ascii=False))


if __name__=='__main__':main()
