"""Match every frozen capsule member to its actual working source."""
from pathlib import Path
import hashlib,json,zipfile,time
from prearchive_labels import ROOT,WORK,ARCHIVE

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    receipt=read(WORK/'POST_DELIVERY_AUDIT.json')
    assert receipt['status']=='canonical_copy_and_selected_inference_verified'
    assert receipt['all_archive_members_sha256_verified']
    bundle=WORK/'TRAINING_ARCHIVE.zip'
    assert sha(bundle)==receipt['archive_sha256']
    with zipfile.ZipFile(bundle) as z:members=json.loads(z.read('BUNDLE_MANIFEST.json'))['files_sha256']
    prefixes=[('source_snapshot/',ROOT),('scripts/',Path(__file__).parent),
              ('report/',WORK/'report'),('runs/',WORK/'runs'),('extended/',WORK/'extended'),
              ('diagnostics/bandon_validation_correction/',WORK/'bandon_validation_correction'),
              ('diagnostics/bn_recalibration/',WORK/'bn_recalibration'),
              ('diagnostics/direction_order/',WORK/'direction_order'),
              ('BANDON_author_lists/',WORK/'BANDON_source/lists')]
    volatile={'SUPERVISOR_STATUS.json','BUNDLE_DELIVERY_STATUS.json','bundle_delivery_stdout.log','bundle_delivery_errors.log'}
    checked=0;snapshots=[]
    for name,value in members.items():
        if name in volatile:snapshots.append(name);continue
        source=WORK/name
        for prefix,folder in prefixes:
            if name.startswith(prefix):source=folder/name[len(prefix):];break
        assert source.is_file(),str(source)
        assert sha(source)==value,name
        checked+=1
    verification=read(WORK/'DELIVERY_VERIFICATION.json')
    for item in verification['checks']:
        assert members['runs/'+item['variant']+'/best.pth']==item['checkpoint_sha256']
    extra=verification['extra_budget_continuation']
    assert members['extended/runs/'+extra['variant']+'/best.pth']==extra['checkpoint_sha256']
    assert members['initial_joint.pth']==verification['matched_initial_sha256']
    result=dict(status='all_frozen_capsule_members_match_actual_sources',checked_files=checked,
                historical_status_snapshots=snapshots,archive_sha256=receipt['archive_sha256'],
                completed_at=time.time(),scope='F archive SHA equals locally member-verified capsule; every frozen member independently matches its actual source')
    payload=json.dumps(result,indent=2)
    (WORK/'CANONICAL_CAPSULE_SOURCE_AUDIT.json').write_text(payload,encoding='utf-8')
    (ARCHIVE/'CANONICAL_CAPSULE_SOURCE_AUDIT.json').write_text(payload,encoding='utf-8')
    print(payload)

if __name__=='__main__':main()
