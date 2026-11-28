"""Check author's TRAIN/VAL source-image separation before learning from BANDON."""
from pathlib import Path
import json,hashlib
from train import WORK,save_json

def main():
    result={};sets={}
    for split in ('train','val'):
        p=WORK/'BANDON_source/lists'/f'list_BANDON_{split}.txt'
        rows=[r.split() for r in p.read_text().splitlines() if r.strip()]
        images={s for r in rows for s in r[:2]};pairs={tuple(r[:5]) for r in rows}
        assert len(rows)==len(pairs),'Repeated source pair in author list'
        sets[split]=images
        result[split]=dict(pairs=len(rows),distinct_images=len(images),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    overlap=sorted(sets['train']&sets['val'])
    result.update(overlapping_source_images=overlap,overlap_count=len(overlap),
        scope='exact author-relative image paths; does not certify spatial independence of nearby tiles')
    save_json(WORK/'BANDON_PAIR_SPLIT_AUDIT.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    assert not overlap,'BANDON exact source images overlap TRAIN/VAL; resolve before comparison'

if __name__=='__main__':main()
