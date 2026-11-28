"""One deterministic native crop per BANDON TRAIN source pair, effective masks."""
import collections
import hashlib
import json
import shutil
import traceback
import train_second_joint_unweighted as run

m=run.m
OUT=m.ROOT/'work/temporal_bandon_fixed_preparation_20261128_v1'


def key(value):return hashlib.sha256(('bandon-fixed20261128/'+value).encode()).digest()


def main():
    assert json.loads((m.ROOT/'work/temporal_bandon_source_labels_20261128_v1/RESULTS.json').read_text('utf8'))['source_replay_exact']
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        rows=[r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='bandon' and r['split']=='train']
        groups=collections.defaultdict(list)
        for r in rows:groups[tuple(r['sources'][:2])].append(r)
        assert len(groups)==1689
        selected=[min(g,key=lambda r:key(r['id'])) for _,g in sorted(groups.items())]
        m.save(OUT/'SELECTION.json',selected)
        windows=[];counts=collections.Counter()
        for i,row in enumerate(selected):
            digest=m.b.digest(row['cache']);a=m.b.load_arrays(row);h,w=a['cd'].shape
            seed=key(row['id']+'/crop');y=int.from_bytes(seed[:8],'big')%(h-255);x=int.from_bytes(seed[8:16],'big')%(w-255)
            s=(slice(y,y+256),slice(x,x+256));v=a['valid'][s]>0;dv=a['dv'][s]>0;sv=a['sv'][s]>0
            c=a['cd'][s]==1;p1=a['presence1'][s];p2=a['presence2'][s]
            known=((p1==0)|(p1==1))&((p2==0)|(p2==1));joint=v&dv&sv&known
            assert not (dv&c).any() and not ((p1!=p2)&joint).any()
            stable=(a['stable'][s]==1)&v&sv
            counts.update(windows=1,valid=int(v.sum()),joint_valid=int(joint.sum()),stable_valid=int((v&sv).sum()),
                stable_positive=int(stable.sum()),stable_positive_windows=int(stable.any()),presence_both_known=int(known.sum()),
                changed_valid=int((c&v).sum()),directional_changed_supervision=int((c&dv).sum()))
            windows.append(dict(row=row,receipt=dict(id=row['id'],dataset='bandon',split='train',cache=row['cache'],cache_sha256=digest,
                y=y,x=x,target='hash_uniform_source_pair_and_crop',human_reviewed=False,acquisition_precision='source slots; no invented acquisition dates')))
            if (i+1)%64==0:m.status(OUT,'preparing',records=i+1,total_records=len(selected))
        assert counts['directional_changed_supervision']==0 and counts['stable_positive']>0
        m.save(OUT/'WINDOWS.json',windows)
        m.save(OUT/'RESULTS.json',dict(complete=True,counts=dict(counts),source_pairs=len(groups),train_cache_records=len(rows),
            sampling='One hashed cache tile and one hashed256crop per TRAIN source pair; no target-based selection',
            effective_masks=True,loader_sha256=m.b.digest(m.b.__file__),mask_rule_sha256=m.b.digest(m.b.old.__file__),
            gt_changed=False,validation_or_test_images_read=0,production_qualified=False,
            scope='Complete source-pair coverage, not full spatial pixels or independent sites. Roof presence and common visible roof stability only; no invented directional changes.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(dict(counts)),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
