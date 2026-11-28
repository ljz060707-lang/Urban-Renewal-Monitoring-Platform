"""Replay old/new real rule engines on explicit synthetic evidence fixtures."""
from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
import types

from urban_monitor.temporal import QualityState, TemporalObservation, TemporalStateEngine

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'docs/validation/stable_tiny_20261129/RULE_REPLAY.json'
BASE='28838af639c17afa8b80fe9bd2a9c90023db75bd'


def observation(day,state='building',quality=QualityState.USABLE):
    scores={k:.05 for k in ('vacant_land','construction_site','building')};scores[state]=.9
    return TemporalObservation('object',date.fromisoformat(day),scores['vacant_land'],scores['construction_site'],scores['building'],quality,
        source='synthetic_rule_fixture')


def main():
    source=subprocess.check_output(['git','show',BASE+':src/urban_monitor/temporal/state_engine.py'],cwd=ROOT)
    legacy=types.ModuleType('urban_monitor.temporal.legacy_confirmation');legacy.__package__='urban_monitor.temporal'
    exec(compile(source,'legacy_state_engine.py','exec'),legacy.__dict__)
    old=legacy.TemporalStateEngine({});new=TemporalStateEngine({})
    a=observation
    cases=[
        ('duplicate_epoch',[a('2020-01-01'),a('2020-01-01')],'uncertain'),
        ('insufficient_duration',[a('2020-01-01'),a('2020-01-02')],'uncertain'),
        ('unknown_absence',[a('2019-01-01'),a('2020-01-01'),a('2021-01-01','vacant_land',QualityState.UNKNOWN),a('2022-01-01','vacant_land',QualityState.UNKNOWN)],'uncertain'),
        ('occluded_gap',[a('2020-01-01'),a('2020-04-01',quality=QualityState.OCCLUDED),a('2020-08-01')],'uncertain'),
        ('latest_registration_issue',[a('2020-01-01'),a('2021-01-01'),a('2022-01-01',quality=QualityState.REGISTRATION_ISSUE)],'uncertain'),
        ('unconfirmed_before',[a('2020-01-01'),a('2021-01-01','vacant_land'),a('2022-01-01','vacant_land')],'demolition_candidate'),
        ('conflicting_epoch',[a('2020-01-01'),a('2020-01-01','vacant_land')],'uncertain'),
        ('gap_over_limit',[a('2015-01-01'),a('2016-01-01'),a('2021-01-01','vacant_land'),a('2022-01-01','vacant_land')],'stable_vacant'),
        ('confirmed_demolition',[a('2019-01-01'),a('2020-01-01'),a('2021-01-01','vacant_land'),a('2022-01-01','vacant_land')],'demolished'),
        ('confirmed_stable_building',[a('2020-01-01'),a('2021-01-01')],'stable_building'),
    ]
    rows=[]
    for name,observations,expected in cases:
        before=old.as_dict(old.infer(name,observations));after=new.as_dict(new.infer(name,observations))
        assert after['state']==expected
        if name=='confirmed_demolition':
            assert after['events'][-1]['last_before_date']=='2020-01-01'
            assert after['events'][-1]['first_after_date']=='2021-01-01'
        rows.append(dict(case=name,expected=expected,before=before,after=after,passed=True))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(dict(complete=True,baseline_commit=BASE,baseline_source_sha256=hashlib.sha256(source).hexdigest(),
        current_source_sha256=hashlib.sha256((ROOT/'src/urban_monitor/temporal/state_engine.py').read_bytes()).hexdigest(),
        cases=rows,scope='Synthetic rule fixtures using real old/new engine; not image/model accuracy'),ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('10 synthetic rule replays passed; valid stable and demolition retained')


if __name__=='__main__':main()
