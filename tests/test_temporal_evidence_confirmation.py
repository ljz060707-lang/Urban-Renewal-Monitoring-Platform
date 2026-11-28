from datetime import date
import json

import pytest

from urban_monitor.temporal import QualityState, TemporalObservation, TemporalState, TemporalStateEngine


def obs(day, state='building', quality=QualityState.USABLE):
    scores={k:.05 for k in ('vacant_land','construction_site','building')};scores[state]=.9
    return TemporalObservation('object',date.fromisoformat(day),scores['vacant_land'],scores['construction_site'],scores['building'],quality)


@pytest.fixture
def engine():
    return TemporalStateEngine({'min_elapsed_days':180,'max_gap_days':550})


def test_duplicate_epoch_is_not_independent_stability_evidence(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2020-01-01')])
    assert result.state==TemporalState.UNCERTAIN
    assert result.observations_used==1
    assert 'DUPLICATE_EPOCH' in result.notes


def test_one_day_does_not_meet_configured_stability_duration(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2020-01-02')])
    assert result.state==TemporalState.UNCERTAIN


def test_unknown_quality_cannot_confirm_absence_or_demolition(engine):
    result=engine.infer('track',[obs('2019-01-01'),obs('2020-01-01'),
        obs('2021-01-01','vacant_land',QualityState.UNKNOWN),obs('2022-01-01','vacant_land',QualityState.UNKNOWN)])
    assert result.state==TemporalState.UNCERTAIN
    assert not any(e['event']=='demolition' for e in result.events)


def test_unobservable_epoch_breaks_stable_confirmation(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2020-04-01',quality=QualityState.OCCLUDED),obs('2020-08-01')])
    assert result.state==TemporalState.UNCERTAIN


def test_latest_unobservable_epoch_does_not_return_old_stable_as_current(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2021-01-01'),obs('2022-01-01',quality=QualityState.REGISTRATION_ISSUE)])
    assert result.state==TemporalState.UNCERTAIN
    assert 'LATEST_OBSERVATION_UNUSABLE' in result.notes


def test_demolition_requires_confirmed_before_and_after(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2021-01-01','vacant_land'),obs('2022-01-01','vacant_land')])
    assert result.state==TemporalState.DEMOLITION_CANDIDATE
    assert not any(e['event']=='demolition' for e in result.events)


def test_confirmed_demolition_retains_before_after_interval(engine):
    result=engine.infer('track',[obs('2019-01-01'),obs('2020-01-01'),obs('2021-01-01','vacant_land'),obs('2022-01-01','vacant_land')])
    assert result.state==TemporalState.DEMOLISHED
    event=result.events[-1]
    assert event['event']=='demolition'
    assert event['last_before_date']=='2020-01-01'
    assert event['first_after_date']=='2021-01-01'
    assert event['confirmed_at']=='2022-01-01'


def test_conflicting_same_day_observations_do_not_form_transition(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2020-01-01','vacant_land')])
    assert result.state==TemporalState.UNCERTAIN
    assert result.events==[]


def test_gap_over_limit_does_not_create_demolition_event(engine):
    result=engine.infer('track',[obs('2015-01-01'),obs('2016-01-01'),obs('2021-01-01','vacant_land'),obs('2022-01-01','vacant_land')])
    assert result.state==TemporalState.STABLE_VACANT
    assert not any(e['event']=='demolition' for e in result.events)


def test_valid_stable_building_is_retained(engine):
    result=engine.infer('track',[obs('2020-01-01'),obs('2021-01-01')])
    assert result.state==TemporalState.STABLE_BUILDING
    assert result.observations_used==2


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),1.5,-.1])
def test_invalid_probability_cannot_drive_state(engine,bad):
    item=TemporalObservation('object',date(2020,1,1),.1,.1,bad,QualityState.USABLE)
    with pytest.raises(ValueError,match='finite'):
        engine.infer('track',[item])


def test_tied_visual_evidence_is_unknown(engine):
    item=TemporalObservation('object',date(2020,1,1),.8,.05,.8,QualityState.USABLE)
    assert engine.infer('track',[item]).state==TemporalState.UNCERTAIN


def test_temporal_fuse_cli_applies_confirmation_rules(tmp_path):
    from urban_monitor.cli import main

    def row(day,building,quality='usable'):
        return dict(date=day,building_probability=.9 if building else .05,
            vacant_probability=.05 if building else .9,construction_probability=.05,quality=quality)
    source=tmp_path/'input.json';output=tmp_path/'result.json'
    source.write_text(json.dumps({
        'duplicate':[row('2020-01-01',True),row('2020-01-01',True)],
        'unknown_absence':[row('2019-01-01',True),row('2020-01-01',True),row('2021-01-01',False,'unknown_quality'),row('2022-01-01',False,'unknown_quality')],
        'demolition':[row('2019-01-01',True),row('2020-01-01',True),row('2021-01-01',False),row('2022-01-01',False)],
    }),encoding='utf-8')
    assert main(['temporal-fuse','--input',str(source),'--output',str(output),'--rules','configs/temporal/default_rules.yaml'])==0
    results={r['track_id']:r for r in json.loads(output.read_text(encoding='utf-8'))}
    assert results['duplicate']['state']=='uncertain'
    assert results['unknown_absence']['state']=='uncertain'
    assert results['demolition']['state']=='demolished'
    assert results['demolition']['events'][-1]['confirmed_at']=='2022-01-01'
