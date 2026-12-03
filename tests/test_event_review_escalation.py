"""Low-confidence context retry must not become a final accepted event."""
import json
import pytest
from types import SimpleNamespace
from urban_monitor.submeter import full_delivery as fd,visual_review as vr
from test_full_delivery import fixture_job


def test_low_confidence_context_escalates_without_changing_candidate(tmp_path,monkeypatch):
    j=fixture_job(tmp_path);fd.supplement(j);fd.objects(j)
    j.db.execute('UPDATE objects SET reviewed=1,aligned=1');j.db.commit();fd.events(j)
    j.cfg['escalate_low_confidence_events']=True
    before={r['eid']:r['state'] for r in j.db.execute('SELECT * FROM events WHERE reviewed=0')};calls=[]
    def ask(*args):
        calls.append(args)
        return dict(state='stable',confidence=.6,reason='Target cannot be resolved from this context')
    monkeypatch.setattr(vr,'Reviewer',lambda job:SimpleNamespace(ask=ask))
    vr.run_review(j,'event_review')
    assert len(calls)==2*len(before)
    for row in j.db.execute('SELECT * FROM events WHERE eid IN ('+','.join('?'*len(before))+')',list(before)):
        assert row['reviewed']==0
        assert row['state']==before[row['eid']]
        assert json.loads(row['meta'])['review_escalated'] is True
    assert j.last('event_review')['complete'] is False
    with pytest.raises(ValueError,match='Incomplete governance'):fd.audit(j)
    assert not (j.out/'DELIVERY.json').exists()
    # The ordinary queue must not loop on or repeatedly ask unchanged evidence.
    vr.run_review(j,'event_review');assert len(calls)==2*len(before)
    j.close()


@pytest.mark.parametrize('enabled,second_confidence',[(True,.7),(False,.6)])
def test_accepted_threshold_and_default_route_preserved(tmp_path,monkeypatch,enabled,second_confidence):
    j=fixture_job(tmp_path);fd.supplement(j);fd.objects(j)
    j.db.execute('UPDATE objects SET reviewed=1,aligned=1');j.db.commit();fd.events(j)
    if enabled:j.cfg['escalate_low_confidence_events']=True
    calls=[]
    def ask(*args):
        calls.append(args)
        return dict(state='stable',confidence=.6 if len(calls)%2 else second_confidence,reason='fixture')
    monkeypatch.setattr(vr,'Reviewer',lambda job:SimpleNamespace(ask=ask))
    vr.run_review(j,'event_review')
    assert j.db.execute('SELECT count(*) FROM events WHERE reviewed=0').fetchone()[0]==0
    assert j.last('event_review')['complete'] is True
    j.close()
