import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('production_guard',Path(__file__).parents[1]/'tools/production_guard.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)


def test_previous_boot_and_missing_pid_never_report_running():
    h=dict(boot_id='old',ts=1000,status='RUNNING',orchestrator_start_ticks=12)
    assert g.assess(h,'new',1000,dict(start_ticks=12))['status']=='STOPPED'
    assert g.assess(h,'old',1000,{})['status']=='STOPPED'
    assert g.assess(h,'old',1000,dict(start_ticks=13))['status']=='STOPPED'


def test_fresh_page_cannot_override_old_heartbeat_or_stalled_work():
    h=dict(boot_id='same',ts=100,status='RUNNING',orchestrator_start_ticks=12)
    assert g.assess(h,'same',401,dict(start_ticks=12))['status']=='STALE'
    h.update(ts=400,status='STALE',reason='No review progress for 15 minutes')
    assert g.assess(h,'same',401,dict(start_ticks=12))['status']=='STALE'
    h['status']='RUNNING'
    assert g.assess(h,'same',401,dict(start_ticks=12))['status']=='RUNNING'
