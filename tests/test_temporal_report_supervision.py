import importlib.util
import sys
from pathlib import Path
import numpy as np

def report_module():
    root=Path(__file__).resolve().parents[1]/'research/temporal_tracking/overnight_20261125'
    sys.path.insert(0,str(root))
    try:
        spec=importlib.util.spec_from_file_location('temporal_report_under_test',root/'report.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
    finally:sys.path.pop(0)

def test_report_errors_respect_missing_directional_gt_but_check_known_stability():
    report=report_module();shape=(1,3)
    truth={k:np.zeros(shape,'uint8') for k in ('cd','valid','dv','new','dem','stable','sv')}
    truth['valid'][:]=1;truth['stable'][0,0]=1;truth['sv'][0,0]=1
    prob={k:np.zeros(shape,np.float32) for k in ('cd','new','dem','stable')}
    prob['new'][:]=1;prob['stable'][0,0]=1
    errors,known=report.labelled_errors(prob,truth)
    assert errors.tolist()==[[True,False,False]]
    assert known.all()

def test_state_visualization_preserves_other_change_and_known_stable_boundary():
    report=report_module();shape=(1,2)
    truth={k:np.zeros(shape,'uint8') for k in ('cd','valid','dv','new','dem','stable','sv')}
    truth['stable'][0,0]=1;truth['sv'][0,0]=1
    truth['cd'][0,1]=1;truth['valid'][0,1]=1
    prob={k:np.zeros(shape,np.float32) for k in ('cd','new','dem','stable')}
    prob['stable'][0,0]=1;prob['cd'][0,1]=1
    gt,pred=report.state_images(prob,truth,'sn7')
    assert np.array_equal(gt[0,0],report.PALETTE[1])
    assert np.array_equal(pred[0,1],report.PALETTE[5])

def test_extension_guard_preserves_evaluation_budget_and_checks_live_pid(tmp_path):
    import json,time,os
    report=report_module();report.WORK=tmp_path
    (tmp_path/'EXTENSION_PLAN.json').write_text(json.dumps({'stop_at':time.time()+10,'minimum_budget_seconds':2700}))
    report.maybe_extend()
    assert json.loads((tmp_path/'EXTENSION_STATUS.json').read_text())['status']=='skipped_no_budget'
    assert report.pid_live(os.getpid())
    assert not report.pid_live(2147483647)
