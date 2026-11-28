"""Replay the predeclared TRAIN identity controls on the brightness endpoint."""
from pathlib import Path
import importlib.util,json,shutil

spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('audit_identity_nuisance.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
a.SOURCE=a.m.ROOT/'work/temporal_brightness_20261128_v1'
a.OUT=a.m.ROOT/'work/temporal_brightness_identity_20261128_v1'

if __name__=='__main__':
    a.main()
    result=json.loads((a.OUT/'RESULTS.json').read_text('utf8'))
    prior=json.loads((a.m.ROOT/'work/temporal_identity_nuisance_20261128_v1/RESULTS.json').read_text('utf8'))
    assert result['models']['parent']==prior['models']['parent']
    a.m.save(a.OUT/'CONTROL_REPLAY.json',dict(parent_metrics_exact_equal=True,
        prior_candidate=prior['models']['candidate'],new_candidate=result['models']['candidate']))
    shutil.copy2(__file__,a.OUT/'wrapper.py')
