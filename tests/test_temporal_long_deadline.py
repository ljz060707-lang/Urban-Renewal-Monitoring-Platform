import importlib.util
from pathlib import Path
import time

spec=importlib.util.spec_from_file_location('long_deadline',Path(__file__).resolve().parents[1]/'research/temporal_tracking/protected_state_20261126/long_train.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_timeout_loader_does_not_claim_complete():
    loader=m.TimedLoader([1,2],time.time()-1)
    assert list(loader)==[] and not loader.completed


def test_complete_loader_counts_batches():
    loader=m.TimedLoader([1,2],time.time()+60)
    assert list(loader)==[1,2] and loader.completed and loader.batches==2


def test_memory_wait_stops_at_training_deadline():
    old=m.ARM_STOP;m.ARM_STOP=time.time()-1
    try:
        try:m.wait_memory('test')
        except m.TrainingWindowEnded:return
        raise AssertionError('deadline ignored')
    finally:m.ARM_STOP=old
