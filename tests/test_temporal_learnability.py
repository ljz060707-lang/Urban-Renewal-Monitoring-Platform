import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('learnability', ROOT/'research/temporal_tracking/learnability_20261127/run.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_histogram_preserves_mask_and_threshold_counts():
    h = m.histogram(np.array([-2., 2., 0., 99.]), np.array([1, 1, 0, 1]), np.array([True, True, True, False]))
    result = m.summarize(h)
    assert result['positive_pixels'] == 2
    assert result['negative_pixels'] == 1
    assert result['threshold_05']['tp'] == 1
    assert result['threshold_05']['fp'] == 1
    assert result['threshold_05']['recall'] == .5


def test_ranking_and_absent_positive_are_distinguished():
    h = m.histogram(np.array([2., 1., -1., -2.]), np.array([1, 1, 0, 0]), np.ones(4, bool))
    assert m.summarize(h)['histogram_ap'] == 1.
    h = m.histogram(np.array([-1., -2.]), np.zeros(2), np.ones(2, bool))
    assert m.summarize(h)['histogram_ap'] is None


def test_nonfinite_diagnostics_fail_loudly():
    with pytest.raises(ValueError):
        m.histogram(np.array([np.inf]), np.array([1]), np.array([True]))
