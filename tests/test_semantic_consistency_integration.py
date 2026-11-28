"""Migration checks against the objective used by the frozen experiment."""
import importlib.util
from pathlib import Path

import pytest
import torch

from urban_monitor.change.semantic_consistency import compatible_similarity


def fixture():
    g = torch.Generator().manual_seed(78)
    a = torch.randn(1, 7, 1, 5, generator=g, dtype=torch.float64, requires_grad=True)
    b = torch.randn(1, 7, 1, 5, generator=g, dtype=torch.float64, requires_grad=True)
    d = {k: torch.tensor([[v]]) for k, v in dict(
        valid=[1, 1, 1, 1, 0], cd=[0, 1, 1, 1, 0],
        sem1=[255, 1, 5, 255, 1], sem2=[255, 5, 5, 5, 1]).items()}
    return a, b, d


def test_integrated_objective_exactly_matches_trained_reference():
    path = Path(__file__).resolve().parents[1] / 'research/temporal_tracking/learnability_20261127/semantic_consistency_compatible.py'
    spec = importlib.util.spec_from_file_location('frozen_consistency', path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    a, b, data = fixture()
    before = {k: v.clone() for k, v in data.items()}
    actual, counts = compatible_similarity(a, b, data)
    expected, original_counts = ref.compatible_similarity(a, b, data)
    assert torch.equal(actual, expected)
    assert counts == original_counts
    actual_grad = torch.autograd.grad(actual, (a, b), retain_graph=True)
    expected_grad = torch.autograd.grad(expected, (a, b))
    for x, y in zip(actual_grad, expected_grad):
        assert torch.equal(x, y)
        assert torch.count_nonzero(x[:, 0]) == 0
        assert torch.count_nonzero(x[..., 2:]) == 0
    assert all(torch.equal(data[k], v) for k, v in before.items())


def test_empty_validity_has_finite_zero_loss_and_gradients():
    a, b, data = fixture()
    data['valid'].zero_()
    loss, _ = compatible_similarity(a, b, data)
    assert loss.item() == 0
    for grad in torch.autograd.grad(loss, (a, b)):
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) == 0


def test_no_implicit_validity_or_broadcasting():
    a, b, data = fixture()
    del data['valid']
    with pytest.raises(ValueError, match='Explicit valid'):
        compatible_similarity(a, b, data)
