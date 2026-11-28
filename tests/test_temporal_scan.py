import pytest

torch = pytest.importorskip("torch")

from urban_monitor.change.models import build_change_model
from urban_monitor.change.models.temporal_scan import affine_scan


def test_scan_matches_sequential_values_and_gradients():
    decay = torch.rand(2, 3, 17, dtype=torch.float64, requires_grad=True)
    update = torch.randn_like(decay, requires_grad=True)
    state = torch.zeros_like(update[..., 0])
    expected = []
    for index in range(update.shape[-1]):
        state = decay[..., index] * state + update[..., index]
        expected.append(state)
    expected = torch.stack(expected, dim=-1)
    actual = affine_scan(decay, update)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual.square().sum(), (decay, update), retain_graph=True),
        torch.autograd.grad(expected.square().sum(), (decay, update)),
    ):
        torch.testing.assert_close(a, b)


def test_baseline_warm_start_and_trainable_fusion():
    torch.set_num_threads(2)
    torch.manual_seed(25)
    baseline = build_change_model({"dropout": 0}).eval()
    candidate = build_change_model({"dropout": 0, "temporal_fusion": "interleaved_scan"}).eval()
    missing, unexpected = candidate.load_state_dict(baseline.state_dict(), strict=False)
    assert missing and all(key.startswith("temporal_scans.") for key in missing)
    assert not unexpected
    first, second = torch.rand(1, 3, 65, 71), torch.rand(1, 3, 65, 71)
    with torch.no_grad():
        reference = baseline(first, second)
        output = candidate(first, second)
    for name in reference:
        torch.testing.assert_close(reference[name], output[name], rtol=0, atol=0)
    for name, parameter in candidate.named_parameters():
        parameter.requires_grad_(name.startswith("temporal_scans."))
    optimizer = torch.optim.Adam(candidate.temporal_scans.parameters(), lr=0.001)
    for _ in range(2):
        optimizer.zero_grad()
        loss = candidate(first, second)["binary_change"].square().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in candidate.temporal_scans.parameters() if p.grad is not None)
        optimizer.step()
    assert candidate.temporal_scans[0].project.weight.grad.abs().sum() > 0
    with torch.no_grad():
        assert not torch.equal(candidate(first, second)["binary_change"], reference["binary_change"])
    restored = build_change_model({"temporal_fusion": "interleaved_scan", "dropout": 0}).eval()
    restored.load_state_dict(candidate.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(first, second)["demolition"], candidate(first, second)["demolition"])
