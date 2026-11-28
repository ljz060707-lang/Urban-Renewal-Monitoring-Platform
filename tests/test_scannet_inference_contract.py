import numpy as np
import pytest
import torch

from urban_monitor.change.models.scannet_adapter import (
    MEANS, STDS, normalize_second_rgb, decode_second_logits,
)


def test_normalization_matches_training_numpy_recipe():
    image = np.random.default_rng(7).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for epoch in (0, 1):
        expected = ((image.astype('float32') - np.array(MEANS[epoch], dtype='float32')) /
                    np.array(STDS[epoch], dtype='float32')).transpose(2, 0, 1)
        actual = normalize_second_rgb(torch.from_numpy(image.transpose(2, 0, 1).copy())[None], epoch)
        np.testing.assert_array_equal(actual[0].numpy(), expected)
    with pytest.raises(ValueError, match='uint8'):
        normalize_second_rgb(torch.zeros(1, 3, 256, 256), 0)


def test_direction_gate_unknown_class_and_invalid_pixels():
    a = torch.zeros(1, 7, 1, 5)
    b = a.clone()
    a[:, 0] = b[:, 0] = 100  # ignored unknown channel
    for i, (first, second) in enumerate([(1, 5), (5, 1), (5, 5), (1, 5), (1, 5)]):
        a[0, first, 0, i] = 10
        b[0, second, 0, i] = 10
    result = decode_second_logits(torch.tensor([[[[0., 1., 1., -1., 1.]]]]), a, b,
                                  torch.tensor([[[True, True, True, True, False]]]))
    assert result['new_building'].tolist() == [[[True, False, False, False, False]]]
    assert result['demolition'].tolist() == [[[False, True, False, False, False]]]
    assert result['binary_change'][0, 0, 2]  # same-class change is still change
    assert result['semantic_t1'][0, 0, 4] == 255
    assert 'stable' not in result
