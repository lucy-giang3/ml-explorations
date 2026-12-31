"""Shape and mask tests for the memory network."""
import pytest
import torch
from memsum.models import MultiHopKVMemNet

def test_batched_multihop_shapes_and_mask():
    model = MultiHopKVMemNet(20, memory_dim=12, num_hops=3)
    query = torch.randn(2, 20); keys = torch.randn(2, 4, 20); values = torch.randn(2, 4, 20)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    scores, weights = model(query, keys, values, mask)
    assert scores.shape == (2, 4)
    assert weights.shape == (2, 3, 4)
    assert torch.isneginf(scores[~mask]).all() or (scores[~mask] < -1e20).all()
    assert torch.allclose(weights.sum(-1), torch.ones(2, 3))

def test_requires_two_hops():
    with pytest.raises(ValueError): MultiHopKVMemNet(10, num_hops=1)
