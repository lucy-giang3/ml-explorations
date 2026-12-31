"""Multi-hop key-value memory network for extractive summarization."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class MultiHopKVMemNet(nn.Module):
    """Rank memory values with iterative, masked key-value attention.

    Args:
        input_dim: Dimension of query, keys, and values.
        memory_dim: Internal attention dimension.
        num_hops: Number of query refinement steps (at least two).
        dropout: Dropout probability applied to projected inputs.
    """

    def __init__(self, input_dim: int, memory_dim: int | None = None,
                 num_hops: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        if input_dim <= 0 or num_hops < 2:
            raise ValueError("input_dim must be positive and num_hops must be >= 2")
        memory_dim = memory_dim or input_dim
        self.input_dim = input_dim
        self.memory_dim = memory_dim
        self.num_hops = num_hops
        self.query_proj = nn.Linear(input_dim, memory_dim, bias=False)
        self.key_proj = nn.ModuleList(nn.Linear(input_dim, memory_dim, bias=False) for _ in range(num_hops))
        self.value_proj = nn.ModuleList(nn.Linear(input_dim, memory_dim, bias=False) for _ in range(num_hops))
        self.update = nn.ModuleList(nn.Linear(memory_dim * 2, memory_dim) for _ in range(num_hops))
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(memory_dim, input_dim)

    def forward(self, query: Tensor, keys: Tensor, values: Tensor,
                memory_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return candidate scores and per-hop attention.

        Args:
            query: ``[batch, input_dim]`` document representation.
            keys: ``[batch, memories, input_dim]`` chunk key representations.
            values: ``[batch, memories, input_dim]`` candidate value representations.
            memory_mask: Boolean ``[batch, memories]``; True marks a real chunk.

        Returns:
            Tuple of scores ``[batch, memories]`` and attention ``[batch, hops, memories]``.
        """
        if query.ndim != 2 or keys.ndim != 3 or values.ndim != 3:
            raise ValueError("query, keys, and values must have rank 2, 3, and 3")
        if keys.shape != values.shape or keys.shape[0] != query.shape[0]:
            raise ValueError("keys and values must have matching [batch, memories, dim] shapes")
        if query.shape[-1] != self.input_dim or keys.shape[-1] != self.input_dim:
            raise ValueError(f"last dimension must equal input_dim={self.input_dim}")
        batch, n_mem, _ = keys.shape
        if n_mem == 0:
            raise ValueError("each example must contain at least one memory slot")
        if memory_mask is None:
            memory_mask = torch.ones((batch, n_mem), dtype=torch.bool, device=query.device)
        if memory_mask.shape != (batch, n_mem):
            raise ValueError("memory_mask must have shape [batch, memories]")
        if not memory_mask.any(dim=1).all():
            raise ValueError("every example must have at least one unmasked memory slot")

        q = self.dropout(self.query_proj(query))
        hop_weights: list[Tensor] = []
        for i in range(self.num_hops):
            k = self.dropout(self.key_proj[i](keys))
            v = self.dropout(self.value_proj[i](values))
            logits = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / (self.memory_dim ** 0.5)
            logits = logits.masked_fill(~memory_mask.bool(), torch.finfo(logits.dtype).min)
            weights = torch.softmax(logits, dim=-1)
            retrieved = torch.bmm(weights.unsqueeze(1), v).squeeze(1)
            q = self.update[i](torch.cat((q, retrieved), dim=-1)) + q
            q = torch.tanh(q)
            hop_weights.append(weights)

        candidate_repr = self.output(self.dropout(q))
        scores = torch.bmm(values, candidate_repr.unsqueeze(-1)).squeeze(-1)
        scores = scores.masked_fill(~memory_mask.bool(), torch.finfo(scores.dtype).min)
        return scores, torch.stack(hop_weights, dim=1)
