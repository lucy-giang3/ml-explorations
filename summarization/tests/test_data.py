"""Variable length memory collation tests."""
import torch
from memsum.data.dataset import Vocabulary, collate_memories

def test_collate_pads_variable_memories():
    vocab = Vocabulary(["a", "b", "c"])
    batch = []
    for n in (1, 3):
        vectors = torch.stack([vocab.encode("a b") for _ in range(n)])
        batch.append({"query": vocab.encode("a"), "keys": vectors, "values": vectors,
                      "target": n - 1, "source": "s", "summary": "a", "chunks": ["c"] * n})
    result = collate_memories(batch)
    assert result["keys"].shape == (2, 3, 3)
    assert result["mask"].tolist() == [[True, False, False], [True, True, True]]
    assert result["target"].tolist() == [0, 2]
