"""Optional sentence-transformers adapter for dense memory features."""
from __future__ import annotations
from typing import Sequence
import torch
from torch import Tensor

class SentenceTransformerEncoder:
    """Lazy adapter; install ``sentence-transformers`` to enable dense embeddings."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Dense mode requires: pip install sentence-transformers") from exc
        self.model = SentenceTransformer(model_name, device=device)

    def __call__(self, texts: Sequence[str]) -> Tensor:
        """Encode a sequence as normalized dense vectors."""
        result = self.model.encode(list(texts), convert_to_tensor=True, normalize_embeddings=True)
        return result.detach().float().cpu()
