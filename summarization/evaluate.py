"""Evaluate a MemSum checkpoint with ROUGE-1/2/L."""
from __future__ import annotations
import argparse
import torch
from torch.utils.data import DataLoader
from memsum.data.dataset import SummarizationDataset, Vocabulary, collate_memories
from memsum.data.io import load_jsonl
from memsum.data.dense import SentenceTransformerEncoder
from memsum.models import MultiHopKVMemNet

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True); p.add_argument("--data", required=True)
    p.add_argument("--batch-size", type=int, default=8); args = p.parse_args()
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise SystemExit("Install evaluation dependency: pip install rouge-score") from exc
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocab = Vocabulary(); vocab.stoi = ckpt["vocab"]
    encoder = SentenceTransformerEncoder(ckpt["dense_model"]) if ckpt.get("dense_model") else None
    data = SummarizationDataset(load_jsonl(args.data), vocab, ckpt["chunk_sentences"], ckpt["stride"], encoder)
    loader = DataLoader(data, batch_size=args.batch_size, collate_fn=collate_memories)
    model = MultiHopKVMemNet(ckpt["input_dim"], num_hops=ckpt["hops"])
    model.load_state_dict(ckpt["model"]); model.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {k: 0.0 for k in ("rouge1", "rouge2", "rougeL")}; count = 0
    with torch.no_grad():
        for batch in loader:
            scores, _ = model(batch["query"], batch["keys"], batch["values"], batch["mask"])
            ids = scores.argmax(dim=1).tolist()
            for i, idx in enumerate(ids):
                result = scorer.score(batch["summary"][i], batch["chunks"][i][idx])
                for key in totals: totals[key] += result[key].fmeasure
                count += 1
    for key, value in totals.items(): print(f"{key}: {value / max(count, 1):.4f}")

if __name__ == "__main__": main()
