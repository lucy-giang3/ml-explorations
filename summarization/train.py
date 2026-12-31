"""Train MemSum using JSONL source/summary records."""
from __future__ import annotations
import argparse
import random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader

from memsum.data.dataset import SummarizationDataset, Vocabulary, collate_memories, tokenize
from memsum.data.io import load_jsonl
from memsum.models import MultiHopKVMemNet

def run_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
              device: torch.device, scaler: torch.amp.GradScaler, amp: bool, clip: float) -> float:
    """Run one training or validation epoch and return mean cross-entropy."""
    training = optimizer is not None
    model.train(training)
    total = count = 0
    for batch in loader:
        query, keys = batch["query"].to(device), batch["keys"].to(device)
        values, mask, target = batch["values"].to(device), batch["mask"].to(device), batch["target"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=amp):
            scores, _ = model(query, keys, values, mask)
            loss = nn.functional.cross_entropy(scores, target)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        total += float(loss.detach()) * len(target)
        count += len(target)
    return total / max(count, 1)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Training JSONL")
    parser.add_argument("--valid", required=True, help="Validation JSONL")
    parser.add_argument("--output", default="checkpoints/best.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--chunk-sentences", type=int, default=3)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-vocab", type=int, default=50000)
    parser.add_argument("--dense-model", help="Optional sentence-transformers model name")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    train_records, valid_records = load_jsonl(args.train), load_jsonl(args.valid)
    vocab = Vocabulary((token for r in train_records for token in tokenize(str(r.get("article", r.get("source", ""))))), max_size=args.max_vocab)
    encoder = None
    if args.dense_model:
        from memsum.data.dense import SentenceTransformerEncoder
        encoder = SentenceTransformerEncoder(args.dense_model)
    train_data = SummarizationDataset(train_records, vocab, args.chunk_sentences, args.stride, encoder)
    valid_data = SummarizationDataset(valid_records, vocab, args.chunk_sentences, args.stride, encoder)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate_memories)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_memories)
    if not train_data.examples or not valid_data.examples:
        raise ValueError("train and validation files must each contain usable source/summary examples")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = train_data[0]["query"].numel()
    model = MultiHopKVMemNet(dim, num_hops=args.hops).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best = float("inf")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, scaler, args.amp and device.type == "cuda", 1.0)
        val_loss = run_epoch(model, valid_loader, None, device, scaler, False, 1.0)
        scheduler.step()
        print(f"epoch={epoch} train_loss={train_loss:.4f} valid_loss={val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "vocab": vocab.stoi, "input_dim": dim,
                        "hops": args.hops, "dense_model": args.dense_model,
                        "chunk_sentences": args.chunk_sentences, "stride": args.stride,
                        "best_valid_loss": best}, out)
            print(f"saved best checkpoint: {out}")

if __name__ == "__main__":
    main()
