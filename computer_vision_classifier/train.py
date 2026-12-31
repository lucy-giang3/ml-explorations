"""Train a compact RPS classifier and evaluate it on the untouched RPS test split."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/rps_model.pth"))
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if not args.train.is_dir() or not args.test.is_dir():
        parser.error("processed train/test folders are missing; run `python prepare_data.py` first")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = args.image_size
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    raw_train = datasets.ImageFolder(args.train)
    raw_test = datasets.ImageFolder(args.test)
    if len(raw_train.classes) < 2 or len(raw_train) < 4:
        parser.error("training data needs at least two classes and four images")
    if raw_train.classes != raw_test.classes:
        parser.error(f"train/test class folders differ: {raw_train.classes} vs {raw_test.classes}")
    n_val = max(1, int(len(raw_train) * args.val_fraction))
    n_fit = len(raw_train) - n_val
    generator = torch.Generator().manual_seed(42)
    fit_indices, val_indices = random_split(range(len(raw_train)), [n_fit, n_val], generator=generator)
    fit_ds = datasets.ImageFolder(args.train, transform=train_tf)
    val_ds = datasets.ImageFolder(args.train, transform=eval_tf)
    test_ds = datasets.ImageFolder(args.test, transform=eval_tf)
    fit_ds.samples = [raw_train.samples[i] for i in fit_indices.indices]
    fit_ds.targets = [raw_train.targets[i] for i in fit_indices.indices]
    val_ds.samples = [raw_train.samples[i] for i in val_indices.indices]
    val_ds.targets = [raw_train.targets[i] for i in val_indices.indices]
    workers = 0  # Safe default on Windows.
    fit_loader = DataLoader(fit_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(raw_train.classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_val = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total_loss = correct = count = 0
        for images, labels in fit_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
        model.eval()
        val_correct = val_count = 0
        with torch.no_grad():
            for images, labels in val_loader:
                predictions = model(images.to(device)).argmax(1).cpu()
                val_correct += (predictions == labels).sum().item()
                val_count += labels.size(0)
        val_accuracy = val_correct / max(1, val_count)
        print(f"Epoch {epoch + 1}/{args.epochs} loss={total_loss / count:.4f} train_acc={correct / count:.3f} val_acc={val_accuracy:.3f}")
        if val_accuracy > best_val:
            best_val = val_accuracy
            torch.save({"state_dict": model.state_dict(), "classes": raw_train.classes, "image_size": size}, args.output)

    checkpoint = torch.load(args.output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    test_correct = test_count = 0
    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(1).cpu()
            test_correct += (predictions == labels).sum().item()
            test_count += labels.size(0)
    print(f"Held-out RPS test accuracy: {test_correct / max(1, test_count):.3f} ({test_correct}/{test_count})")
    print(f"Saved checkpoint to {args.output.resolve()}")


if __name__ == "__main__":
    main()
