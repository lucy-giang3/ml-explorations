"""Convert the local RPS detection dataset and selected sign letters to ImageFolder."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


LABELS = {"rock": "rock", "paper": "paper", "scissors": "scissors"}
LETTER_LABELS = {"A": "rock", "B": "paper", "V": "scissors", "C": "noise"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def square_crop(image: Image.Image, box: tuple[float, float, float, float], margin: float) -> Image.Image:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    pad_x, pad_y = width * margin, height * margin
    left, top = max(0, int(left - pad_x)), max(0, int(top - pad_y))
    right, bottom = min(image.width, int(right + pad_x)), min(image.height, int(bottom + pad_y))
    side = max(right - left, bottom - top)
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    left = max(0, int(center_x - side / 2))
    top = max(0, int(center_y - side / 2))
    right, bottom = min(image.width, left + side), min(image.height, top + side)
    # Re-anchor at the far edge when the padded square touches an image boundary.
    left, top = max(0, right - side), max(0, bottom - side)
    return image.crop((left, top, right, bottom))


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ImageOps.pad(image.convert("RGB"), (224, 224), color=(0, 0, 0)).save(path, quality=92)


def process_rps_split(source: Path, split: str, output: Path, margin: float) -> tuple[int, int]:
    candidates = [source / split / split, source / split]
    image_dir = next((path for path in candidates if path.is_dir()), None)
    if image_dir is None:
        raise FileNotFoundError(f"Could not find {split} images under {source}")
    annotation_file = image_dir / "_annotations.csv"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"Missing annotation file: {annotation_file}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with annotation_file.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("filename") and row.get("class", "").strip().lower() in LABELS:
                grouped[row["filename"]].append(row)

    image_files = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    positive_count = noise_count = 0
    for image_path in image_files:
        rows = grouped.get(image_path.name, [])
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
            if not rows:
                save_image(image, output / split / "noise" / f"rps_{image_path.stem}.jpg")
                noise_count += 1
                continue
            for object_index, row in enumerate(rows):
                label = LABELS[row["class"].strip().lower()]
                box = tuple(float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
                crop = square_crop(image, box, margin)
                save_image(crop, output / split / label / f"rps_{image_path.stem}_{object_index}.jpg")
                positive_count += 1
    return positive_count, noise_count


def process_letters(source: Path, output: Path) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for image_path in source.rglob("*"):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        # The supplied flat hand-sign files use names such as 1066_A.jpg.
        letter = image_path.stem.rsplit("_", 1)[-1].upper()
        label = LETTER_LABELS.get(letter)
        if label is None:
            continue
        with Image.open(image_path) as opened:
            save_image(opened, output / "train" / label / f"letter_{letter}_{image_path.name}")
        counts[letter] += 1
    return counts


def process_camera_samples(source: Path, output: Path) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for label in LABELS:
        label_dir = source / label
        if not label_dir.is_dir():
            continue
        for image_path in label_dir.rglob("*"):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
                side = int(min(image.width, image.height) * 0.78)
                left, top = (image.width - side) // 2, (image.height - side) // 2
                crop = image.crop((left, top, left + side, top + side))
                save_image(crop, output / "train" / label / f"camera_{image_path.name}")
            counts[label] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rps", type=Path, default=Path("data/data_rps"))
    parser.add_argument("--letters", type=Path, default=Path("data/gesture_images"))
    parser.add_argument("--feedback", type=Path, default=Path("data/camera_samples"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--box-margin", type=float, default=0.18, help="Padding around annotated hand boxes")
    args = parser.parse_args()
    if args.box_margin < 0:
        parser.error("--box-margin must be non-negative")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}; remove or rename it before regenerating")
    if not args.letters.is_dir():
        parser.error(f"letter image folder not found: {args.letters}")

    train_positive, train_noise = process_rps_split(args.rps, "train", args.output, args.box_margin)
    test_positive, test_noise = process_rps_split(args.rps, "test", args.output, args.box_margin)
    letters = process_letters(args.letters, args.output)
    camera_samples = process_camera_samples(args.feedback, args.output)
    if not all(letters.get(letter, 0) for letter in LETTER_LABELS):
        print("Warning: at least one of A, B, V, or C was not found; check the letter image filenames.")
    print(f"Prepared training RPS crops: {train_positive}; RPS background/noise: {train_noise}")
    print(f"Prepared held-out test RPS crops: {test_positive}; RPS background/noise: {test_noise}")
    print("Added sign letter images to training only: " + ", ".join(f"{letter}={letters.get(letter, 0)}" for letter in LETTER_LABELS))
    print("Added webcam examples to training only: " + ", ".join(f"{label}={camera_samples.get(label, 0)}" for label in LABELS))
    print(f"ImageFolder output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
