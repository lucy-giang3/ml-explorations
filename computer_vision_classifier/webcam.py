"""Run live RPS predictions from a centered webcam region."""
import argparse
from pathlib import Path

import cv2
import torch
from torch import nn
from torchvision import models, transforms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/rps_model.pth"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.55, help="Below this confidence display 'uncertain'")
    args = parser.parse_args()
    if not args.model.exists():
        parser.error(f"checkpoint not found: {args.model}; train a model first")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    size = checkpoint["image_size"]
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    preprocess = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")
    print("Webcam running. Center one hand inside the guide box; press Q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            side = max(1, int(min(height, width) * 0.78))
            left = max(0, (width - side) // 2)
            top = max(0, (height - side) // 2)
            right, bottom = min(width, left + side), min(height, top + side)
            roi = frame[top:bottom, left:right]
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            with torch.no_grad():
                probabilities = model(preprocess(rgb).unsqueeze(0).to(device)).softmax(1)[0]
            confidence, index = probabilities.max(0)
            label = classes[index.item()] if confidence.item() >= args.threshold else "uncertain"
            text = f"{label}  {confidence.item():.0%}"
            cv2.rectangle(frame, (left, top), (right, bottom), (80, 255, 120), 2)
            cv2.rectangle(frame, (12, 12), (390, 58), (20, 20, 20), -1)
            cv2.putText(frame, text, (24, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 120), 2)
            cv2.imshow("Gesture recognition (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
