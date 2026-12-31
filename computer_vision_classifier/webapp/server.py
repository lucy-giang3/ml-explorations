"""Serve the RPS web game and its local PyTorch inference endpoint."""
import base64
import io
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "rps_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
CLASSES: list[str] = []
IMAGE_SIZE = 224
PREPROCESS = None


def load_model() -> None:
    global MODEL, CLASSES, IMAGE_SIZE, PREPROCESS
    if not CHECKPOINT.is_file():
        print(f"No trained checkpoint found at {CHECKPOINT}. The app will start, but predictions are unavailable.")
        return
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    CLASSES = checkpoint["classes"]
    IMAGE_SIZE = int(checkpoint["image_size"])
    MODEL = models.mobilenet_v3_small(weights=None)
    MODEL.classifier[-1] = nn.Linear(MODEL.classifier[-1].in_features, len(CLASSES))
    MODEL.load_state_dict(checkpoint["state_dict"])
    MODEL.to(DEVICE).eval()
    PREPROCESS = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    print(f"Loaded RPS model ({', '.join(CLASSES)}) on {DEVICE}.")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlparse(self.path).path == "/api/status":
            self.send_json(200, {"modelLoaded": MODEL is not None, "classes": CLASSES})
            return
        if urlparse(self.path).path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/api/predict", "/api/feedback"):
            self.send_json(404, {"error": "Unknown endpoint"})
            return
        if path == "/api/predict" and (MODEL is None or PREPROCESS is None):
            self.send_json(503, {"error": "Model checkpoint is missing. Train the model first."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 5_000_000:
                raise ValueError("Image payload must be between 1 byte and 5 MB")
            payload = json.loads(self.rfile.read(length))
            encoded = payload["image"].split(",", 1)[-1]
            image_bytes = base64.b64decode(encoded, validate=True)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            if path == "/api/feedback":
                label = payload.get("label", "").lower()
                if label not in ("rock", "paper", "scissors"):
                    raise ValueError("Feedback label must be rock, paper, or scissors")
                feedback_dir = ROOT / "data" / "camera_samples" / label
                feedback_dir.mkdir(parents=True, exist_ok=True)
                destination = feedback_dir / f"webcam_{uuid4().hex}.jpg"
                image.save(destination, format="JPEG", quality=92)
                saved_count = sum(1 for file in feedback_dir.glob("*.jpg"))
                self.send_json(200, {"saved": True, "label": label, "count": saved_count})
                return

            if MODEL is None or PREPROCESS is None:
                self.send_json(503, {"error": "Model checkpoint is missing. Train the model first."})
                return
            side = int(min(image.width, image.height) * 0.78)
            if side < 1:
                raise ValueError("Image has invalid dimensions")
            left = (image.width - side) // 2
            top = (image.height - side) // 2
            image = image.crop((left, top, left + side, top + side))
            tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                probabilities = MODEL(tensor).softmax(1)[0]
            confidence, index = probabilities.max(0)
            self.send_json(200, {"label": CLASSES[index.item()], "confidence": round(confidence.item(), 4)})
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc)})
        except Exception as exc:
            self.send_json(500, {"error": f"Prediction failed: {exc}"})


def main() -> None:
    load_model()
    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"RPS game ready at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping RPS game server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
