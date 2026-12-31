# Rock, Paper, Scissors Classifier

A computer vision project that classifies static hand poses as rock, paper, scissors, or noise. A fine-tuned MobileNetV3 Small model powers a local webcam preview and a browser game. The game runs inference on the local Python server.

## Demo

![Rock Paper Scissors game ready screen](screenshots/game-ready.png)

![Example round in the game](screenshots/game-example.png)

The screenshots are interface previews with a simulated model status and example round. No webcam footage appears in them. The live game uses the included checkpoint and requests camera permission.

## Project contents

| Path | Purpose |
| --- | --- |
| `prepare_data.py` | Crops annotated hands and prepares ImageFolder training and test directories. |
| `train.py` | Fine-tunes MobileNetV3 Small and reports held-out test accuracy. |
| `webcam.py` | Opens a desktop webcam prediction preview. |
| `webapp/` | Browser game, local inference server, and interface assets. |
| `checkpoints/rps_model.pth` | Trained model used by the demo. |
| `screenshots/` | Interface previews. |

## Setup

Use Python 3.10 or 3.11. From the project directory, create an environment and install dependencies.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the game

```powershell
python webapp/server.py
```

Open <http://127.0.0.1:8000>, turn on the camera, and allow camera access. Keep one hand inside the guide and start a round. The computer selects a random move and the first player to three wins. Camera frames are sent to the local server for inference.

For the desktop preview, run `python webcam.py`. Press Q to close it. The included checkpoint is a PyTorch file from this project. Load only checkpoints you trust.

## Training data and retraining

The source datasets and camera samples are excluded from Git. To retrain, provide an RPS detection dataset with bounding-box CSV annotations and a folder of sign-letter images using this layout.

```text
data/
  data_rps/
    train/train/   images and _annotations.csv
    test/test/     images and _annotations.csv
  gesture_images/  files such as 1066_A.jpg
```

The preprocessing script crops and pads annotated hands. Images without an RPS annotation become noise examples. It adds sign letters A, B, V, and C to training as rock, paper, scissors, and noise respectively. Confirm the source dataset terms before using or distributing images.

```powershell
python prepare_data.py
python train.py --epochs 8
```

The preparation script refuses to overwrite `data/processed`. Rename that directory before regenerating it. Training selects the checkpoint by validation accuracy and evaluates the RPS test split. The first training run may download pretrained weights.

The game can save explicitly labeled webcam frames under `data/camera_samples/` for future training. These files remain local and are added to training when preprocessing is rerun. Collect varied examples of each move before retraining.

## Limitations

The model classifies a centered crop of a static pose. Lighting, hand orientation, and background can affect predictions. Random image splits can include similar frames in training and validation. The held-out test score measures the RPS source split and may differ from webcam performance. The noise class does not cover every background or gesture.

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Dec. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.
