# English–Korean Translator

The Electron interface sends translation requests to a local Python service. The service loads Qwen3-4B with the trained LoRA adapter and listens on `127.0.0.1`.

## 1. Download the adapter

Download `adapter_model.safetensors` from the [Google Drive folder](https://drive.google.com/drive/folders/1NenfCNHWZbBtxE0_dPqjKikZEgdiQD_d?usp=sharing). Place the file in `models/final_adapter/` alongside the configuration and tokenizer files already in this repository.

From the `demo` directory, verify the file with

```powershell
Get-FileHash models/final_adapter/adapter_model.safetensors -Algorithm SHA256
```

The expected SHA-256 is `72BE2016B814920055F3DD0AB0469B4A1BBDB00B439B0EDD2CAE94A178ABEF7C`.

The adapter requires the matching `Qwen/Qwen3-4B` base model. The service downloads it from Hugging Face on first launch. Allow several gigabytes of disk space and an internet connection.

## 2. Set up Python

Install Python 3.10 or newer. From the `demo` directory, create an environment and install the backend dependencies.

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

PyTorch 2.6 or newer is required. For NVIDIA GPU inference, install the PyTorch build matching your CUDA setup using the [official PyTorch selector](https://pytorch.org/get-started/locally/) before installing the requirements. A compatible `bitsandbytes` installation enables 4-bit CUDA inference. Without it, the backend uses half precision on a sufficiently large GPU or full precision on CPU. CPU inference can be slow and needs substantial RAM.

## 3. Launch Electron

Install Node.js and run the following commands from `demo`.

```powershell
npm ci
$env:PYTHON_EXECUTABLE = (Resolve-Path .venv\Scripts\python.exe).Path
npm start
```

The app prefers `.venv\Scripts\python.exe` when present. Wait for the model status to report ready, enter English text, and select Translate. The first model load may take a while.

## Configuration

Edit `settings.json` to change `model_id`, `adapter_dir`, or `max_new_tokens`. The adapter path may be absolute or relative to the demo directory. Use a base model compatible with the adapter configuration.

## Reproduce the screenshots

The screenshots in `../screenshots/` use a fixed sample translation and simulated model status. After installing the Node dependencies, run

```powershell
npx electron preview/capture.cjs
```

This renders the interface and writes the preview images. Live translations use the Python service and the downloaded adapter.

## Recorded pilot

The Kaggle pilot used 20,000 examples with 18,000 training, 1,000 validation, and 1,000 test rows. One epoch took about 3 hours 53 minutes. Evaluation on 100 test examples reported BLEU 26.69 and chrF2 46.61. Review important translations with a fluent Korean speaker. The dataset card lists CC-BY-SA-3.0. Review the dataset and base model terms before distribution.
