# English–Korean Translation with Qwen3 QLoRA

An educational fine-tuning project for English-to-Korean translation. The notebook prepares a parallel corpus, formats examples for Qwen3, trains LoRA adapters over a 4-bit base model, and evaluates held-out translations. The Electron demo provides a local translation interface.

## Demo screenshots

![Translator with English source text](screenshots/translator-ready.png)

![Translator with example Korean output](screenshots/translator-example.png)

The screenshots use the demo interface with a fixed example translation and a simulated ready status. They show the interface layout without loading the model. Run the demo with the downloaded adapter to generate translations locally.

## Project contents

| Path | Description |
| --- | --- |
| `english_korean_qlora.ipynb` | Data preparation, QLoRA training, evaluation, and adapter saving. |
| `DESIGN.md` | Design choices, recorded pilot results, interpretation, and reproducibility notes. |
| `demo/` | Electron interface, Python inference service, settings, and tokenizer files. |
| `screenshots/` | Interface previews used in this README. |

## Dataset and model

The notebook uses the Hugging Face dataset [`lemon-mint/korean_english_parallel_wiki_augmented_v1`](https://huggingface.co/datasets/lemon-mint/korean_english_parallel_wiki_augmented_v1). It provides English and Korean parallel text and an optional score field. The notebook starts with a 20,000-row pilot. The dataset page lists CC-BY-SA-3.0. Review its attribution and share-alike terms before redistributing data or derived models.

The default base model is `Qwen/Qwen3-4B`. Training uses 4-bit NF4 quantization and LoRA adapters. The base model and corpus are downloaded at runtime.

## Download the demo adapter

The trained adapter weights exceed GitHub's regular file size limit and are excluded from Git. Download `adapter_model.safetensors` from the [Google Drive folder](https://drive.google.com/drive/folders/1NenfCNHWZbBtxE0_dPqjKikZEgdiQD_d?usp=sharing) and place it at

```text
demo/models/final_adapter/adapter_model.safetensors
```

Keep the repository's `adapter_config.json`, `tokenizer_config.json`, `tokenizer.json`, and `chat_template.jinja` in the same folder. The SHA-256 of the local reference weights is

```text
72BE2016B814920055F3DD0AB0469B4A1BBDB00B439B0EDD2CAE94A178ABEF7C
```

On Windows, verify the download from the project directory with

```powershell
Get-FileHash demo/models/final_adapter/adapter_model.safetensors -Algorithm SHA256
```

## Run the Electron demo

Install Node.js, Python 3.10 or newer, and the adapter above. Follow [demo setup](demo/README.md) to install the Python dependencies and launch Electron. The first launch downloads the several-gigabyte Qwen3-4B base model from Hugging Face. GPU inference is recommended. CPU inference needs substantial RAM and can be slow.

## Run the notebook

Use a Linux or cloud notebook environment with a compatible CUDA GPU, internet access, and enough disk space for model downloads and checkpoints. Run the notebook from the top and set `RUN_TRAINING = True` after checking the environment. Set `MAX_EXAMPLES = None` to use the roughly 503,000-row corpus, which requires considerably more compute and memory.

The notebook checks for and installs missing training packages. Record the package versions, accelerator, and dataset and model revisions for future runs.

## Results at a glance

The recorded pilot used 18,000 training, 1,000 validation, and 1,000 test rows. One epoch took about 3 hours 53 minutes. Final validation loss was 0.4564 and mean token accuracy was about 87%. Token accuracy measures next-token prediction. On 100 held-out examples, BLEU was 26.69 and chrF2 was 46.61. Examples included wording and proper-name errors. See [DESIGN.md](DESIGN.md) for interpretation and limitations.

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Dec. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.
