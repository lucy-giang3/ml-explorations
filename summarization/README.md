# Neural Memory Summarizer (MemSum)

MemSum is an educational PyTorch project for extractive document summarization. A multi-hop key-value memory network scores overlapping chunks from an article and returns the highest-ranked original text. It does not generate paraphrases.

## Project contents

| Path | Description |
| --- | --- |
| `memsum_walkthrough.ipynb` | Clean, opt-in walkthrough for data preparation, training, evaluation, and inference. |
| `DESIGN.md` | Architecture choices, analysis, limitations, and reproducibility notes. |
| `train.py` | Training CLI with validation-loss checkpoint selection. |
| `evaluate.py` | Held-out ROUGE-1/2/L evaluation. |
| `inference.py` | Ranked extractive inference for raw text. |
| `prepare_corpus.py` | Streams CNN/DailyMail into compact JSONL splits. |
| `memsum/` | Model, chunking, vocabulary, data loading, and optional dense encoder. |
| `configs/default.yaml` | Reference training settings. |
| `tests/` | Unit tests for model shapes, masking, and variable-memory collation. |
| `data/cnn_dailymail_manifest.json` | Recorded subset counts and preparation settings. The article text is not included. |

## Method

The full document is encoded as a query. Sliding sentence windows form candidate chunks and serve as keys and values. The network performs multiple masked attention hops, refines its query, then scores each original chunk. During training, the target is the chunk with the greatest token overlap with the reference highlights. Cross-entropy trains the model to rank that chunk.

This oracle target is a simple starting point. It does not optimize ROUGE directly or model coverage across multiple chunks. See [DESIGN.md](DESIGN.md) for the design rationale and limitations.

## Data

The source corpus is CNN/DailyMail (`abisee/cnn_dailymail`, configuration `3.0.0`). The saved manifest records a deterministic subset recipe: 5,000 training examples and 500 each for validation and test, with seed 17. The JSONL article text is excluded from this project copy. Review the dataset card and terms before redistributing data or derived artifacts.

Install the optional data preparation dependency and stream the subset:

```bash
python -m pip install datasets
python prepare_corpus.py --output data/cnn_dailymail
```

The command writes `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `manifest.json` under `data/cnn_dailymail/`. Each record contains `article` and `highlights` fields. The loader also accepts `source` and `summary`.

## Install and train

Use Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --train data/cnn_dailymail/train.jsonl --valid data/cnn_dailymail/validation.jsonl --output checkpoints/memsum_best.pt
```

The default run uses 10 epochs, batch size 8, learning rate 0.0003, three hops, three-sentence chunks, stride 2, and a maximum vocabulary size of 50,000. The best validation-loss checkpoint is saved under `checkpoints/`. CPU is supported; training time depends on hardware and data size.

## Evaluate and infer

Evaluate on the held-out test split:

```bash
python evaluate.py \
  --checkpoint checkpoints/memsum_best.pt \
  --data data/cnn_dailymail/test.jsonl
```

The script reports mean ROUGE-1, ROUGE-2, and ROUGE-L F-measures for the selected chunk. To summarize a text file:

```bash
python inference.py \
  --checkpoint checkpoints/memsum_best.pt \
  --input article.txt --top-k 3
```

Optional dense sentence embeddings require `pip install sentence-transformers`; pass `--dense-model sentence-transformers/all-MiniLM-L6-v2` to `train.py`. Training and inference must use the same encoder choice.

## Results and verification status

No trained checkpoint or saved evaluation metrics were present in the source project. The manifest documents corpus counts and lengths, not model performance. Run the train and evaluation commands to generate results before making quality claims. The notebook keeps downloading, training, and evaluation behind explicit flags.

## Tests

Run the included tests with:

```bash
pytest
```

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Nov. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.

