# Design, Analysis, and Reproducibility

## Project goal

MemSum explores extractive document summarization with a multi-hop key-value memory network. Given an article, it scores overlapping source chunks and returns one or more original chunks. It does not generate new sentences, so its outputs are source-grounded but may be long, redundant, or less concise than human highlights.

## Architecture and design choices

### Chunk memories

Documents are split into windows of three sentences with a stride of two by default. The overlap reduces abrupt boundary loss and creates more candidate units than non-overlapping chunks. The regular expression sentence splitter is lightweight and English-oriented; it can mishandle abbreviations, quotations, and other languages.

Each document representation is a query, and chunk representations are both keys and values. The memory network attends over candidate chunks, updates the query for multiple hops, then scores each candidate. Padding masks prevent padded memories from receiving attention or final scores.

### Feature representations

The default encoder uses normalized multi-hot bag-of-words features and builds its vocabulary from training articles only. This keeps the baseline lightweight and deterministic but discards word order and much semantic information. An optional SentenceTransformers encoder can provide dense semantic representations at the cost of model downloads, compute, and a separate dependency.

### Oracle supervision

For each article, training labels the source chunk with the greatest token overlap with the reference summary. Cross-entropy trains the model to rank that one chunk. This offers a simple target for an extractive baseline, but it is a heuristic: generic shared words can dominate overlap, ties favor the first chunk, and one chunk cannot represent summaries that need multiple pieces of evidence. The objective does not directly optimize ROUGE.

### Validation and checkpointing

Training uses a deterministic seed for Python and PyTorch and selects the checkpoint with the lowest validation cross-entropy. The current training script uses AdamW and cosine annealing. Evaluation computes mean ROUGE-1, ROUGE-2, and ROUGE-L F-measures on a separate test JSONL file. These metrics measure reference overlap and do not establish factuality, readability, or usefulness.

## Corpus snapshot

The source project contains a manifest from `abisee/cnn_dailymail`, configuration `3.0.0`, with seed 17 and a shuffle buffer of 10,000. It records:

| Split | Examples | Mean article words | Mean highlight words |
| --- | ---: | ---: | ---: |
| Train | 5,000 | 669.0 | 47.3 |
| Validation | 500 | 653.4 | 55.0 |
| Test | 500 | 653.8 | 53.4 |

The JSONL text files are not included in this finalized copy; the manifest is a data-preparation record, not a model result. The preparation script streams the original splits, applies deterministic buffered shuffling, filters very short/empty pairs, and writes the selected records. Dataset revisions, streaming order, and library versions can affect the exact subset; record these details when reproducing a run.

## Results and findings

No trained checkpoint or saved ROUGE scores were present in `ML_summary`. Model performance is therefore unreported. The project currently establishes a runnable training/evaluation pipeline and a documented subset recipe, not evidence that MemSum outperforms a baseline.

Useful next comparisons include a lead-3 baseline, the oracle chunk selected by the training overlap rule, multiple random seeds, and qualitative review of selected chunks. A multi-chunk coverage target may better match multi-sentence references. Report precision or coverage analysis only if the evaluation is implemented and recorded.

## Reproducibility

From the project root, install dependencies from `requirements.txt`, prepare the corpus with the documented limits and seed, train using the stated CLI settings, then evaluate once on `test.jsonl`. Keep validation data for checkpoint selection and test data for final reporting. The reference defaults are also in `configs/default.yaml`; CLI arguments in `train.py` define the currently active settings.

The requirements file specifies minimum versions rather than a lockfile. Exact results can vary with PyTorch, tokenizer behavior, dependency versions, hardware, and corpus stream order. Save the command line, Python and package versions, accelerator, manifest, best validation loss, checkpoint, and test metrics for each run. Checkpoints are ignored by Git because they are generated artifacts.

The included unit tests cover batched model shapes, attention masks, hop validation, and collation of variable numbers of memories. They do not measure summarization quality or guarantee that a trained model generalizes.

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Nov. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.
