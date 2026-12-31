# Design, Results, and Reproducibility

## Goal and scope

This experiment adapts Qwen3 for English-to-Korean translation using a small pilot before attempting the full parallel corpus. The goal is to validate the data path, memory-conscious fine-tuning setup, and basic translation quality. It is a prototype study, not a production translation benchmark.

## Design choices

### Data and splits

The notebook uses the Hugging Face `lemon-mint/korean_english_parallel_wiki_augmented_v1` corpus. It selects the aligned English and Korean fields, removes rows with empty text, and retains the optional score for inspection without assuming its meaning or filtering on it. A 20,000-row pilot limits the cost of early experiments. A fixed-seed row-level split allocates 18,000 rows to training, 1,000 to validation, and 1,000 to test. Validation is used during training; test examples are reserved for final evaluation.

The dataset contains Wikipedia-style passages. If passages from one article occur in multiple splits, row-level splitting can make test results optimistic. Grouping by article would be stronger if reliable article identifiers are available.

### Model and training

The default is `Qwen/Qwen3-4B`, formatted with its chat template to ask for a Korean translation and return only the translated text. QLoRA loads frozen base weights in 4-bit NF4 and trains small LoRA adapters, reducing training memory compared with full fine-tuning. Gradient checkpointing, a short sequence limit, and micro-batch size of one further constrain memory. Training is disabled until explicitly enabled in the notebook.

The demo adapter configuration targets `Qwen/Qwen3-4B` and uses LoRA. Download the weights using the [project README](README.md#download-the-demo-adapter) and place them in `demo/models/final_adapter/` with the tokenizer files. The base model is fetched on first inference.

## Recorded pilot results

The local notebook output and demo notes document one epoch over 18,000 training rows and 1,000 validation rows (2,249 optimizer steps). The run took about 3 hours 53 minutes. Final validation loss was 0.4564 and mean token accuracy was about 0.870. Token accuracy measures next-token prediction and should not be read as the percentage of translations that are correct.

On a deterministic sample of 100 held-out test examples:

| Metric | Result |
| --- | ---: |
| BLEU | 26.69 |
| chrF2 | 46.61 |

The notebook's displayed examples were generally understandable, but included wording and proper-name errors. BLEU and chrF compare generated text with references; they can penalize valid alternative translations and do not measure factual preservation or fluency by themselves. The sample is small and the corpus domain is Wikipedia. Bilingual human review and evaluation on representative application text are needed before making quality claims.

## Findings and limitations

- The pilot completed the training and evaluation workflow. The Electron prototype uses a separately distributed adapter targeting the same base model.
- The validation metrics indicate learning on the pilot, but one epoch and token-level accuracy do not establish translation quality.
- Automatic scores from 100 examples have substantial sampling uncertainty and should not be compared across runs unless the same test examples and evaluation settings are used.
- A random row split may place related passages in train and test. The benchmark may not reflect performance on new articles, conversational text, or other domains.
- No bilingual human rating, base-model comparison, multi-seed run, or statistical uncertainty estimate was recorded. The results therefore do not show whether fine-tuning improved over the base model or whether small score differences are meaningful.
- Runtime depends on GPU, software versions, sequence lengths, and checkpoint settings. The recorded 3h53m is a single run, not a general runtime guarantee.
- The dataset page lists CC-BY-SA-3.0. Review its terms and the base model's license before distributing data, adapter weights, or an application.

## Reproducibility

The notebook uses a fixed seed for sampling/splitting and for selecting up to 100 test examples. To reproduce the documented pilot, retain the 20,000-row setting, the same dataset revision, model identifier, split logic, training configuration, evaluation sample, and decoding settings. The notebook does not pin all Python dependencies or an immutable model/dataset revision, so exact numerical reproduction is not guaranteed. Record the accelerator, package versions, dataset revision, model revision, and final training settings with future runs.

The source dataset and base model are downloaded when the notebook or demo runs and are not stored here. The tokenizer and adapter configuration are in the demo folder. Download the adapter weights from the link in the [README](README.md#download-the-demo-adapter) and verify their SHA-256. Git excludes model weights and checkpoints. Load the adapter with the matching `MODEL_ID`.

For a stronger follow-up evaluation, use an article-aware split if identifiers are available, compare the untuned base model against the adapter on the same held-out sample, expand the test set, add fluent Korean human review, and report performance by text type and error category.

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Nov. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.


