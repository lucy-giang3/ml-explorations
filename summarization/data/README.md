# MemSum corpus

Run `prepare_corpus.py` from the repository root to stream a reproducible
subset of CNN/DailyMail into `data/cnn_dailymail/{train,validation,test}.jsonl`.
The defaults are 5,000 training examples and 500 each for validation and test,
which are practical for an initial project run. Raise the limits to use more of
the original benchmark. The script uses the dataset's provided split boundaries,
shuffles each split stream with a deterministic seed, keeps article/highlight pairs together, and
records counts and mean lengths in `manifest.json`.

```bash
python -m pip install datasets
python prepare_corpus.py --output data/cnn_dailymail
python train.py --train data/cnn_dailymail/train.jsonl \
  --valid data/cnn_dailymail/validation.jsonl --output checkpoints/cnn_memsum.pt
python evaluate.py --checkpoint checkpoints/cnn_memsum.pt \
  --data data/cnn_dailymail/test.jsonl
```

This creates the corpus locally; the dataset itself is not checked into source
control. Review and comply with the dataset card's terms and attribution before
redistributing derived files. For a tiny local smoke corpus, make a JSONL file
with `{"source": "...", "summary": "..."}` records instead.
