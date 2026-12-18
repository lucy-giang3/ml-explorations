# Spam Classification

An educational email spam classification project using the [SpamAssassin dataset](https://www.kaggle.com/datasets/ganiyuolalekan/spam-assassin-email-classification-dataset). The original teaching notebook walks through a text-only baseline; the improved notebook combines text with email metadata, tunes its model with cross-validation, and examines threshold tradeoffs.

## Project goals

- Classify email as spam (`1`) or legitimate email (ham, `0`).
- Compare the model with a majority-class baseline.
- Combine subject/body TF-IDF features with sender and receiver domains, URL counts, send time, and a documented sender-name heuristic.
- Select model settings with five-fold cross-validation, then report performance on a held-out test set.
- Explain text coefficients and show precision/recall tradeoffs at several decision thresholds.

## Project contents

| Path | Description |
| --- | --- |
| `spam_classification.ipynb` | Experiment notebook with metadata, tuning, interpretability, and threshold analysis. |
| `spam_demo.py` | Streamlit demo app for entering and scoring a mock email. |
| `model_results.md` | Saved reference metrics and findings that remain visible when notebook outputs are cleared. |
| `cv_results.csv` | Saved results for every five-fold grid-search configuration. |
| `threshold_results.csv` | Saved precision, recall, and false-positive rates at candidate thresholds. |
| `figures/` | Figures exported from the notebook (label counts, grid search comparison, confusion matrix, precision-recall curve) and embedded in the Results section. |
| `refresh_results.py` | Recomputes the result artifacts when data or model settings change. |
| `data/SpamAssasin.csv` | Dataset used. (Not included in this repository). |
| `data/` | Additional email datasets included for exploration. |

## Dataset and Reference

`SpamAssasin.csv` contains 5,809 emails and the fields `sender`, `receiver`, `date`, `subject`, `body`, `label`, and `urls`. The label counts are 4,091 ham and 1,718 spam. `urls` is a numeric URL count. The improved notebook parses send time as UTC and extracts sender and receiver domains.

The `display_local_mismatch` feature is a rough textual heuristic comparing display-name tokens with the sender address's local-part tokens. It is not a spoofing detector or trusted identity check. The collection is historical; performance on it does not establish performance on current email.

## Setup

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the listed packages:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start Jupyter and open either notebook:

```bash
python -m jupyter lab
```

Launch the interactive mock-email demo from the repository root:

```bash
streamlit run spam_demo.py
```

The first submitted email triggers the same five-fold grid search as the improved notebook; Streamlit caches the fitted model for later predictions during that app session. Users can enter sender, receiver, sent time, subject, body, and URL count, and adjust the spam decision threshold.

Recreate the saved reference results and CSV tables after changing the source data or modeling code:

```bash
python refresh_results.py
```

Run the notebook from the repository root so `data/SpamAssasin.csv` resolves. The improved notebook reserves a stratified 20% test set, performs five-fold GridSearchCV on the remaining data, and reports test accuracy, spam precision/recall, average precision, the confusion matrix, coefficient indicators, and candidate threshold metrics when run. Saved reference metrics and tuning results are documented in [model_results.md](model_results.md) and [cv_results.csv](cv_results.csv). Refresh these files if the data or modeling settings change.

## Method and findings

The improved notebook uses a `ColumnTransformer`: TF-IDF represents subject and body text; one-hot encoding handles sender and receiver domains; and scaled numeric features represent URL count, send hour, send weekday, and the display/local-part heuristic. Logistic Regression is tuned over TF-IDF feature limits, unigram/bigram ranges, regularization strength (`C`), and class weighting. The selection metric is spam average precision across five folds.

The notebook presents the full grid results and a comparison plot, then evaluates the selected pipeline once on the held-out test set. The top positive and negative text coefficients identify terms associated with spam and ham in the fitted model. The precision-recall curve and threshold table expose how lowering or raising the spam score threshold changes spam precision, spam recall, and ham false-positive rate.

Random stratified splitting does not measure future performance or generalization to unseen senders. Metadata such as sender domains can encode collection-specific patterns. For an operational system, validate on newer time-based data, review false positives carefully, select thresholds with stakeholders, and handle email content under appropriate privacy controls.


## Results

These reference results are generated by `python refresh_results.py` using the checked-in `data/SpamAssasin.csv` and the same fixed random seed, stratified split, five-fold grid, and scoring choices documented in `spam_classification_improved.ipynb`. They are saved here (and in [model_results.md](model_results.md)) so they remain available when notebook outputs are cleared.

### Evaluation setup

- Dataset: 5,809 historical SpamAssassin emails; 4,091 ham and 1,718 spam.
- Holdout: stratified 80/20 split with random state 42.
- Model selection: five-fold cross-validation on the training split.
- Selection score: spam average precision.
- Final reported decision threshold: 0.50.

![Emails by label](figures/label_distribution.png)

### Held-out test results

| Metric | Result |
| --- | ---: |
| Accuracy | 0.9854 |
| Spam precision at 0.50 | 0.9767 |
| Spam recall at 0.50 | 0.9738 |
| Spam average precision | 0.9974 |
| Best five-fold CV average precision | 0.9957 |

Selected hyperparameters:

```json
{
  "classifier__C": 2.0,
  "classifier__class_weight": null,
  "features__text__max_features": 30000,
  "features__text__ngram_range": [
    1,
    1
  ]
}
```

All 16 hyperparameter configurations and their fold-averaged scores are in [`cv_results.csv`](cv_results.csv).

![Grid search comparison](figures/grid_search_comparison.png)

The confusion matrix below shows the selected model on the held-out test set at the 0.50 threshold (8 false positives and 9 false negatives).

![Held-out test confusion matrix](figures/confusion_matrix.png)

### Threshold comparison

| threshold | spam_precision | spam_recall | ham_false_positive_rate |
| --- | --- | --- | --- |
| 0.2000 | 0.9147 | 0.9971 | 0.0391 |
| 0.3500 | 0.9551 | 0.9884 | 0.0196 |
| 0.5000 | 0.9767 | 0.9738 | 0.0098 |
| 0.6500 | 0.9847 | 0.9360 | 0.0061 |
| 0.8000 | 1.0000 | 0.8576 | 0.0000 |

Candidate threshold metrics are also available as [`threshold_results.csv`](threshold_results.csv).

![Precision-recall curve on held-out test set](figures/precision_recall_curve.png)

### Strongest text indicators

Top spam associated terms:

| term | coefficient |
| --- | --- |
| click | 4.2356 |
| free | 3.0270 |
| remove | 2.7971 |
| removed | 2.6074 |
| sightings | 2.5443 |
| email | 2.2239 |
| money | 2.0425 |
| receive | 2.0416 |
| business | 1.9172 |
| credit | 1.8834 |
| transfer | 1.8205 |
| visit | 1.7026 |
| 000 | 1.6967 |
| base64 | 1.6855 |
| wish | 1.6837 |

Top ham associated terms:

| term | coefficient |
| --- | --- |
| wrote | -2.6922 |
| users | -2.4656 |
| 2002 | -2.3887 |
| linux | -2.1777 |
| spam | -2.1067 |
| razor | -2.0543 |
| exmh | -1.6102 |
| ilug | -1.6014 |
| mailman | -1.5701 |
| org | -1.5207 |
| problem | -1.4125 |
| listinfo | -1.3751 |
| think | -1.3709 |
| redhat | -1.3340 |
| spambayes | -1.3082 |

These results describe this historical corpus and this particular holdout split; they do not guarantee performance on new email.

## Dataset and reference

The dataset is not included in this repository.

- [Kaggle: SpamAssassin](https://www.kaggle.com/datasets/ganiyuolalekan/spam-assassin-email-classification-dataset).

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Nov. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.
