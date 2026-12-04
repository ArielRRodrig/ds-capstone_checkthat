# Detecting check-worthy claims in COVID-19 tweets — CheckThat! 2022, Task 1A (English)

**About this repository:** This was a three-person data science bootcamp capstone. This repository is my independent publication of my own contribution; it does not include my teammates' work and is not the official team repository.

Given a tweet about COVID-19, predict whether it contains a claim
**worth fact-checking**. The task comes from the [CLEF-2022 CheckThat! Lab, Task 1A](https://ceur-ws.org/Vol-3180/paper-28.pdf)
(Nakov et al., 2022). It is a binary, imbalanced problem (≈ 21 % positive), and the official metric is the
**F1 score of the positive class**.

**Result.** The final model is a logistic regression on frozen `twitter-roberta` sentence embeddings, with a
decision threshold tuned on `dev_test`. It reaches **F1 = 0.618 on the gold test set**:
- about 2.4 × the official random baseline (0.253);
- about 4th of 14 entries on the official English leaderboard;
- 0.08 below the winning system (0.698, a fine-tuned RoBERTa-large).

Eleven alternatives were tested and none beat it beyond noise: neural networks, CNNs, three data-augmentation
routes, and few-shot fine-tuning of the encoder.

![Every approach vs. the official reference points](images/results_overview.png)

## Data

The project uses the official English splits of [CheckThat! 2022 Task 1A](https://gitlab.com/checkthat_lab/clef2022-checkthat-lab/clef2022-checkthat-lab) (folder `task1/data/subtasks-english/`).
They are not versioned in this repo. Download them into `data/` once with `make data`, or run `python -m modeling.download_data`:

| split | tweets | check-worthy | role in this project |
|---|---|---|---|
| `train` | 2 122 | 447 | fit models; hyperparameters by cross-validation |
| `dev` | 195 | 44 | reported only |
| `dev_test` | 574 | 129 | **selection**: every choice between configurations and the decision threshold |
| `test_gold` | 149 | 39 | **reported once**, never used to choose anything |

**Evaluation protocol.**
- Every fitted transform (PCA, scaler, vectoriser) is fitted on training rows only, inside a scikit-learn `Pipeline`.
- Stochastic models report mean ± sd over 3–5 seeds. Deterministic ones report a bootstrap 95 % CI.
- With only 39 positives, the gold F1 has a CI of about ±0.11, so differences of a few points are not resolvable.

## Approaches and results

Positive-class F1. Values with ± are mean ± sd over seeds. Full details are in
[`notebooks/01_SUMMARY_task1A_all_approaches.ipynb`](notebooks/01_SUMMARY_task1A_all_approaches.ipynb).

| approach | notebook | dev_test F1 | gold F1 |
|---|---|---|---|
| **LogReg on twitter-roberta embeddings, threshold 0.541 (final)** | [03](notebooks/03_LogReg_embeddings_FINAL.ipynb) | **0.632** | **0.618** |
| LogReg on twitter-roberta embeddings, threshold 0.5 | [03](notebooks/03_LogReg_embeddings_FINAL.ipynb) | 0.608 | 0.589 |
| MLP on embeddings + TF-IDF/SVD | [04](notebooks/04_ANN_embeddings_tfidf.ipynb) | 0.609 ± 0.023 | 0.548 ± 0.017 |
| MLP on embeddings only | [05](notebooks/05_ANN_embeddings_only.ipynb) | 0.606 ± 0.045 | 0.575 ± 0.019 |
| MLP + translated Dutch data (best translation route) | [09](notebooks/09_Augmentation_multilingual_translated.ipynb) | 0.597 ± 0.024 | 0.542 ± 0.018 |
| Multilingual encoder + original Bulgarian data | [10](notebooks/10_Multilingual_encoder.ipynb) | 0.595 ± 0.014 | 0.551 ± 0.017 |
| MLP + back-translation (EN→FR→EN) | [08](notebooks/08_Augmentation_backtranslation.ipynb) | 0.590 ± 0.019 | 0.551 ± 0.051 |
| SetFit-style few-shot fine-tuning (32+32 shots) | [02](notebooks/02_SetFit_fewshot_finetuning.ipynb) | 0.534 ± 0.020 | 0.469 ± 0.028 |
| 1-D CNN, GloVe-Wiki frozen (best CNN) | [07](notebooks/07_CNN_pretrained_glove.ipynb) | 0.449 ± 0.016 | 0.385 ± 0.023 |
| 1-D CNN, embeddings learned from scratch | [06](notebooks/06_CNN_from_scratch.ipynb) | 0.446 ± 0.031 | 0.422 ± 0.034 |
| MLP + all 5 translated languages | [09](notebooks/09_Augmentation_multilingual_translated.ipynb) | 0.419 ± 0.032 | 0.449 ± 0.058 |
| *baseline: n-gram TF-IDF + linear SVC (task repo)* | 01 | 0.371 | 0.346 |
| *baseline: random (task repo)* | 01 | 0.225 | 0.260 |

**Main findings**
- **The representation limits performance, not the classifier.** A linear model, an MLP and few-shot encoder
  fine-tuning all reach about 0.61–0.63 F1 from the same frozen embeddings. The simplest one is kept: it is
  deterministic, trains in seconds, and has a single, interpretable threshold.
- **Augmentation did not help a frozen encoder.** Back-translated paraphrases are nearly identical to their
  source in embedding space. Machine-translated tweets are linearly separable from native English (AUC ≈ 0.96–0.99),
  so the model learns "translationese".
- **CNNs with global max-pooling underperform** mean-pooled word vectors by about 0.09 F1. Check-worthiness depends on
  the whole assertion, not on the presence of a single phrase.

**Operating point.** The final model reaches P ≈ 0.45 and R ≈ 0.97 on gold. It catches almost every check-worthy
tweet, at about one false alarm per true positive. That is a deliberate triage setting, and the threshold can be
moved to trade recall for precision.

## Repository structure

```
data/                         CT22 English Task 1A splits (TSV, downloaded by `make data`, not versioned)
modeling/                     final-model package
  config.py                   paths, experiment name, encoder, best hyperparameters, secrets
  feature_engineering.py      tweet cleaning, split loading, sentence embeddings
  metrics.py                  positive-class F1, bootstrap CI, threshold tuning
  baselines.py                official baselines (majority, random, TF-IDF + SVC)
  tracking.py                 MLflow helpers shared by all scripts
  train.py                    train + evaluate + log + save the final model
  log_experiments.py          log the alternative approaches and baselines to MLflow
  predict.py                  score new tweets from a CSV/TSV
  download_data.py            fetch the official splits into data/
models/                       saved model (created by train.py, not versioned)
notebooks/                    01 summary · 02–10 experiments · archive/ earlier versions
reports/approach_results.csv  results of every approach (single source of truth)
tests/                        pytest tests
```

## Setup

Requirements: [pyenv](https://github.com/pyenv/pyenv) with Python 3.14.10.

```bash
make setup                  # creates .venv and installs requirements_dev.txt
make data                   # downloads the four CT22 English 1A splits into data/
source .venv/bin/activate
```

`requirements.txt` holds only what the final pipeline needs (torch, sentence-transformers, scikit-learn, MLflow).
`requirements_dev.txt` adds Jupyter, plotting and test tools.

The deep-learning notebooks did not run in this environment, so their outputs are kept as recorded:
- `02` ran on Kaggle.
- `04`–`10` ran locally in an earlier Python 3.11 environment with TensorFlow/Keras, MarianMT and gensim.

**Secrets** (both files are gitignored):

```bash
echo "HF_TOKEN=hf_..." > .env                  # optional Hugging Face token (higher download rate limits)
echo http://127.0.0.1:5001/ > .mlflow_uri      # or: export MLFLOW_URI=http://127.0.0.1:5001/
```

> On macOS, port 5000 is taken by the AirPlay Receiver, so MLflow runs on port 5001 here.

## Usage

```bash
# 1. start the MLflow tracking server (in a separate terminal)
mlflow server --host 127.0.0.1 --port 5001 \
    --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts

# 2. train the final model: encodes ~3 000 tweets (≈ 1 min on an M-series MacBook), logs to MLflow,
#    saves models/logreg_claimclassifier.joblib + models/model_meta.json
python -m modeling.train            # add --search to redo the 6-fold hyperparameter search

# 3. log the alternative approaches and the official baselines to MLflow
python -m modeling.log_experiments

# 4. score tweets (prints F1 if a label column is given)
python -m modeling.predict --input data/CT22_english_1A_checkworthy_test_gold.tsv --label-col class_label
python -m modeling.predict --input my_tweets.csv --text-col text --output my_tweets_scored.csv

# tests
pytest
```

The first run downloads the `cardiffnlp/twitter-roberta-base-2022-154m` encoder (≈ 500 MB).

## Experiment tracking

All approaches are logged to a single MLflow experiment, `checkthat2022-task1a`, under shared metric names
(`dev_test_f1`, `gold_f1`, plus `_sd` / `_ci_low` / `_ci_high`). This lets the MLflow compare view rank them side by side.

| tag | values | meaning |
|---|---|---|
| `source` | `trained` | the final model, trained by `modeling.train` (params, metrics, model artifact) |
| | `recorded` | results of notebooks 02 and 04–10, logged from `reports/approach_results.csv` with the notebook attached |
| | `baseline` | official baselines, computed by `modeling.log_experiments` |
| `ran_on` | `local`, `local-py311`, `kaggle` | where the numbers were produced |
| `family` | `logreg`, `ann`, `cnn`, `setfit`, `augmentation`, `baseline` | model family |
| `final` | `true` | the chosen model |

Recorded runs store the aggregate results (mean ± sd over seeds), not per-seed runs or model files, because those
models were not saved. After re-running one of those notebooks, update its row in `reports/approach_results.csv`
and run `python -m modeling.log_experiments` again. Logging is idempotent: it replaces earlier runs rather than
duplicating them.

## References

- Nakov, P. et al. (2022). *Overview of the CLEF-2022 CheckThat! Lab Task 1 on Identifying Relevant Claims in Tweets.*
  CEUR-WS Vol-3180. https://ceur-ws.org/Vol-3180/paper-28.pdf
- Loureiro, D. et al. (2022). *TimeLMs: Diachronic Language Models from Twitter* — the `twitter-roberta-base-2022-154m` encoder.
- Rahman et al. (2024), *Heliyon*: CNN for tweet classification — the architecture reproduced in notebooks 06–07.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11295851/
- Tunstall, L. et al. (2022). *Efficient Few-Shot Learning Without Prompts* (SetFit). https://arxiv.org/abs/2209.11055

## Development notes

### Merge conflicts in Jupyter notebooks

Notebooks are stored as JSON, so merge conflicts in `.ipynb` files are hard to resolve by hand. This project uses
**nbdime** (included in `requirements_dev.txt`):

```bash
nbdime config-git --enable   # once, after setting up the environment
nbdime mergetool             # when a conflict occurs; then git add <notebook>.ipynb and commit
```
