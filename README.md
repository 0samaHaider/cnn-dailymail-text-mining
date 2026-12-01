# CNN/DailyMail: Text Classification and Summarization

Course project for **Text Mining & Search**.

This project implements and evaluates two NLP tasks on the CNN/DailyMail news dataset. For each task we build a simple baseline, compare it with a more advanced alternative, and run controlled experiments.

| Task | Baseline | Alternative |
|------|----------|-------------|
| Text classification (11 editorial categories) | TF-IDF + Logistic Regression | BERT / DistilBERT |
| Text summarization | Lead-3 (extractive) | BART (abstractive) |

The goal is not only to get the highest score. We also want to understand how preprocessing affects performance, whether advanced models are worth their extra cost, and where each approach fails.

## Dataset

- **Source:** [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail), version `3.0.0`
- **Fields:** `id`, `article`, `highlights` (human-written summary)
- **Official splits:** train 287,113 / validation 13,368 / test 11,490 (to be verified in Notebook 01)

The dataset has no category labels. Classification labels were recovered by matching article ids to the original URLs and extracting the editorial section. Only articles with reliable labels are used for supervised classification. Unlabelled articles are never assigned random categories.

Working label counts (to be re-verified in Notebook 02):

| Category | Count | Category | Count |
|----------|-------|----------|-------|
| Sports | 37,991 | Health | 9,425 |
| World | 25,077 | Politics | 7,138 |
| Technology | 14,506 | Travel | 6,599 |
| Lifestyle | 14,443 | Crime | 6,193 |
| US News | 11,481 | Business | 2,086 |
| Entertainment | 9,449 | **Total labelled** | **144,388** |

## Project status

| Stage | Description | Notebook | Status |
|-------|-------------|----------|--------|
| 0 | Project setup | - | Done |
| 1 | Dataset inspection | `01_dataset_inspection.ipynb` | In progress |
| 2 | Classification label validation | `02_label_validation.ipynb` | Not started |
| 3 | Train/validation/test preparation | `03_data_splitting.ipynb` | Not started |
| 4 | Classification baseline (TF-IDF + LR) | `04_classification_baseline.ipynb` | Not started |
| 5 | Classification preprocessing experiments | `05_classification_preprocessing.ipynb` | Not started |
| 6 | Classification alternative (BERT) | `06_classification_bert.ipynb` | Not started |
| 7 | Summarization baseline (Lead-3) | `07_summarization_lead3.ipynb` | Not started |
| 8 | Summarization alternative (BART) | `08_summarization_bart.ipynb` | Not started |
| 9 | Final comparison and error analysis | - | Not started |
| 10 | Final report and presentation | - | Not started |

## Folder structure

```
CNN-DailyMail-Project/
|-- README.md
|-- requirements.txt
|-- .gitignore
|
|-- data/
|   |-- raw/                    # Untouched dataset exports (read-only after creation)
|   |-- processed/              # Splits and cleaned data
|   |-- classification_labels/  # Recovered category labels
|
|-- notebooks/                  # One notebook per stage
|-- src/                        # Reusable code (data, classification, summarization, evaluation)
|-- results/
|   |-- classification/
|   |-- summarization/
|   |-- figures/
|-- models/                     # Saved models (not committed)
|-- reports/
|-- presentation/
```

Folders are created as the project progresses.

## Setup

**Requirements:** Python 3.10+ is recommended.

```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# Install the packages needed for Stage 1
pip install datasets pandas numpy matplotlib pyarrow jupyter
```

Further packages are installed when a stage needs them (for example `scikit-learn` and `nltk` for the baseline, `torch`, `transformers`, `evaluate` and `rouge_score` for the Transformer models). Once the environment is stable, freeze it with `pip freeze > requirements.txt`.

## Reproducing the data

The `data/` folder is **not** committed to Git because the files are large (the train CSV is over 1 GB). To regenerate it:

1. Run `notebooks/01_dataset_inspection.ipynb`. It downloads CNN/DailyMail from Hugging Face and writes the raw CSV and Parquet files for each split to `data/raw/`, plus the inspection report.
2. Run `notebooks/02_label_validation.ipynb`. It validates the recovered category labels and writes the labelled dataset to `data/classification_labels/`.

Raw files are named `cnn_dailymail_3.0.0_{train,validation,test}.csv`. Labelled files carry a version suffix (for example `cnn_dailymail_labeled_v1.csv`) so earlier versions are never silently overwritten.

## Methodology

### Evaluation

| Task | Metrics | Primary |
|------|---------|---------|
| Classification | Accuracy, Precision, Recall, F1, Weighted-F1, confusion matrix | **Macro-F1** (the labels are imbalanced) |
| Summarization | ROUGE-1, ROUGE-2, ROUGE-L, BERTScore (optional), manual inspection | ROUGE |

### Experiments

| ID | Model | Investigation |
|----|-------|---------------|
| CLS-01 | TF-IDF + Logistic Regression | Baseline performance |
| CLS-02 | + Lemmatization | Does lemmatization help? |
| CLS-03 | + Class weighting | Does it help minority classes? |
| CLS-04 | BERT / DistilBERT | Contextual classification |
| SUM-01 | Lead-3 | Baseline summarization |
| SUM-02 | Pretrained BART | Abstractive summarization |
| SUM-03 | BART, other generation settings (optional) | Effect of output length |
| SUM-04 | Fine-tuned BART (optional) | Does extra training help? |

Every experiment is logged with its model and version, data split, preprocessing, hyperparameters, random seed, metrics, runtime and observations.

### Key decisions

- **Splits:** summarization uses the official train/validation/test splits. Classification uses a new stratified 80/10/10 split of the labelled articles, unless official labelled splits can be recovered. This is documented as a new split.
- **No data leakage:** the TF-IDF vectorizer is fitted on training data only, the validation set is used to choose settings, and the test set is used once for final evaluation.
- **Preprocessing:** lemmatization, stemming and stopword removal are tested only with TF-IDF. BERT and BART receive the original text and use their own tokenizers.
- **Truncation:** for Transformer models we choose a maximum sequence length, measure how many articles are truncated, and report the percentage.
- **One change at a time:** each preprocessing experiment changes a single factor so that differences in results can be explained.

## Reproducibility

- Random seed: `42`
- Dataset: `abisee/cnn_dailymail`, version `3.0.0`
- Package versions are printed at the top of each notebook.

## License and data notice

The CNN/DailyMail dataset is subject to its own license and terms on Hugging Face. This repository contains only code and documentation, not the dataset.