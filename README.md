# CNN/DailyMail – Text Mining & Search

A Natural Language Processing (NLP) project developed for the **Text Mining & Search** course.

## Project Overview

This project explores two NLP tasks using the CNN/DailyMail news dataset:

- **Text Classification:** Classifying news articles into 11 editorial categories, such as Sports, Politics, Technology, Business, and Health.
- **Text Summarization:** Generating concise summaries of news articles while preserving their key information.

The project compares traditional machine learning approaches with pretrained Transformer models.

## Models

| Task | Baseline | Alternative |
|---|---|---|
| Text Classification | TF-IDF + Logistic Regression | BERT / DistilBERT |
| Text Summarization | Lead-3 | TextRank, BART |

## Dataset

**Source:** [CNN/DailyMail – Hugging Face](https://huggingface.co/datasets/abisee/cnn_dailymail)

**Version:** 3.0.0

The dataset contains news articles and their corresponding human-written summaries.

| Field | Description |
|---|---|
| `article` | Original news article |
| `highlights` | Reference summary |
| `id` | Article identifier |

The standard dataset does not include the editorial categories required for classification. These labels are recovered from external source information and validated separately.

## Project Structure

```text
cnn-dailymail-text-mining/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── classification_labels/
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_label_validation.ipynb
│   ├── 03_data_splitting.ipynb
│   ├── 04_classification_baseline.ipynb
│   ├── 05_classification_preprocessing.ipynb
│   ├── 06_classification_bert.ipynb
│   ├── 07_summarization_lead3.ipynb
│   └── 08_summarization_textrank.ipynb
│
├── src/
├── results/
├── models/
├── reports/
│
├── requirements.txt
└── README.md
```

Lead-3 and TextRank predictions and ROUGE-1, ROUGE-2 and ROUGE-L metrics are saved in `results/summarization/`:

- `lead3_predictions.csv`
- `lead3_metrics.csv`
- `textrank_predictions.csv`
- `textrank_metrics.csv`


## Technologies

- Python
- Jupyter Notebook
- Pandas and NumPy
- Scikit-learn
- NLTK / spaCy
- Hugging Face Transformers
- PyTorch
- Matplotlib and Seaborn

## Project Status

Lead-3 and TextRank summarization have been evaluated on all 11,490 examples in the official CNN/DailyMail test split.

---

**Course:** Text Mining & Search  
**Year:** 2026