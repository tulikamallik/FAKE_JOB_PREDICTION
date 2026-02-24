# Fake Job Prediction

BERT-based classifier to detect fraudulent job postings. Uses **HuggingFace Transformers** (`bert-base-uncased`) with weighted cross-entropy for class imbalance.

## Setup

```bash
pip install flask torch transformers pandas
```

## Train the model

```bash
python train.py --csv fake_job_postings.csv --epochs 4 --batch-size 16
```

Saves the model to `bert_model/` and tokenizer to `tokenizer/`. Run this before using the app.

## Run the Flask app

```bash
python app.py
```

Open http://127.0.0.1:5000 and enter job details to get a Fake/Genuine prediction with confidence.

## Data

- **Dataset:** `fake_job_postings.csv`
- **Target:** `fraudulent` (0 = Genuine, 1 = Fake)
