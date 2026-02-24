import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertForSequenceClassification, BertTokenizer


TEXT_COLUMNS_PRIORITY: List[str] = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    # Extra fields that often help (kept as text, not encoded with sklearn)
    "location",
    "department",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]


def build_full_text(df: pd.DataFrame, text_columns: List[str]) -> pd.Series:
    existing = [c for c in text_columns if c in df.columns]
    if not existing:
        raise ValueError(f"No expected text columns found. Looked for: {text_columns}")

    tmp = df[existing].copy()
    tmp = tmp.fillna("")
    for c in existing:
        tmp[c] = tmp[c].astype(str)

    parts = []
    for c in existing:
        parts.append(c + ": " + tmp[c])

    full_text = parts[0]
    for p in parts[1:]:
        full_text = full_text + "\n" + p
    return full_text


def stratified_split(
    y: np.ndarray, val_fraction: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)

    train_idx: List[int] = []
    val_idx: List[int] = []
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_val = int(round(len(cls_idx) * val_fraction))
        n_val = max(1, min(n_val, len(cls_idx) - 1)) if len(cls_idx) >= 2 else 0
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return np.array(train_idx, dtype=int), np.array(val_idx, dtype=int)


def compute_class_weights(y_train: np.ndarray) -> torch.Tensor:
    y_train = np.asarray(y_train).astype(int)
    counts = np.bincount(y_train, minlength=2).astype(np.float64)
    total = counts.sum()
    weights = total / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


@dataclass
class EncodedSplit:
    encodings: Dict[str, torch.Tensor]
    labels: torch.Tensor


class JobDataset(Dataset):
    def __init__(self, encoded: EncodedSplit):
        self.encoded = encoded

    def __len__(self) -> int:
        return int(self.encoded.labels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encoded.encodings.items()}
        item["labels"] = self.encoded.labels[idx]
        return item


def encode_texts(
    tokenizer: BertTokenizer, texts: List[str], labels: np.ndarray, max_length: int
) -> EncodedSplit:
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    y = torch.tensor(labels.astype(int), dtype=torch.long)
    return EncodedSplit(encodings=enc, labels=y)


@torch.no_grad()
def evaluate(
    model: BertForSequenceClassification, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    model.eval()

    tp = fp = fn = 0
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

        out = model(**inputs, labels=labels)
        logits = out.logits
        loss = out.loss

        preds = torch.argmax(logits, dim=-1)
        tp += int(((preds == 1) & (labels == 1)).sum().item())
        fp += int(((preds == 1) & (labels == 0)).sum().item())
        fn += int(((preds == 0) & (labels == 1)).sum().item())

        bs = int(labels.shape[0])
        total_loss += float(loss.item()) * bs
        total_examples += bs

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    avg_loss = total_loss / max(total_examples, 1)

    return {
        "val_loss": avg_loss,
        "fake_precision": precision,
        "fake_recall": recall,
        "fake_f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BERT for Fake Job Prediction")
    parser.add_argument("--csv", default="fake_job_postings.csv", help="Dataset path")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(args.csv)
    if "fraudulent" not in df.columns:
        raise ValueError("Target column 'fraudulent' not found in CSV.")

    df = df.copy()
    df["fraudulent"] = df["fraudulent"].fillna(0).astype(int)

    df["full_text"] = build_full_text(df, TEXT_COLUMNS_PRIORITY)

    y = df["fraudulent"].to_numpy()
    train_idx, val_idx = stratified_split(y, val_fraction=args.val_fraction, seed=args.seed)

    train_texts = df.iloc[train_idx]["full_text"].tolist()
    val_texts = df.iloc[val_idx]["full_text"].tolist()
    y_train = y[train_idx]
    y_val = y[val_idx]

    print(
        f"Split sizes: train={len(train_texts)} val={len(val_texts)} | "
        f"train pos={int((y_train==1).sum())} val pos={int((y_val==1).sum())}"
    )

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=2
    )
    model.to(device)

    class_weights = compute_class_weights(y_train).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_encoded = encode_texts(tokenizer, train_texts, y_train, max_length=args.max_length)
    val_encoded = encode_texts(tokenizer, val_texts, y_val, max_length=args.max_length)

    train_loader = DataLoader(JobDataset(train_encoded), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(JobDataset(val_encoded), batch_size=args.batch_size, shuffle=False)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            bs = int(labels.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(seen, 1)
        metrics = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={metrics['val_loss']:.4f} | "
            f"fake_recall={metrics['fake_recall']:.4f} | "
            f"fake_f1={metrics['fake_f1']:.4f}"
        )

    model.save_pretrained("bert_model")
    tokenizer.save_pretrained("tokenizer")
    print("Saved model to bert_model/ and tokenizer/ (no .pkl/.joblib).")


if __name__ == "__main__":
    main()

