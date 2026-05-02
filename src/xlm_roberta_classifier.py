"""
HOPE-EXP: XLM-RoBERTa-base fine-tuning for 3-class hope speech classification.
Labels: General Hope, Sarcastic Hope, Not Hope
Input: title + selftext concatenated
Metric: macro-F1
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
BASE = Path("/workspace/FranRodrigo-IberLEF2026/tasks/hope-exp")
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

LABELS = ["General Hope", "Sarcastic Hope", "Not Hope"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

SEED = 42
# ---------------------------------------------------------------------------

class HopeDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    macro_f1 = f1_score(labels, preds, average="macro")
    per_class = f1_score(labels, preds, average=None, labels=list(range(len(LABELS))))
    result = {"macro_f1": macro_f1}
    for i, label in enumerate(LABELS):
        result[f"f1_{label}"] = per_class[i]
    return result


def load_train_data():
    df = pd.read_json(DATA_DIR / "HopeEXP_Train.jsonl", lines=True)
    df["text"] = df["title"].fillna("") + " [SEP] " + df["selftext"].fillna("")
    df["label_id"] = df["primary_label"].map(LABEL2ID)
    assert df["label_id"].notna().all(), f"Unknown labels: {df[df['label_id'].isna()]['primary_label'].unique()}"
    return df


def load_test_data():
    df = pd.read_json(DATA_DIR / "HopeEXP_Test_unlabeled.jsonl", lines=True)
    df["text"] = df["title"].fillna("") + " [SEP] " + df["selftext"].fillna("")
    return df


def train_model(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    t0 = time.time()
    df = load_train_data()

    # 80/20 stratified split
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["label_id"]
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    print(f"Train label dist:\n{train_df['primary_label'].value_counts()}")
    print(f"Val label dist:\n{val_df['primary_label'].value_counts()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_enc = tokenizer(train_df["text"].tolist(), truncation=True, padding="max_length",
                          max_length=args.max_length, return_tensors="pt")
    val_enc = tokenizer(val_df["text"].tolist(), truncation=True, padding="max_length",
                        max_length=args.max_length, return_tensors="pt")

    train_dataset = HopeDataset(train_enc, train_df["label_id"].values)
    val_dataset = HopeDataset(val_enc, val_df["label_id"].values)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    output_dir = str(BASE / "output" / f"xlmr_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        logging_steps=50,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    elapsed = time.time() - t0

    # Save best model
    best_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    # Evaluate
    results = trainer.evaluate()
    print("\n=== Validation Results ===")
    print(json.dumps(results, indent=2))

    # Detailed classification report
    val_preds = trainer.predict(val_dataset)
    pred_labels = np.argmax(val_preds.predictions, axis=-1)
    print("\n=== Classification Report ===")
    report = classification_report(val_df["label_id"].values, pred_labels,
                                    target_names=LABELS, digits=4)
    print(report)

    # Log to results.jsonl
    log_entry = {
        "experiment": "xlm-roberta-base",
        "timestamp": datetime.now().isoformat(),
        "model": args.model_name,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs_trained": int(trainer.state.epoch),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "macro_f1": results.get("eval_macro_f1", results.get("macro_f1")),
        "per_class_f1": {LABELS[i]: float(f1_score(val_df["label_id"].values, pred_labels,
                         average=None, labels=list(range(len(LABELS))))[i]) for i in range(len(LABELS))},
        "elapsed_seconds": round(elapsed, 1),
        "output_dir": output_dir,
    }
    with open(RESULTS_DIR / "results.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    print(f"\nResults logged to {RESULTS_DIR / 'results.jsonl'}")

    return results, best_dir


def predict_test(args):
    """Generate predictions on the unlabeled test set."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    df = load_test_data()
    enc = tokenizer(df["text"].tolist(), truncation=True, padding="max_length",
                    max_length=args.max_length, return_tensors="pt")

    dataset = HopeDataset(enc)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)

    df["primary_label"] = [ID2LABEL[p] for p in all_preds]
    out_path = RESULTS_DIR / "test_predictions_xlmr.jsonl"
    df[["row_id", "primary_label"]].to_json(out_path, orient="records", lines=True)
    print(f"Test predictions saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="HOPE-EXP XLM-RoBERTa Classifier")
    sub = parser.add_subparsers(dest="command")

    tp = sub.add_parser("train")
    tp.add_argument("--model_name", default="xlm-roberta-base")
    tp.add_argument("--max_length", type=int, default=512)
    tp.add_argument("--batch_size", type=int, default=16)
    tp.add_argument("--epochs", type=int, default=10)
    tp.add_argument("--lr", type=float, default=2e-5)

    pp = sub.add_parser("predict")
    pp.add_argument("--model_path", required=True)
    pp.add_argument("--max_length", type=int, default=512)

    args = parser.parse_args()
    if args.command == "train":
        train_model(args)
    elif args.command == "predict":
        predict_test(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
