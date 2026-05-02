"""
HOPE-EXP: XLM-RoBERTa-large fine-tuning for 6-class hope classification.

Improvements over baseline (0.9257 macro-F1 with xlm-roberta-base):
1. XLM-R-large (1024-dim, more capacity)
2. Enriched text input: prepend language tag + inject trigger_emotions as text
   (during training; at test time just lang tag)
3. 10 epochs with early stopping patience=3
4. Lower LR (1e-5) appropriate for large model
5. Class-weighted loss for imbalanced classes (Hopelessness underrepresented)
6. Gradient accumulation (effective batch 32)
7. Label smoothing 0.1

NOTE: span_annotations and trigger_emotions are NOT in the test data,
so we embed emotion keywords INTO the training text with 50% dropout
to make the model robust to their absence at test time.
"""

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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

LABELS = ["General Hope", "Hopelessness", "Not Hope", "Realistic Hope", "Sarcastic Hope", "Unrealistic Hope"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
NUM_LABELS = len(LABELS)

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


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy loss."""

    def __init__(self, class_weights=None, label_smoothing=0.0, **kwargs):
        super().__init__(**kwargs)
        self._class_weights = class_weights
        self._label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self._class_weights is not None:
            weight = torch.tensor(self._class_weights, dtype=torch.float32, device=logits.device)
        else:
            weight = None

        loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=self._label_smoothing)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    macro_f1 = f1_score(labels, preds, average="macro")
    per_class = f1_score(labels, preds, average=None, labels=list(range(NUM_LABELS)))
    result = {"macro_f1": macro_f1}
    for i, label in enumerate(LABELS):
        result[f"f1_{label}"] = per_class[i]
    return result


def build_text_train(row, drop_aux_prob=0.5):
    """Build text with optional emotion/span metadata injection."""
    title = row.get("title", "") or ""
    selftext = row.get("selftext", "") or ""
    lang = row.get("lang", "EN")

    parts = [f"[{lang}]"]

    # Inject trigger emotions as text prefix (with dropout)
    if random.random() > drop_aux_prob:
        emotions = row.get("trigger_emotions", [])
        if emotions:
            emo_str = ", ".join(emotions)
            parts.append(f"Emotions: {emo_str}.")

        # Inject span metadata
        spans = row.get("span_annotations", [])
        if spans:
            for sp in spans[:2]:  # max 2 spans
                actor = sp.get("actor", "")
                stance = sp.get("outcome_stance", "")
                parts.append(f"[{stance}/{actor}]")

    parts.append(title)
    parts.append("[SEP]")
    parts.append(selftext)

    return " ".join(parts)


def build_text_test(row):
    """Build text for test (no aux features available)."""
    title = row.get("title", "") or ""
    selftext = row.get("selftext", "") or ""
    lang = row.get("lang", "EN")
    return f"[{lang}] {title} [SEP] {selftext}"


def build_text_val(row):
    """Build text for validation: no aux features (simulate test conditions)."""
    return build_text_test(row)


def load_train_data():
    records = []
    with open(DATA_DIR / "HopeEXP_Train.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    df["label_id"] = df["primary_label"].map(LABEL2ID)
    assert df["label_id"].notna().all()
    return df, records


def load_test_data():
    records = []
    with open(DATA_DIR / "HopeEXP_Test_unlabeled.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    df["text"] = df.apply(lambda r: build_text_test(r.to_dict()), axis=1)
    return df


def train_model(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    t0 = time.time()
    df, records = load_train_data()

    # Stratified split
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["label_id"]
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    print(f"Train label dist:\n{train_df['primary_label'].value_counts()}")

    # Build texts: training gets enriched text (with 50% aux dropout), val gets plain text
    train_records = [records[i] for i in train_df.index]
    # For training, we generate texts NOW (one-shot, but the 50% dropout gives some variety)
    # For better results we could re-generate each epoch, but this is simpler
    random.seed(SEED)
    train_texts = [build_text_train(r, drop_aux_prob=args.aux_drop) for r in train_records]
    val_texts = [build_text_val(records[i]) for i in val_df.index]

    print(f"\nSample train text (enriched): {train_texts[0][:200]}...")
    print(f"Sample val text (plain): {val_texts[0][:200]}...")

    # Compute class weights
    label_counts = train_df["label_id"].value_counts().sort_index()
    total = len(train_df)
    class_weights = []
    for i in range(NUM_LABELS):
        count = label_counts.get(i, 1)
        w = total / (NUM_LABELS * count)
        class_weights.append(w)
    mean_w = sum(class_weights) / len(class_weights)
    class_weights = [w / mean_w for w in class_weights]
    print(f"\nClass weights: {dict(zip(LABELS, [round(w,3) for w in class_weights]))}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_enc = tokenizer(train_texts, truncation=True, padding="max_length",
                          max_length=args.max_length, return_tensors="pt")
    val_enc = tokenizer(val_texts, truncation=True, padding="max_length",
                        max_length=args.max_length, return_tensors="pt")

    train_dataset = HopeDataset(train_enc, train_df["label_id"].values)
    val_dataset = HopeDataset(val_enc, val_df["label_id"].values)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID,
    )

    output_dir = str(BASE / "output" / f"xlmr_large_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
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
        dataloader_num_workers=2,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights if args.use_class_weights else None,
        label_smoothing=args.label_smoothing,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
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

    # Classification report
    val_preds = trainer.predict(val_dataset)
    pred_labels = np.argmax(val_preds.predictions, axis=-1)
    print("\n=== Classification Report ===")
    report = classification_report(val_df["label_id"].values, pred_labels,
                                    target_names=LABELS, digits=4)
    print(report)

    # Log
    log_entry = {
        "experiment": "xlm-roberta-large-v2",
        "timestamp": datetime.now().isoformat(),
        "model": args.model_name,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "label_smoothing": args.label_smoothing,
        "aux_drop": args.aux_drop,
        "use_class_weights": args.use_class_weights,
        "epochs_trained": int(trainer.state.epoch),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "macro_f1": results.get("eval_macro_f1"),
        "per_class_f1": {LABELS[i]: float(f1_score(val_df["label_id"].values, pred_labels,
                         average=None, labels=list(range(NUM_LABELS)))[i]) for i in range(NUM_LABELS)},
        "elapsed_seconds": round(elapsed, 1),
        "output_dir": output_dir,
    }
    with open(RESULTS_DIR / "results.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    print(f"\nResults logged. Best model: {best_dir}")

    # Generate test predictions
    print("\n=== Generating Test Predictions ===")
    generate_test_predictions(trainer.model, tokenizer, args.max_length)

    return results, best_dir


def generate_test_predictions(model, tokenizer, max_length):
    """Generate predictions on the unlabeled test set."""
    model.eval()
    device = next(model.parameters()).device

    df = load_test_data()
    enc = tokenizer(df["text"].tolist(), truncation=True, padding="max_length",
                    max_length=max_length, return_tensors="pt")

    dataset = HopeDataset(enc)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    all_preds = []
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            all_preds.extend(preds)
            all_probs.extend(probs)

    df["primary_label"] = [ID2LABEL[p] for p in all_preds]

    # Save submission file
    out_path = RESULTS_DIR / "test_predictions_xlmr_large_v2.jsonl"
    df[["row_id", "primary_label"]].to_json(out_path, orient="records", lines=True)
    print(f"Test predictions saved to {out_path}")
    print(f"Prediction distribution:\n{df['primary_label'].value_counts()}")

    # Save detailed predictions
    out_detail = RESULTS_DIR / "test_predictions_xlmr_large_v2_detailed.jsonl"
    with open(out_detail, "w") as f:
        for i in range(len(df)):
            rec = {"row_id": int(df.iloc[i]["row_id"]), "primary_label": df.iloc[i]["primary_label"]}
            for j, label in enumerate(LABELS):
                rec[f"prob_{label}"] = round(float(all_probs[i][j]), 4)
            f.write(json.dumps(rec) + "\n")
    print(f"Detailed predictions saved to {out_detail}")


def predict_only(args):
    """Load a saved model and generate test predictions."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    generate_test_predictions(model, tokenizer, args.max_length)


def main():
    parser = argparse.ArgumentParser(description="HOPE-EXP XLM-R-large v2")
    sub = parser.add_subparsers(dest="command")

    tp = sub.add_parser("train")
    tp.add_argument("--model_name", default="xlm-roberta-large")
    tp.add_argument("--max_length", type=int, default=512)
    tp.add_argument("--batch_size", type=int, default=8)
    tp.add_argument("--grad_accum", type=int, default=4)
    tp.add_argument("--epochs", type=int, default=10)
    tp.add_argument("--lr", type=float, default=1e-5)
    tp.add_argument("--label_smoothing", type=float, default=0.1)
    tp.add_argument("--aux_drop", type=float, default=0.5,
                    help="Probability of dropping aux features from training text (0.5=half the time)")
    tp.add_argument("--patience", type=int, default=3)
    tp.add_argument("--use_class_weights", action="store_true", default=True)
    tp.add_argument("--no_class_weights", action="store_false", dest="use_class_weights")

    pp = sub.add_parser("predict")
    pp.add_argument("--model_path", required=True)
    pp.add_argument("--max_length", type=int, default=512)

    args = parser.parse_args()
    if args.command == "train":
        train_model(args)
    elif args.command == "predict":
        predict_only(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
