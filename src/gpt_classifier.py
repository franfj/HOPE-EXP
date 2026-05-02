"""
HOPE-EXP: GPT-5.4 zero-shot classifier for 3-class hope speech classification.
Labels: General Hope, Sarcastic Hope, Not Hope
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
from openai import OpenAI
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
BASE = Path("/workspace/FranRodrigo-IberLEF2026/tasks/hope-exp")
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

LABELS = ["General Hope", "Sarcastic Hope", "Not Hope"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
SEED = 42

MODEL = "gpt-5.4"
MAX_COMPLETION_TOKENS = 32
TEMPERATURE = 0.0

SYSTEM_PROMPT = """\
You are an expert annotator for hope speech analysis in social media posts.
Given a post (title + body), classify it into exactly ONE of the following categories:
- General Hope: sincerely expresses hope, optimism, or positive expectation.
- Sarcastic Hope: expresses hope in a sarcastic, ironic, or mocking way.
- Not Hope: does not express hope.

Respond with ONLY the label name, nothing else."""

USER_TEMPLATE = "Title: {title}\nBody: {selftext}\n\nLabel:"
# ---------------------------------------------------------------------------


class GPTClassifier:
    def __init__(self):
        self.client = OpenAI()
        self.model = MODEL

    def classify_one(self, title: str, selftext: str, retries: int = 3) -> str:
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": USER_TEMPLATE.format(title=title, selftext=selftext)},
                    ],
                    max_completion_tokens=MAX_COMPLETION_TOKENS,
                    temperature=TEMPERATURE,
                )
                raw = response.choices[0].message.content.strip()
                for label in LABELS:
                    if label.lower() in raw.lower():
                        return label
                return raw
            except Exception as e:
                if attempt < retries - 1:
                    wait = 2 ** (attempt + 1)
                    print(f"  Retry {attempt+1}/{retries} after error: {e}. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  Failed after {retries} attempts: {e}")
                    return "UNKNOWN"


def main():
    parser = argparse.ArgumentParser(description="HOPE-EXP GPT-5.4 Zero-shot")
    parser.add_argument("--mode", choices=["val", "test"], default="val",
                        help="val=evaluate on 20%% val split; test=predict unlabeled test set")
    args = parser.parse_args()

    assert os.environ.get("OPENAI_API_KEY"), "Set OPENAI_API_KEY environment variable"

    classifier = GPTClassifier()

    if args.mode == "val":
        df = pd.read_json(DATA_DIR / "HopeEXP_Train.jsonl", lines=True)
        df["label_id"] = df["primary_label"].map(LABEL2ID)
        _, val_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["label_id"])
        val_df = val_df.reset_index(drop=True)

        print(f"Evaluating GPT-5.4 zero-shot on {len(val_df)} validation samples...")
        t0 = time.time()
        predictions = []
        for i, row in val_df.iterrows():
            pred = classifier.classify_one(str(row["title"]), str(row["selftext"]))
            predictions.append(pred)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(val_df)} done")
        elapsed = time.time() - t0

        val_df["prediction"] = predictions
        valid_mask = val_df["prediction"].isin(LABELS)
        valid_df = val_df[valid_mask]
        print(f"\nValid predictions: {valid_mask.sum()}/{len(val_df)}")

        if len(valid_df) > 0:
            macro_f1 = f1_score(valid_df["primary_label"], valid_df["prediction"],
                                average="macro", labels=LABELS)
            print(f"Macro-F1: {macro_f1:.4f}")
            print("\n=== Classification Report ===")
            print(classification_report(valid_df["primary_label"], valid_df["prediction"],
                                        labels=LABELS, digits=4))

            # Log results
            per_class = f1_score(valid_df["primary_label"], valid_df["prediction"],
                                 average=None, labels=LABELS)
            log_entry = {
                "experiment": "gpt-5.4-zero-shot",
                "timestamp": datetime.now().isoformat(),
                "model": MODEL,
                "val_size": len(val_df),
                "valid_predictions": int(valid_mask.sum()),
                "macro_f1": float(macro_f1),
                "per_class_f1": {LABELS[i]: float(per_class[i]) for i in range(len(LABELS))},
                "elapsed_seconds": round(elapsed, 1),
            }
            with open(RESULTS_DIR / "results.jsonl", "a") as f:
                f.write(json.dumps(log_entry) + "\n")
            print(f"\nResults logged to {RESULTS_DIR / 'results.jsonl'}")

    elif args.mode == "test":
        df = pd.read_json(DATA_DIR / "HopeEXP_Test_unlabeled.jsonl", lines=True)
        print(f"Classifying {len(df)} test samples with GPT-5.4...")
        predictions = []
        for i, row in df.iterrows():
            pred = classifier.classify_one(str(row["title"]), str(row["selftext"]))
            predictions.append(pred)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(df)} done")
        df["primary_label"] = predictions
        out_path = RESULTS_DIR / "test_predictions_gpt.jsonl"
        df[["row_id", "primary_label"]].to_json(out_path, orient="records", lines=True)
        print(f"Test predictions saved to {out_path}")


if __name__ == "__main__":
    main()
