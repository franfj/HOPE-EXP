"""Predict emotions for HOPE-EXP test with trained XLM-R-large, merge into v11 to build v12."""
import json, torch, numpy as np, os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEVICE = torch.device("cuda")
EMOTIONS = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise', 'Nuetral/unclear']

MODEL_DIR = "tasks/hope-exp/experiments/emotion_model_large"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()

# Load thresholds
with open(f"{MODEL_DIR}/thresholds.json") as f:
    cfg = json.load(f)
thresholds = np.array(cfg["thresholds"], dtype=float)
print(f"Thresholds: {dict(zip(EMOTIONS, thresholds))}")

# Load test (unlabeled) and v11 submission
test = [json.loads(l) for l in open("tasks/hope-exp/data/HopeEXP_Test_unlabeled.jsonl")]
v11 = [json.loads(l) for l in open("tasks/hope-exp/results/submission_v11_large.jsonl")]
print(f"Test: {len(test)}, v11: {len(v11)}")

# Build row_id -> test data
test_by_id = {d.get("row_id", i): d for i, d in enumerate(test)}
v11_by_id = {d["row_id"]: d for d in v11}

# Predict emotions per test row, using primary_label from v11 as signal
predictions = {}
batch_size = 16
rows = list(v11)
for i in range(0, len(rows), batch_size):
    batch = rows[i:i+batch_size]
    inputs = []
    for r in batch:
        t = test_by_id.get(r["row_id"], {})
        text = (t.get("title","") + " " + t.get("selftext",""))[:500]
        primary = r.get("primary_label", "Generalized Hope")
        inputs.append(f"Hope: {primary} | {text}")
    enc = tok(inputs, max_length=384, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.sigmoid(logits).cpu().numpy()
    for r, p in zip(batch, probs):
        preds = [EMOTIONS[j] for j in range(len(EMOTIONS)) if p[j] >= thresholds[j]]
        if not preds:
            preds = [EMOTIONS[int(np.argmax(p))]]
        predictions[r["row_id"]] = preds
    if (i//batch_size) % 20 == 0:
        print(f"  {i+len(batch)}/{len(rows)}")

# Build v12 by replacing trigger_emotions in v11
with open("tasks/hope-exp/results/submission_v12_emotion_clf.jsonl", "w") as f:
    for r in v11:
        r = dict(r)
        r["trigger_emotions"] = predictions.get(r["row_id"], r["trigger_emotions"])
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Stats
from collections import Counter
flat = [e for preds in predictions.values() for e in preds]
print(f"\nEmotion distribution (v12, {len(predictions)} instances):")
for e, c in Counter(flat).most_common():
    print(f"  {e}: {c}")

# Diff vs v11
diff_count = sum(1 for r in v11 if set(r["trigger_emotions"]) != set(predictions.get(r["row_id"], [])))
print(f"\nRows where emotions differ from v11: {diff_count}/{len(v11)} ({diff_count/len(v11)*100:.1f}%)")

print("\n✓ saved submission_v12_emotion_clf.jsonl")
