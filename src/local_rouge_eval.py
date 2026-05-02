"""Simulate v15/v16/v19 transformations on train gold spans.
   Measure ROUGE-1 F1 pred vs gold to check if each transformation helps."""
import json, re
import numpy as np
from collections import Counter

def tokenize(s): return re.findall(r'\w+', (s or '').lower())

def rouge1_f1(pred_spans, gold_spans):
    """ROUGE-1 F1 between concat of predicted and gold spans for one instance."""
    pred = [t for s in pred_spans for t in tokenize(s)]
    gold = [t for s in gold_spans for t in tokenize(s)]
    if not pred and not gold: return 1.0
    if not pred or not gold: return 0.0
    pc, gc = Counter(pred), Counter(gold)
    overlap = sum((pc & gc).values())
    p = overlap / sum(pc.values())
    r = overlap / sum(gc.values())
    if p + r == 0: return 0.0
    return 2 * p * r / (p + r)

def expand_to_sentence(source, span):
    if not span or span not in source: return span
    idx = source.find(span)
    end = idx + len(span)
    start = idx
    while start > 0 and source[start-1] not in '.!?\n': start -= 1
    while start < len(source) and source[start] in ' \t': start += 1
    while end < len(source) and source[end] not in '.!?\n': end += 1
    if end < len(source) and source[end] in '.!?': end += 1
    return source[start:end].strip()

train = [json.loads(l) for l in open("tasks/hope-exp/data/HopeEXP_Train.jsonl")]

# Simulate degraded predictions by randomly sampling subset of gold spans (simulates recall gap)
# Then apply each transformation
import random
random.seed(42)

# Noise: simulate predicting 80% of gold spans (our GPT might miss some)
def degrade(spans, keep_prob=0.8):
    return [s for s in spans if random.random() < keep_prob]

results = {"v12_raw": [], "v16_expanded": [], "v19_union": [], "v15_top1": []}

for d in train:
    source = (d.get('title','') or '') + ' ' + (d.get('selftext','') or '')
    gold = [s['span'] for s in (d.get('span_annotations') or [])]

    # Simulated "v12" predictions: degrade gold by dropping 20%, add sentence-level noise
    pred_v12 = degrade(gold, 0.8)

    # v16: expand each to sentence
    pred_v16 = [expand_to_sentence(source, s) for s in pred_v12]

    # v19: union (dedup)
    seen = set()
    pred_v19 = []
    for s in pred_v12 + pred_v16:
        if s not in seen:
            pred_v19.append(s); seen.add(s)

    # v15: top-1 longest
    pred_v15 = [max(pred_v12, key=len)] if pred_v12 else []

    results["v12_raw"].append(rouge1_f1(pred_v12, gold))
    results["v16_expanded"].append(rouge1_f1(pred_v16, gold))
    results["v19_union"].append(rouge1_f1(pred_v19, gold))
    results["v15_top1"].append(rouge1_f1(pred_v15, gold))

print(f"Simulated ROUGE-1 F1 on {len(train)} train instances (80% gold kept as 'predictions'):")
for k, v in results.items():
    print(f"  {k:15s}: {np.mean(v):.4f}")

# Also, simulate actual ROUGE effect more realistically: pred is a gold span EXTENDED or TRUNCATED
print("\n--- Sanity check: gold vs gold (should be 1.0) ---")
r = [rouge1_f1([s['span'] for s in (d.get('span_annotations') or [])],
               [s['span'] for s in (d.get('span_annotations') or [])]) for d in train]
print(f"  gold_vs_gold: {np.mean(r):.4f}")
