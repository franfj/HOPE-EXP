"""Approximation of the HOPE-EXP official metric.

Reads gold and predictions in the submission format and computes:
  F1_primary       — macro F1 over the primary_label classes.
  F1_emotion       — macro F1 over the seven trigger_emotions multi-labels.
  ROUGE1_span      — instance-averaged ROUGE-1 F1 between concatenated
                     predicted spans and concatenated gold spans.
  F1_stance        — macro F1 over outcome_stance, computed only on
                     spans matched to a gold span via greedy text match.
  F1_actor         — same as F1_stance but for the actor field.
  Overall          — unweighted mean of the five.

This is an inference of the leaderboard's metric; tune your decisions on
this number but treat absolute values as approximate.
"""
import argparse, json, re
from collections import Counter
from sklearn.metrics import f1_score


EMOTIONS = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise', "Nuetral/unclear"]
STANCES = ['Desired', 'Avoided']
ACTORS = ['Self', 'World/System', 'Other', 'Unclear']


def tokenize(s):
    return re.findall(r"\w+", (s or "").lower())


def rouge1_f1(pred_spans, gold_spans):
    pred = [t for s in pred_spans for t in tokenize(s)]
    gold = [t for s in gold_spans for t in tokenize(s)]
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    pc, gc = Counter(pred), Counter(gold)
    overlap = sum((pc & gc).values())
    p = overlap / sum(pc.values())
    r = overlap / sum(gc.values())
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def match_spans(pred, gold, iou_threshold=0.4):
    """Greedy 1-to-1 matching of pred spans to gold spans by token IoU.
    Returns a list of (pred_idx, gold_idx) pairs."""
    used_g = set()
    pairs = []
    for i, p in enumerate(pred):
        pt = set(tokenize(p['span']))
        if not pt:
            continue
        best_j, best_iou = None, 0.0
        for j, g in enumerate(gold):
            if j in used_g:
                continue
            gt = set(tokenize(g['span']))
            if not gt:
                continue
            inter = len(pt & gt)
            union = len(pt | gt)
            iou = inter / union if union else 0.0
            if iou > best_iou and iou >= iou_threshold:
                best_iou, best_j = iou, j
        if best_j is not None:
            used_g.add(best_j)
            pairs.append((i, best_j))
    return pairs


def evaluate(pred_records, gold_records):
    pred_by = {r['row_id']: r for r in pred_records}
    gold_by = {r['row_id']: r for r in gold_records}
    common = sorted(set(pred_by) & set(gold_by))
    n = len(common)

    # Primary
    y_p_prim = [pred_by[i].get('primary_label', 'Not Hope') for i in common]
    y_g_prim = [gold_by[i].get('primary_label', 'Not Hope') for i in common]
    f1_primary = f1_score(y_g_prim, y_p_prim, average='macro', zero_division=0)

    # Emotion (multi-label)
    def emo_vec(lst):
        s = set(lst or [])
        return [int(e in s) for e in EMOTIONS]
    y_p_emo = [emo_vec(pred_by[i].get('trigger_emotions') or []) for i in common]
    y_g_emo = [emo_vec(gold_by[i].get('trigger_emotions') or []) for i in common]
    f1_emotion = f1_score(y_g_emo, y_p_emo, average='macro', zero_division=0)

    # ROUGE1_span — instance-averaged
    rouges = []
    for i in common:
        pred_spans = [s['span'] for s in (pred_by[i].get('span_annotations') or [])]
        gold_spans = [s['span'] for s in (gold_by[i].get('span_annotations') or [])]
        rouges.append(rouge1_f1(pred_spans, gold_spans))
    rouge_mean = sum(rouges) / max(1, len(rouges))

    # Stance / Actor over matched spans
    pred_stance, gold_stance, pred_actor, gold_actor = [], [], [], []
    for i in common:
        p = pred_by[i].get('span_annotations') or []
        g = gold_by[i].get('span_annotations') or []
        for pi, gi in match_spans(p, g):
            pred_stance.append(p[pi].get('outcome_stance', 'Desired'))
            gold_stance.append(g[gi].get('outcome_stance', 'Desired'))
            pred_actor.append(p[pi].get('actor', 'Self'))
            gold_actor.append(g[gi].get('actor', 'Self'))
    f1_stance = f1_score(gold_stance, pred_stance, labels=STANCES, average='macro', zero_division=0) if pred_stance else 0.0
    f1_actor = f1_score(gold_actor, pred_actor, labels=ACTORS, average='macro', zero_division=0) if pred_actor else 0.0

    overall = sum([f1_primary, f1_emotion, rouge_mean, f1_stance, f1_actor]) / 5.0
    return {
        'F1_primary': f1_primary,
        'F1_emotion': f1_emotion,
        'ROUGE1_span': rouge_mean,
        'F1_stance': f1_stance,
        'F1_actor': f1_actor,
        'Overall': overall,
        'matched_spans': len(pred_stance),
        'instances': n,
    }


def load(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', required=True)
    ap.add_argument('--pred', required=True)
    args = ap.parse_args()
    g = load(args.gold)
    p = load(args.pred)
    res = evaluate(p, g)
    for k, v in res.items():
        if isinstance(v, float):
            print(f"  {k:20} {v:.4f}")
        else:
            print(f"  {k:20} {v}")


if __name__ == '__main__':
    main()
