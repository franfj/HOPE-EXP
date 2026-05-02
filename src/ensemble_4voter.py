"""v25 — Embedding-based KNN + dynamic few-shot for trigger_emotions.

Pipeline:
  1. Embed all train + test posts with text-embedding-3-small.
  2. For each test post, find K=5 nearest train neighbors by cosine similarity.
  3. KNN classifier: emotions present if >=threshold of K neighbors have them.
  4. Dynamic-few-shot GPT-5.4 classifier: feed K nearest train examples as few-shot.
  5. Combine v23b's existing emotions with KNN + dynamic-fs via ensemble rule
     tuned on train hold-out.

Modes:
  embed     Build embeddings cache for train + test (run once).
  knn       Compute KNN emotions for test (and hold-out for validation).
  dyn_fs    Run GPT-5.4 with dynamic few-shot for test (and hold-out).
  validate  Compare v23b vs KNN vs dyn_fs vs ensembles on train hold-out.
  combine   Build the v25 submission from the best ensemble rule.

Checkpoints every 50.
"""
import argparse, json, os, pickle, random, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

EMOTIONS = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise', "Nuetral/unclear"]
CHECKPOINT_EVERY = 50


def _load_env(p="/Users/franfj/Desktop/IBERLEF/.env"):
    p = Path(p)
    if not p.exists(): return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

_load_env()


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def post_text(r, max_chars=2000):
    return ((r.get("title") or "") + "\n" + (r.get("selftext") or "")).strip()[:max_chars]


# ---------- Embedding ----------

def embed_batch(client, texts, model="text-embedding-3-small"):
    resp = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]


def embed_mode(args):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    train = load_jsonl(args.train_path)
    test = load_jsonl(args.test_path)

    out_dir = Path("tasks/hope-exp/results/embeddings")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.npy"
    train_meta_path = out_dir / "train_meta.json"
    test_path = out_dir / "test.npy"
    test_meta_path = out_dir / "test_meta.json"

    def embed_set(records, out_npy, out_meta, name):
        if out_npy.exists():
            print(f"{name}: cache exists ({out_npy})")
            return
        texts = [post_text(r) for r in records]
        ids = [r.get("row_id") for r in records]
        # Batch in groups of 64 to respect tokens (each post may be ~500 tokens)
        embs = []
        t0 = time.time()
        BATCH = 64
        for i in range(0, len(texts), BATCH):
            batch = texts[i: i + BATCH]
            embs.extend(embed_batch(client, batch))
            if (i + BATCH) % (BATCH * 2) == 0 or (i + BATCH) >= len(texts):
                done = min(i + BATCH, len(texts))
                rate = done / max(1, time.time() - t0)
                eta = (len(texts) - done) / max(1e-3, rate)
                print(f"  {name}: {done}/{len(texts)}  {rate:.0f}/s  eta={eta:.0f}s", flush=True)
        arr = np.asarray(embs, dtype=np.float32)
        # Normalize (cosine similarity = dot product after normalization)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        arr = arr / norms
        np.save(out_npy, arr)
        Path(out_meta).write_text(json.dumps(ids))
        print(f"{name}: saved {arr.shape} -> {out_npy}")

    embed_set(train, train_path, train_meta_path, "train")
    embed_set(test, test_path, test_meta_path, "test")


# ---------- KNN ----------

def load_embeddings():
    out_dir = Path("tasks/hope-exp/results/embeddings")
    train_emb = np.load(out_dir / "train.npy")
    train_ids = json.loads((out_dir / "train_meta.json").read_text())
    test_emb = np.load(out_dir / "test.npy")
    test_ids = json.loads((out_dir / "test_meta.json").read_text())
    return train_emb, train_ids, test_emb, test_ids


def knn_neighbors(query_emb, train_emb, k=5):
    """Return indices of top-k by cosine similarity (highest first)."""
    sims = train_emb @ query_emb.T  # (n_train,) since both normalized
    idx = np.argpartition(-sims, k)[:k]
    # Sort the k by sim desc
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def knn_emotion_predict(neighbors_emotions, threshold=0.5):
    """Given list of emotion-list-per-neighbor, predict emotions present in >= threshold of neighbors."""
    counts = Counter()
    for emos in neighbors_emotions:
        for e in emos or []:
            counts[e] += 1
    n = max(1, len(neighbors_emotions))
    return [e for e in EMOTIONS if counts[e] / n >= threshold]


def knn_mode(args):
    train_emb, train_ids, test_emb, test_ids = load_embeddings()
    train = load_jsonl(args.train_path)
    train_by_id = {r["row_id"]: r for r in train}
    test_id_to_idx = {tid: i for i, tid in enumerate(test_ids)}

    # Validate on hold-out: leave-one-out KNN on train slice
    if args.validate:
        random.seed(args.seed)
        train_indices = list(range(len(train_ids)))
        random.shuffle(train_indices)
        holdout_idx = train_indices[: args.holdout_size]
        rest_mask = np.ones(len(train_ids), dtype=bool)
        rest_mask[holdout_idx] = False

        from sklearn.metrics import f1_score
        results = {}
        for k in args.k_values:
            for thresh in args.thresholds:
                preds = []
                golds = []
                for idx in holdout_idx:
                    q = train_emb[idx]
                    sims = train_emb @ q  # (n_train,)
                    sims[idx] = -1.0  # mask self
                    sims[~rest_mask] = -1.0  # mask other holdouts
                    nbr_idx = np.argpartition(-sims, k)[:k]
                    nbr_idx = nbr_idx[np.argsort(-sims[nbr_idx])]
                    nbr_ids = [train_ids[i] for i in nbr_idx]
                    nbr_emos = [(train_by_id.get(i, {}).get("trigger_emotions") or []) for i in nbr_ids]
                    pred = knn_emotion_predict(nbr_emos, threshold=thresh)
                    pred_vec = [int(e in pred) for e in EMOTIONS]
                    preds.append(pred_vec)
                    gold = train_by_id[train_ids[idx]].get("trigger_emotions") or []
                    golds.append([int(e in gold) for e in EMOTIONS])
                f1 = f1_score(np.array(golds), np.array(preds), average="macro", zero_division=0)
                results[(k, thresh)] = f1
                print(f"  k={k} thresh={thresh}: F1_emotion={f1:.4f}")
        # Best
        best = max(results, key=results.get)
        print(f"\nBest config: k={best[0]} thresh={best[1]} -> F1={results[best]:.4f}")
        return

    # Apply to test
    out_path = args.out_path or "tasks/hope-exp/results/v25_knn_test.jsonl"
    rows = []
    for i, tid in enumerate(test_ids):
        q = test_emb[i]
        sims = train_emb @ q
        nbr_idx = np.argpartition(-sims, args.k)[: args.k]
        nbr_idx = nbr_idx[np.argsort(-sims[nbr_idx])]
        nbr_ids = [train_ids[j] for j in nbr_idx]
        nbr_emos = [(train_by_id.get(j, {}).get("trigger_emotions") or []) for j in nbr_ids]
        pred = knn_emotion_predict(nbr_emos, threshold=args.threshold)
        rows.append({
            "row_id": tid,
            "knn_emotions": pred,
            "neighbor_ids": nbr_ids,
            "neighbor_sims": [float(sims[j]) for j in nbr_idx],
        })
    write_jsonl(out_path, rows)
    print(f"Wrote {out_path} ({len(rows)} rows)")


# ---------- Dynamic few-shot ----------

_client = None
def get_openai():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


def build_dyn_few_shot_prompt(neighbors):
    """Build a prompt with the K neighbor train examples as few-shot."""
    examples = []
    for n in neighbors:
        text = post_text(n, max_chars=400)
        emos = n.get("trigger_emotions") or []
        examples.append(f'POST:\n"{text}"\n\nPRIMARY: {n.get("primary_label","")}\n\nEMOTIONS: {", ".join(emos) if emos else "Nuetral/unclear"}')
    examples_str = "\n\n---\n\n".join(examples)
    return (
        "You identify trigger emotions in a Reddit-style post. Multi-label.\n\n"
        f"Possible emotions: {', '.join(EMOTIONS)}\n\n"
        "Below are 5 similar examples retrieved by semantic similarity. Use them as a guide:\n\n"
        + examples_str +
        '\n\nReturn ONLY JSON: {"emotions": [...]}.\n'
    )


def call_gpt_emotion(model, system, user, retries=4):
    import time as _t
    client = get_openai()
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role":"system","content":system},{"role":"user","content":user}],
                max_completion_tokens=100,
                seed=42,
                response_format={"type":"json_object"},
            )
            content = (r.choices[0].message.content or "").strip()
            if content:
                return content
            _t.sleep(1.0)
        except Exception:
            _t.sleep(1.5 ** attempt)
    return ""


def parse_emotions(content):
    if not content:
        return None
    try:
        obj = json.loads(content)
        emos = obj.get("emotions", [])
        if not isinstance(emos, list):
            return None
        return [e for e in emos if e in EMOTIONS]
    except Exception:
        return None


def dyn_fs_mode(args):
    train_emb, train_ids, test_emb, test_ids = load_embeddings()
    train = load_jsonl(args.train_path)
    train_by_id = {r["row_id"]: r for r in train}
    test = load_jsonl(args.test_path)
    test_by_id = {r["row_id"]: r for r in test}

    if args.validate:
        random.seed(args.seed)
        train_indices = list(range(len(train_ids)))
        random.shuffle(train_indices)
        holdout_idx = train_indices[: args.holdout_size]

        out_path = args.out_path or "tasks/hope-exp/results/v25_dynfs_validate.jsonl"
        done = {}
        if Path(out_path).exists():
            for r in load_jsonl(out_path):
                done[r["row_id"]] = r["pred_emotions"]
            print(f"Resuming: {len(done)} done")

        todo_idx = [i for i in holdout_idx if train_ids[i] not in done]
        print(f"Hold-out: {len(holdout_idx)}, to do: {len(todo_idx)}")

        if todo_idx:
            results = dict(done)

            def worker(idx):
                rid = train_ids[idx]
                q = train_emb[idx]
                sims = train_emb @ q
                sims[idx] = -1.0
                # Mask other hold-out items
                for hid in holdout_idx:
                    if hid != idx:
                        sims[hid] = -1.0
                nbr_idx = np.argpartition(-sims, args.k)[: args.k]
                nbr_idx = nbr_idx[np.argsort(-sims[nbr_idx])]
                neighbors = [train_by_id[train_ids[j]] for j in nbr_idx]
                system = build_dyn_few_shot_prompt(neighbors)
                user = f'POST:\n"{post_text(train_by_id[rid], 1500)}"\n\nReturn JSON with emotions.'
                content = call_gpt_emotion(args.model, system, user)
                return rid, parse_emotions(content)

            t0 = time.time()
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(worker, idx): idx for idx in todo_idx}
                done_count = 0
                for f in as_completed(futs):
                    rid, pred = f.result()
                    results[rid] = pred
                    done_count += 1
                    if done_count % CHECKPOINT_EVERY == 0 or done_count == len(todo_idx):
                        snap = []
                        for hid in holdout_idx:
                            rrid = train_ids[hid]
                            if rrid in results:
                                snap.append({
                                    "row_id": rrid,
                                    "gold_emotions": train_by_id[rrid].get("trigger_emotions") or [],
                                    "pred_emotions": results[rrid],
                                })
                        write_jsonl(out_path, snap)
                        rate = done_count / max(1, time.time() - t0)
                        eta = (len(todo_idx) - done_count) / max(1e-3, rate)
                        print(f"  {done_count}/{len(todo_idx)}  {rate:.1f}/s  eta={eta:.0f}s", flush=True)

        # Eval
        snap = load_jsonl(out_path)
        from sklearn.metrics import f1_score
        y_pred = [[int(e in (r["pred_emotions"] or [])) for e in EMOTIONS] for r in snap]
        y_gold = [[int(e in r["gold_emotions"]) for e in EMOTIONS] for r in snap]
        f1 = f1_score(np.array(y_gold), np.array(y_pred), average="macro", zero_division=0)
        print(f"\nDyn-FS hold-out F1_emotion = {f1:.4f}  (n={len(snap)})")
        return

    # Apply to test
    out_path = args.out_path or "tasks/hope-exp/results/v25_dynfs_test.jsonl"
    done = {}
    if Path(out_path).exists():
        for r in load_jsonl(out_path):
            done[r["row_id"]] = r["pred_emotions"]
        print(f"Resuming: {len(done)} done")
    todo_idx = [i for i, tid in enumerate(test_ids) if tid not in done]
    print(f"Test: {len(test_ids)}, to do: {len(todo_idx)}")

    if todo_idx:
        results = dict(done)

        def worker(i):
            tid = test_ids[i]
            q = test_emb[i]
            sims = train_emb @ q
            nbr_idx = np.argpartition(-sims, args.k)[: args.k]
            nbr_idx = nbr_idx[np.argsort(-sims[nbr_idx])]
            neighbors = [train_by_id[train_ids[j]] for j in nbr_idx]
            system = build_dyn_few_shot_prompt(neighbors)
            user = f'POST:\n"{post_text(test_by_id[tid], 1500)}"\n\nReturn JSON with emotions.'
            content = call_gpt_emotion(args.model, system, user)
            return tid, parse_emotions(content)

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(worker, i): i for i in todo_idx}
            done_count = 0
            for f in as_completed(futs):
                tid, pred = f.result()
                results[tid] = pred
                done_count += 1
                if done_count % CHECKPOINT_EVERY == 0 or done_count == len(todo_idx):
                    snap = [{"row_id": tid, "pred_emotions": results[tid]} for tid in test_ids if tid in results]
                    write_jsonl(out_path, snap)
                    rate = done_count / max(1, time.time() - t0)
                    eta = (len(todo_idx) - done_count) / max(1e-3, rate)
                    print(f"  {done_count}/{len(todo_idx)}  {rate:.1f}/s  eta={eta:.0f}s", flush=True)

    print(f"Wrote {out_path}")


# ---------- Validate combinations ----------

def validate_combos(args):
    """Compare on hold-out: v23b-base, KNN, dyn_fs, and ensembles."""
    from sklearn.metrics import f1_score

    # Hold-out gold
    train = load_jsonl(args.train_path)
    train_emb, train_ids, _, _ = load_embeddings()
    train_by_id = {r["row_id"]: r for r in train}
    random.seed(args.seed)
    train_indices = list(range(len(train_ids)))
    random.shuffle(train_indices)
    holdout_idx = train_indices[: args.holdout_size]

    # KNN predictions
    knn_pred = {}
    rest_mask = np.ones(len(train_ids), dtype=bool)
    rest_mask[holdout_idx] = False
    for idx in holdout_idx:
        q = train_emb[idx]
        sims = train_emb @ q
        sims[idx] = -1.0
        sims[~rest_mask] = -1.0
        nbr_idx = np.argpartition(-sims, args.k)[: args.k]
        nbr_emos = [(train_by_id.get(train_ids[j], {}).get("trigger_emotions") or []) for j in nbr_idx]
        knn_pred[train_ids[idx]] = knn_emotion_predict(nbr_emos, threshold=args.threshold)

    # Dyn-FS predictions
    dynfs_path = "tasks/hope-exp/results/v25_dynfs_validate.jsonl"
    dynfs_pred = {}
    if Path(dynfs_path).exists():
        for r in load_jsonl(dynfs_path):
            dynfs_pred[r["row_id"]] = r["pred_emotions"] or []

    # v23b — but v23b only ran on TEST, not train. We can't get v23b on train.
    # Use a substitute: gold's emotions for train as "v23b proxy" wouldn't be fair.
    # So just compare KNN vs dynFS vs their union/intersection.

    def vec(emos):
        return [int(e in (emos or [])) for e in EMOTIONS]

    rows = []
    for idx in holdout_idx:
        rid = train_ids[idx]
        gold = train_by_id[rid].get("trigger_emotions") or []
        rows.append({
            "rid": rid,
            "gold": gold,
            "knn": knn_pred.get(rid, []),
            "dynfs": dynfs_pred.get(rid, []),
        })

    def f1_of(field):
        y_g = np.array([vec(r["gold"]) for r in rows])
        y_p = np.array([vec(r[field]) for r in rows])
        return f1_score(y_g, y_p, average="macro", zero_division=0)

    print(f"Hold-out (n={len(rows)}):")
    print(f"  KNN F1_emotion:   {f1_of('knn'):.4f}")
    print(f"  Dyn-FS F1_emotion: {f1_of('dynfs'):.4f}")

    # Combinations
    def union(a, b):
        return list(set(a) | set(b))
    def intersect(a, b):
        return list(set(a) & set(b))

    for c, fn in [("union", union), ("intersect", intersect)]:
        y_g = np.array([vec(r["gold"]) for r in rows])
        y_p = np.array([vec(fn(r["knn"], r["dynfs"])) for r in rows])
        print(f"  KNN ∪/∩ Dyn-FS [{c}]: F1={f1_score(y_g, y_p, average='macro', zero_division=0):.4f}")


# ---------- Combine into v25 submission ----------

def combine_mode(args):
    """Build v25 submission by replacing v23b's trigger_emotions with the chosen ensemble."""
    base = load_jsonl(args.base)
    knn_path = "tasks/hope-exp/results/v25_knn_test.jsonl"
    dyn_path = "tasks/hope-exp/results/v25_dynfs_test.jsonl"

    knn = {r["row_id"]: r["knn_emotions"] for r in load_jsonl(knn_path)} if Path(knn_path).exists() else {}
    dyn = {r["row_id"]: (r.get("pred_emotions") or []) for r in load_jsonl(dyn_path)} if Path(dyn_path).exists() else {}

    rule = args.rule  # 'knn', 'dyn', 'union', 'intersect', 'majority3' (with v23b)
    n_changed = 0
    new_rows = []
    for r in base:
        new_r = dict(r)
        v23b_emos = set(r.get("trigger_emotions") or [])
        knn_emos = set(knn.get(r["row_id"], []))
        dyn_emos = set(dyn.get(r["row_id"], []))
        if rule == "knn":
            new_emos = list(knn_emos)
        elif rule == "dyn":
            new_emos = list(dyn_emos)
        elif rule == "union":
            new_emos = list(knn_emos | dyn_emos)
        elif rule == "intersect":
            new_emos = list(knn_emos & dyn_emos)
        elif rule == "majority3":
            counts = Counter()
            for s in [v23b_emos, knn_emos, dyn_emos]:
                for e in s: counts[e] += 1
            new_emos = [e for e in EMOTIONS if counts[e] >= 2]
        elif rule == "v23b_intersect_dyn":
            new_emos = list(v23b_emos & dyn_emos)
        elif rule == "v23b_union_dyn":
            new_emos = list(v23b_emos | dyn_emos)
        else:
            raise ValueError(f"unknown rule: {rule}")
        if new_emos != list(v23b_emos):
            n_changed += 1
        new_r["trigger_emotions"] = new_emos
        new_rows.append(new_r)

    write_jsonl(args.out, new_rows)
    print(f"Wrote {args.out}: rule={rule}, {n_changed} rows with changed emotions")


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["embed","knn","dyn_fs","validate","combine"], required=True)
    ap.add_argument("--model", default="gpt-5.4")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--holdout_size", type=int, default=300)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--k_values", type=int, nargs="+", default=[3, 5, 7, 10])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--train_path", default="tasks/hope-exp/data/HopeEXP_Train.jsonl")
    ap.add_argument("--test_path", default="tasks/hope-exp/data/HopeEXP_Test_unlabeled.jsonl")
    ap.add_argument("--base", default="tasks/hope-exp/results/submission_v23b_gpt_picker.jsonl")
    ap.add_argument("--rule", default="majority3")
    ap.add_argument("--out", default="tasks/hope-exp/results/submission_v25_emotion_ensemble.jsonl")
    ap.add_argument("--out_path", default=None)
    args = ap.parse_args()

    if args.mode == "embed":
        embed_mode(args)
    elif args.mode == "knn":
        knn_mode(args)
    elif args.mode == "dyn_fs":
        dyn_fs_mode(args)
    elif args.mode == "validate":
        validate_combos(args)
    elif args.mode == "combine":
        combine_mode(args)


if __name__ == "__main__":
    main()
