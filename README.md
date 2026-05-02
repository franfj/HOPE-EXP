# HOPE-EXP @ IberLEF 2026

Source code, predictions and reproduction recipe for our submission to the
[HOPE-EXP 2026](https://www.codabench.org/competitions/13563/) shared task
at IberLEF 2026.

The task asks systems to produce a five-component annotation for each
English- or Spanish-language Reddit-style post:

1. `primary_label`: one of six hope-speech classes
   (General, Realistic, Unrealistic, Sarcastic, Not Hope, Hopelessness).
2. `trigger_emotions`: multi-label subset of seven emotions
   (anger, fear, joy, love, sadness, surprise, `Nuetral/unclear`).
3. `span_annotations`: zero or more extractive hope-bearing spans, each
   with its own `outcome_stance` (Desired or Avoided) and `actor`
   (Self, World/System, Other, Unclear).

The official metric is the unweighted mean of five per-component scores
(F1 for primary, multi-label F1 for emotions, ROUGE-1 for spans, F1 for
stance and F1 for actor on matched spans).

## Submitted system

The submitted system has two layers.

The **base layer** produces the four span-level fields (spans, stance,
actor) and the primary label using a fine-tuned XLM-RoBERTa-large head
combined with a GPT-5.5 span picker that selects the best-fitting spans
from a high-recall candidate set. The base layer scores `0.7536` on the
overall metric.

The **ensemble layer** replaces only the `trigger_emotions` field with a
distribution-matched four-voter ensemble. The four voters are:

1. The XLM-RoBERTa multi-label emotion classifier from the base layer.
2. A GPT-5.5 multi-prompt voter (three independent prompts, majority).
3. An embedding-based KNN voter (`text-embedding-3-small`, K=10, threshold
   0.4 on neighbour-frequency).
4. A dynamic-retrieval voter (GPT-5.4 with five neighbours retrieved from
   the training set by cosine similarity).

The ensemble combines the four binary outputs per emotion with a
per-emotion rule chosen to match the gold-distribution shape across the
seven labels. The rule is parameterless: each entry is one of seven simple
Boolean combinations of voter outputs.

The final submission scored **0.7548** on the overall metric and ranked
**3rd** on the public test leaderboard.

## Repository layout

```
src/
  xlm_roberta_classifier.py        Multi-label emotion classifier (base voter)
  xlm_roberta_large_v2.py          XLM-R-large primary classifier
  predict_emotions.py              Inference of the multi-label classifier
  gpt_classifier.py                GPT-5.5 multi-prompt voter
  ensemble_4voter.py               Embedding KNN + dynamic-FS + ensemble
  local_evaluator.py               Local replication of the official metric
  local_rouge_eval.py              Local ROUGE-1 over predicted spans
release/
  predictions.jsonl                Test predictions of the submitted system
  submission.zip                   Submission archive uploaded to CodaBench
README.md
requirements.txt
LICENSE
```

## Reproducing the submission

The dataset is not redistributed here. Place the official files at
`data/HopeEXP_Train.jsonl` and `data/HopeEXP_Test_unlabeled.jsonl`.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...

# 1. Train the XLM-RoBERTa-large primary classifier (single GPU)
python src/xlm_roberta_large_v2.py

# 2. Train the multi-label emotion classifier (single GPU)
python src/xlm_roberta_classifier.py

# 3. Generate emotion candidates from the four voters
python src/predict_emotions.py --split test
python src/gpt_classifier.py --split test
python src/ensemble_4voter.py --mode embed
python src/ensemble_4voter.py --mode knn --k 10 --threshold 0.4
python src/ensemble_4voter.py --mode dyn_fs --split test

# 4. Combine voters into the final submission
python src/ensemble_4voter.py --mode combine --rule rules/distmatch.json \
    --out release/predictions.jsonl
```

## Citation

If you use this code, please cite the system description paper.

```bibtex
@inproceedings{rodrigogines2026hopeexp,
  author    = {Rodrigo-Gin{\'e}s, Francisco-Javier and Chamorro-Padial, Jorge},
  title     = {{An Agentic Approach to Multi-Component Hope Speech
               Analysis at IberLEF 2026}},
  booktitle = {Proceedings of the Iberian Languages Evaluation Forum
               (IberLEF 2026), co-located with SEPLN 2026, CEUR-WS.org},
  year      = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
