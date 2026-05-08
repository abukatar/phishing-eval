# Task: Phishing Email Classifier

## Goal

Implement a phishing email classifier using **bag-of-words** features and
**stochastic gradient descent (SGD)**.

## Background

Phishing emails impersonate legitimate organisations to trick users into
revealing credentials or clicking malicious links. A classifier trained on
labeled examples learns which words are evidence of phishing vs legitimate
email — without any hardcoded rules.

## ToDo

Implement three functions in `starter.py`:

### `extract_features(email: str) -> dict[str, int]`

Convert raw email text into a bag-of-words feature vector:

- Lowercase all text
- Split on whitespace
- Strip leading/trailing punctuation (`.,!?;:"'/()[]—`) from each token
- Count occurrences: `{"click": 2, "verify": 1, ...}`
- Skip empty tokens after stripping
- Return a new dict

### `train(examples, num_epochs=30, eta=0.1) -> dict[str, float]`

Train a linear classifier using SGD:

- `examples`: list of `(email_text, label)` pairs; label is `+1` (phishing) or `-1` (legitimate)
- Initialize all weights to `0`
- For each epoch, iterate over every example:
  - Extract features from the email text
  - Compute the score: `sum(weight[w] * count for w, count in features)`
  - If `label * score < 1` (wrong prediction or not confident enough):
    - Update each weight: `weight[w] += eta * label * count`
- Return the weight dict

### `predict(email: str, weights: dict[str, float]) -> int`

Return `+1` (phishing) or `-1` (legitimate):

- Extract features from the email
- Compute the score using the weight vector
- Return `+1` if `score >= 0`, else `-1`

## Labels

| Label | Meaning |
|-------|---------|
| `+1`  | Phishing |
| `-1`  | Legitimate |

## Dataset

`task/data.py` contains:

- `TRAIN` — 30 labeled emails (15 phishing + 15 legitimate); use to train
- `TEST` — 16 labeled emails (8 phishing + 8 legitimate); held out for evaluation

## Common failure modes

- **Case-sensitive features** — missing `"URGENT"` because you forgot to lowercase
- **Wrong split separator** — splitting on `=` or other chars instead of whitespace
- **Always updating weights** — forgetting the `label * score < 1` condition
- **Wrong tie-breaking** — using `> 0` instead of `>= 0` in predict (e.g. if in doubt, call it phishing)
- **KeyError on unseen words** — not defaulting missing weights to `0`
