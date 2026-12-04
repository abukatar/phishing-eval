# Phishing Email Classifier

Binary text classifier that distinguishes phishing emails from legitimate ones.
Built from scratch in Python to understand the mechanics, then ported to PyTorch
to compare manual gradient updates with autograd.

## How it works

1. **Feature extraction** — each email is lowercased, split on whitespace, and punctuation-stripped to produce a bag-of-words count vector
2. **Linear classifier** — a weight is learned per word; score = dot(weights, features)
3. **SGD with hinge loss** — weights are updated when the model isn't confident enough: `if label * score < 1`
4. **Prediction** — sign of the score; positive = phishing, negative = legitimate

## Implementations

Three implementations of the same algorithm, useful for comparing manual vs framework-based training:

| File | Approach | Notes |
|------|----------|-------|
| `task/reference.py` | Manual SGD, Python dicts | Baseline — hand-written gradient update |
| `task/pytorch_classifier.py` `train_sgd` | SGD, PyTorch autograd | Mirrors reference behavior; autograd replaces manual gradient |
| `task/pytorch_classifier.py` `train_gradient_descent` | Gradient descent, PyTorch autograd | One gradient update per epoch using all training examples |

### SGD vs gradient descent

The reference and `train_sgd` update weights after every individual example.
`train_gradient_descent` averages loss over all training examples and updates once per epoch.

On this dataset (15 training examples), the difference is visible in accuracy:
- SGD converges faster per epoch and reaches the same accuracy as the manual reference
- Gradient descent's `.mean()` divides gradients by batch size, effectively reducing the learning rate
  by a factor of n — slower convergence at the same `eta`

### Float precision note

`train_sgd` mirrors `reference.py` in update logic but uses float32 (PyTorch default) vs
float64 (Python default). On borderline examples where `label * score` lands close to 1,
rounding differences can flip one prediction. This is visible in the results below.

## Results

Evaluated on 16 held-out test emails, including two adversarial cases:

| Implementation | Correct |
|----------------|---------|
| `reference.py` (manual SGD) | 13 / 16 |
| `train_sgd` (PyTorch, SGD) | 12 / 16 |
| `train_gradient_descent` (PyTorch, gradient descent) | 13 / 16 |

### Hard cases

**Leet-speak obfuscation** (`Y0ur acc0unt has been l0cked...`) — all three implementations miss
this. Bag-of-words treats obfuscated tokens as unseen words; the model has no weight for `"y0ur"`
or `"acc0unt"`, so the score is 0 and it defaults to phishing (correct by chance on some runs,
missed on others depending on initialization).

**Conflicting signals** — some legitimate emails contain words heavily weighted toward phishing
(`"your"`, `"account"`, `"action"`). The flight booking confirmation (`"Your flight booking
confirmation is attached"`) is the hardest case: `"your"` pulls toward phishing while `"attached"`
pulls toward legitimate. All three implementations miss it.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`run.py` prints a side-by-side comparison of all three implementations on the test set.

## Project structure

```
task/
  data.py                 labeled training and test emails
  reference.py            manual SGD implementation (baseline)
  pytorch_classifier.py   PyTorch reimplementation (SGD + gradient descent)
  starter.py              blank skeleton (used for the original eval task)
  tests/                  automated tests
run.py                    side-by-side evaluation of all three implementations
```

---

## Eval task (original context)

This project was originally structured as a self-contained eval task — a specification and
skeleton given to an AI model to implement. The grading tests in `task/tests/` reflect that
origin.

```bash
# Grade starter.py (the model's file)
pytest -q

# Verify the reference solution
IMPL=reference pytest -q
```

| Test | What it checks |
|------|----------------|
| `test_extract_features_counts_words` | Word counts accumulated correctly |
| `test_extract_features_is_case_insensitive` | Text lowercased before counting |
| `test_extract_features_strips_punctuation` | Leading/trailing punctuation removed |
| `test_extract_features_empty_email` | Empty string returns `{}` |
| `test_extract_features_repeated_words` | Repeated words counted, not deduplicated |
| `test_train_returns_nonempty_weights` | Training runs and returns a non-empty dict |
| `test_phishing_words_get_positive_weight` | Phishing-signal words have positive weight |
| `test_legitimate_words_get_negative_weight` | Legitimate-signal words have negative weight |
| `test_predict_obvious_phishing` | Classifies clear phishing email as `+1` |
| `test_predict_obvious_legitimate` | Classifies clear legitimate email as `-1` |
| `test_accuracy_above_75_percent` | ≥75% accuracy on held-out test set |
