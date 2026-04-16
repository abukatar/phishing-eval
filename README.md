# phishing-eval

Phishing email classifier

## What this is

A self-contained eval task in the style of AI model evaluation work:

| File | Purpose |
|------|---------|
| `task/prompt.md` | Task specification (given to the model) |
| `task/starter.py` | Skeleton for the model to fill in |
| `task/reference.py` | Reference solution (answer key) |
| `task/data.py` | Labeled training and test emails |
| `task/tests/` | Automated tests that grade correctness and accuracy |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Grading workflow

Tests run against `task/starter.py` by default — the model's file. A blank
submission fails all tests; a correct implementation passes all of them.

```bash
# Grade a model's submission (default)
pytest -q

# Verify the reference solution
IMPL=reference pytest -q
```

## How it works

1. Emails are converted to bag-of-words feature vectors (word counts)
2. A linear classifier is trained with SGD on labeled examples
3. The trained weight vector scores new emails — positive = phishing, negative = legitimate

## Grading criteria

| Test | What it checks | Points |
|------|----------------|--------|
| `test_extract_features_counts_words` | Word counts are accumulated correctly | 1 |
| `test_extract_features_is_case_insensitive` | All text lowercased before counting | 1 |
| `test_extract_features_strips_punctuation` | Leading/trailing punctuation removed | 1 |
| `test_extract_features_empty_email` | Empty string returns `{}` | 1 |
| `test_extract_features_repeated_words` | Repeated words counted, not deduplicated | 1 |
| `test_train_returns_nonempty_weights` | Training runs and returns a non-empty dict | 1 |
| `test_phishing_words_get_positive_weight` | Phishing-signal words have positive weight after training | 1 |
| `test_legitimate_words_get_negative_weight` | Legitimate-signal words have negative weight after training | 1 |
| `test_predict_obvious_phishing` | Classifies clear phishing email as `+1` | 1 |
| `test_predict_obvious_legitimate` | Classifies clear legitimate email as `-1` | 1 |
| `test_accuracy_above_75_percent` | ≥75% accuracy on held-out test set | 2 |

**Partial credit:** feature extraction tests (5 pts) and training tests (2 pts) are
independent. A model who implements `extract_features` correctly but breaks
`train` still scores 5/12.

## Common failure modes

These are the bugs that appear most often in model and model submissions:

| Failure | Root cause | Caught by |
|---------|-----------|-----------|
| Missing words like `"URGENT"` | Forgot to lowercase before splitting | `test_extract_features_is_case_insensitive` |
| `"verify,"` counted instead of `"verify"` | Stripping punctuation after split, not before | `test_extract_features_strips_punctuation` |
| Weights never change | Missing the `label * score < 1` guard — updating on every example | `test_phishing_words_get_positive_weight` |
| Weights always zero | Applying the guard but inverting the condition | same |
| Phishing email predicted as `-1` | Using `> 0` instead of `>= 0` in predict (wrong tie-breaking) | `test_predict_obvious_phishing` |
| `KeyError` on unseen words | Not defaulting missing weight to `0.0` | `test_predict_obvious_legitimate` |
| Low accuracy despite passing unit tests | Over-fitted or under-trained; try more epochs | `test_accuracy_above_75_percent` |
