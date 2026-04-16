from __future__ import annotations

import importlib
import os

import pytest

from task.data import TRAIN, TEST

# Grade the candidate's submission by default.
# To verify the reference solution: IMPL=reference pytest -q
_impl = os.environ.get("IMPL", "starter")
_mod = importlib.import_module(f"task.{_impl}")
extract_features = _mod.extract_features
train = _mod.train
predict = _mod.predict


@pytest.fixture(scope="module")
def weights():
    return train(TRAIN)


# --- feature extraction ---

def test_extract_features_counts_words():
    f = extract_features("click here click")
    assert f["click"] == 2
    assert f["here"] == 1


def test_extract_features_is_case_insensitive():
    f = extract_features("URGENT urgent Urgent")
    assert f.get("urgent", 0) == 3


def test_extract_features_strips_punctuation():
    f = extract_features("verify, your account!")
    assert "verify" in f
    assert "account" in f
    assert "verify," not in f


def test_extract_features_empty_email():
    assert extract_features("") == {}


def test_extract_features_repeated_words():
    f = extract_features("click click click here")
    assert f["click"] == 3
    assert f["here"] == 1


# --- training ---

def test_train_returns_nonempty_weights():
    w = train(TRAIN, num_epochs=5)
    assert isinstance(w, dict)
    assert len(w) > 0


def test_phishing_words_get_positive_weight(weights):
    # words that appear heavily in phishing emails should have positive weight
    assert weights.get("verify", 0) > 0
    assert weights.get("suspended", 0) > 0


def test_legitimate_words_get_negative_weight(weights):
    # words that appear heavily in legitimate emails should have negative weight
    assert weights.get("meeting", 0) < 0
    assert weights.get("attached", 0) < 0


# --- prediction ---

def test_predict_obvious_phishing(weights):
    result = predict(
        "URGENT verify your account immediately or it will be suspended click here",
        weights,
    )
    assert result == 1


def test_predict_obvious_legitimate(weights):
    result = predict(
        "hi team meeting tomorrow please review the attached report no rush",
        weights,
    )
    assert result == -1


# --- end-to-end accuracy ---

def test_accuracy_above_75_percent(weights):
    correct = sum(1 for email, label in TEST if predict(email, weights) == label)
    accuracy = correct / len(TEST)
    print(f"\nlegitimate accuracy: {accuracy:.0%}")
    assert accuracy >= 0.75, f"accuracy {accuracy:.0%} is below the 75% threshold"


def test_phishing_accuracy_above_75_percent(weights):
    phishing = [(email, label) for email, label in TEST if label == 1]
    caught = sum(1 for email, label in phishing if predict(email, weights) == 1)
    phishing_accuracy = caught / len(phishing)
    print(f"\nphishing accuracy: {phishing_accuracy:.0%})")
    assert phishing_accuracy >= 0.75, f"phishing accuracy {phishing_accuracy:.0%} — too many phishing emails missed"
